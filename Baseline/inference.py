# 03_infer.py
import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from timm import create_model
from PIL import Image
from accelerate import Accelerator
from tqdm.auto import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# --- Match CFG from training ---
class CFG:
    processed_test_csv = "processed/test_processed.csv"
    image_dir = "images/test"
    output_dir = "models"
    out_csv = "test_out.csv"

    text_model_name = "microsoft/deberta-v3-base"
    image_model_name = "swin_base_patch4_window7_224.ms_in22k"
    image_size = 224
    max_text_len = 160

    num_folds = 5
    batch_size = 64

# --- Shared bits (copy from train) ---
def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp_min(1e-9)
    return summed / counts

def get_transforms():
    return A.Compose([
        A.Resize(CFG.image_size, CFG.image_size),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

class ProductDataset(Dataset):
    NUMERIC_COLS = ['ipq_z', 'len_chars', 'len_words', 'num_digits']
    def __init__(self, df, tokenizer, transforms, image_dir):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transforms = transforms
        self.image_dir = image_dir
        for c in self.NUMERIC_COLS:
            if c not in self.df.columns:
                self.df[c] = 0.0
        if 'brand_guess' not in self.df.columns:
            self.df['brand_guess'] = ""
        if 'cleaned_text' not in self.df.columns:
            self.df['cleaned_text'] = self.df['catalog_content'].astype(str).str.lower()

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        base_text = str(row.get('cleaned_text', ""))
        brand     = str(row.get('brand_guess', "")).strip()
        text = (brand + " | " + base_text) if brand else base_text

        tok = self.tokenizer(
            text, max_length=CFG.max_text_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        input_ids = tok['input_ids'].squeeze(0)
        attention_mask = tok['attention_mask'].squeeze(0)

        image_path = os.path.join(self.image_dir, f"{row['sample_id']}.jpg")
        image_present = 1.0
        try:
            img = Image.open(image_path).convert("RGB")
            img = np.array(img)
            img = self.transforms(image=img)['image']
        except Exception:
            img = None
            image_present = 0.0

        nums = torch.tensor([float(row[c]) if pd.notna(row[c]) else 0.0 for c in self.NUMERIC_COLS], dtype=torch.float32)
        ipq_raw = float(row.get('ipq', 1.0))
        if not np.isfinite(ipq_raw) or ipq_raw < 0: ipq_raw = 1.0
        ipq = torch.tensor(ipq_raw, dtype=torch.float32)

        return row['sample_id'], input_ids, attention_mask, img, float(image_present), nums, ipq

def collate_fn(batch):
    sample_ids     = [b[0] for b in batch]
    input_ids      = torch.stack([b[1] for b in batch])
    attention_mask = torch.stack([b[2] for b in batch])
    images_list    = [b[3] for b in batch]
    image_present  = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    nums           = torch.stack([b[5] for b in batch])
    ipq            = torch.tensor([b[6] for b in batch], dtype=torch.float32)
    image = None if any(im is None for im in images_list) else torch.stack(images_list)
    return sample_ids, input_ids, attention_mask, image, image_present, nums, ipq

class MultimodalModel(nn.Module):
    def __init__(self, text_model_name, image_model_name, num_numeric=4):
        super().__init__()
        self.text_model = AutoModel.from_pretrained(text_model_name, use_safetensors=True)
        tdim = self.text_model.config.hidden_size
        self.image_model = create_model(image_model_name, pretrained=True, num_classes=0)
        idim = self.image_model.num_features
        self.null_img = nn.Parameter(torch.zeros(1, idim))
        self.num_mlp = nn.Sequential(nn.Linear(num_numeric, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.flag_proj = nn.Linear(1, 8)
        self.ipq_embed = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        feat_dim = tdim + idim + 32 + 8 + 16
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 1)
        )

    def forward(self, input_ids, attention_mask, image, image_present, nums, ipq):
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        tfeat = mean_pool(out.last_hidden_state, attention_mask)
        if image is None:
            bs = tfeat.size(0)
            ifeat = self.null_img.expand(bs, -1)
        else:
            ifeat = self.image_model(image)
        nfeat = self.num_mlp(nums)
        fflag = self.flag_proj(image_present.view(-1,1))
        ipqf  = self.ipq_embed(ipq.view(-1,1))
        x = torch.cat([tfeat, ifeat, nfeat, fflag, ipqf], dim=1)
        return self.head(x).squeeze(-1)

def main():
    accelerator = Accelerator(mixed_precision="bf16")
    os.makedirs(CFG.output_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    df = pd.read_csv(CFG.processed_test_csv)
    tokenizer  = AutoTokenizer.from_pretrained(CFG.text_model_name)
    transforms = get_transforms()
    ds = ProductDataset(df, tokenizer, transforms, CFG.image_dir)
    loader = DataLoader(ds, batch_size=CFG.batch_size, shuffle=False, num_workers=8, collate_fn=collate_fn)

    # Prepare model once, reload weights per fold
    model = MultimodalModel(CFG.text_model_name, CFG.image_model_name,
                            num_numeric=len(ProductDataset.NUMERIC_COLS))
    (model, loader) = accelerator.prepare(model, loader)

    all_fold_preds = []
    with torch.no_grad():
        for fold in range(CFG.num_folds):
            ckpt = os.path.join(CFG.output_dir, f"best_model_fold_{fold}.pth")
            assert os.path.exists(ckpt), f"Missing checkpoint: {ckpt}"
            accelerator.unwrap_model(model).load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()

            preds = []
            ids   = []
            for sample_ids, input_ids, attention_mask, image, image_present, nums, ipq in tqdm(loader, disable=not accelerator.is_main_process):
                out = model(input_ids, attention_mask, image, image_present, nums, ipq)
                out = accelerator.gather(out).detach().cpu()
                preds.append(out)
                ids.extend(sample_ids)

            fold_pred = torch.cat(preds)  # log(price+1)
            all_fold_preds.append(fold_pred)

    # Average folds and convert to price
    avg_log = torch.stack(all_fold_preds).mean(0)
    price_pred = torch.expm1(avg_log).clamp_min(0.0).numpy()

    # Build submission
    sub = pd.DataFrame({"sample_id": df["sample_id"].values, "price": price_pred.astype(float)})
    # Ensure positive float
    sub["price"] = np.clip(sub["price"], 0.0, 1e9).astype(float)

    sub.to_csv(CFG.out_csv, index=False)
    print(f"✅ Wrote {CFG.out_csv} with {len(sub)} rows.")

if __name__ == "__main__":
    from accelerate import Accelerator
    main()
