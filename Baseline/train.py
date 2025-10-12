# 02_train.py
import os, gc, math, numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from timm import create_model
from PIL import Image
from sklearn.model_selection import KFold, GroupKFold
from accelerate import Accelerator
from tqdm.auto import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

class CFG:
    seed = 42
    num_folds = 5

    processed_train_csv = "processed/train_processed.csv"
    image_dir = "images/train"
    output_dir = "models"

    text_model_name = "microsoft/deberta-v3-base"
    image_model_name = "swin_base_patch4_window7_224.ms_in22k"
    image_size = 224

    # Training
    epochs_head = 2          # warm up head only
    epochs_full = 10         # after unfreeze
    batch_size = 32          # per GPU; use 16 if VRAM is tight
    lr_text = 1e-5
    lr_image = 5e-5
    lr_head = 1e-3
    weight_decay = 1e-2
    warmup_ratio = 0.1
    max_text_len = 160

# --- Utils ---
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def smape_loss(y_true, y_pred):
    y_true = torch.clamp(y_true, min=0)
    y_pred = torch.clamp(y_pred, min=0)
    num = (y_pred - y_true).abs()
    den = (y_pred.abs() + y_true.abs()).clamp(min=1e-8) / 2
    smape = num / den
    mask = torch.isfinite(smape)
    return (smape[mask].mean() * 100) if mask.any() else torch.tensor(0.0, device=y_true.device)

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp_min(1e-9)
    return summed / counts

def get_transforms():
    return A.Compose([
        A.Resize(CFG.image_size, CFG.image_size),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

# --- Dataset & Collate ---
class ProductDataset(Dataset):
    NUMERIC_COLS = ['ipq_z', 'len_chars', 'len_words', 'num_digits']

    def __init__(self, df, tokenizer, transforms, image_dir, with_targets=True):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transforms = transforms
        self.image_dir = image_dir
        self.with_targets = with_targets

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

        # Text: prepend brand to emphasize it for the LM
        base_text = str(row.get('cleaned_text', ""))
        brand     = str(row.get('brand_guess', "")).strip()
        text = (brand + " | " + base_text) if brand else base_text

        tok = self.tokenizer(
            text, max_length=CFG.max_text_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        input_ids = tok['input_ids'].squeeze(0)
        attention_mask = tok['attention_mask'].squeeze(0)

        # Image
        image_path = os.path.join(self.image_dir, f"{row['sample_id']}.jpg")
        image_present = 1.0
        try:
            img = Image.open(image_path).convert("RGB")
            img = np.array(img)
            img = self.transforms(image=img)['image']
        except Exception:
            img = None
            image_present = 0.0

        # Numeric engineered features
        nums = torch.tensor([float(row[c]) if pd.notna(row[c]) else 0.0 for c in self.NUMERIC_COLS], dtype=torch.float32)

        # IPQ raw (optional extra)
        ipq_raw = float(row.get('ipq', 1.0))
        if not np.isfinite(ipq_raw) or ipq_raw < 0:
            ipq_raw = 1.0
        ipq = torch.tensor(ipq_raw, dtype=torch.float32)

        if self.with_targets:
            price = float(row.get('price', 0.0))
            if not np.isfinite(price) or price < 0: price = 0.0
            target = torch.tensor(np.log1p(price), dtype=torch.float32)
            return input_ids, attention_mask, img, float(image_present), nums, ipq, target
        else:
            return input_ids, attention_mask, img, float(image_present), nums, ipq

def collate_fn(batch):
    has_target = (len(batch[0]) == 7)
    input_ids      = torch.stack([b[0] for b in batch])
    attention_mask = torch.stack([b[1] for b in batch])
    images_list    = [b[2] for b in batch]
    image_present  = torch.tensor([b[3] for b in batch], dtype=torch.float32)
    nums           = torch.stack([b[4] for b in batch])
    ipq            = torch.tensor([b[5] for b in batch], dtype=torch.float32)

    image = None if any(im is None for im in images_list) else torch.stack(images_list)

    if has_target:
        targets = torch.stack([b[6] for b in batch])
        return input_ids, attention_mask, image, image_present, nums, ipq, targets
    else:
        return input_ids, attention_mask, image, image_present, nums, ipq

# --- Model ---
class MultimodalModel(nn.Module):
    def __init__(self, text_model_name, image_model_name, num_numeric=4):
        super().__init__()
        # Text tower
        self.text_model = AutoModel.from_pretrained(text_model_name, use_safetensors=True)
        tdim = self.text_model.config.hidden_size
        # Image tower
        self.image_model = create_model(image_model_name, pretrained=True, num_classes=0)
        idim = self.image_model.num_features
        self.null_img = nn.Parameter(torch.zeros(1, idim))  # learnable null image embedding
        # Numeric features
        self.num_mlp = nn.Sequential(
            nn.Linear(num_numeric, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU()
        )
        # Image-present flag projection
        self.flag_proj = nn.Linear(1, 8)
        # IPQ simple embed (optional)
        self.ipq_embed = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        # Head
        feat_dim = tdim + idim + 32 + 8 + 16
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 1)
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)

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

# --- Optimizers / Schedules ---
def make_optimizer(model, phase="head"):
    if phase == "head":
        for p in model.text_model.parameters():  p.requires_grad = False
        for p in model.image_model.parameters(): p.requires_grad = False
        head_params = list(model.head.parameters()) + list(model.num_mlp.parameters()) + \
                      list(model.flag_proj.parameters()) + list(model.ipq_embed.parameters())
        return torch.optim.AdamW([{"params": head_params, "lr": CFG.lr_head, "weight_decay": 1e-4}], betas=(0.9,0.999))
    else:
        for p in model.text_model.parameters():  p.requires_grad = True
        for p in model.image_model.parameters(): p.requires_grad = True
        params = [
            {"params": model.text_model.parameters(),  "lr": CFG.lr_text,  "weight_decay": CFG.weight_decay},
            {"params": model.image_model.parameters(), "lr": CFG.lr_image, "weight_decay": CFG.weight_decay},
            {"params": list(model.head.parameters()) + list(model.num_mlp.parameters()) +
                       list(model.flag_proj.parameters()) + list(model.ipq_embed.parameters()),
             "lr": CFG.lr_head, "weight_decay": 1e-4},
        ]
        return torch.optim.AdamW(params, betas=(0.9,0.999))

def validate(model, val_loader, accelerator):
    model.eval()
    preds, targs = [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids, attention_mask, image, image_present, nums, ipq, targets = batch
            out = model(input_ids, attention_mask, image, image_present, nums, ipq)
            gp = accelerator.gather(out)
            gt = accelerator.gather(targets)
            preds.append(gp.cpu()); targs.append(gt.cpu())

    preds = torch.cat(preds); targs = torch.cat(targs)
    # back to original space safely
    pred_p = torch.expm1(preds); true_p = torch.expm1(targs)
    max_val = 1e8
    pred_p = torch.where(torch.isfinite(pred_p), pred_p, torch.full_like(pred_p, max_val))
    true_p = torch.where(torch.isfinite(true_p), true_p, torch.zeros_like(true_p))
    return smape_loss(true_p, pred_p).item()

def train_one_epoch(model, train_loader, optimizer, scheduler, accelerator, criterion):
    model.train()
    tot = 0.0
    prog = tqdm(train_loader, disable=not accelerator.is_main_process)
    for batch in prog:
        input_ids, attention_mask, image, image_present, nums, ipq, targets = batch
        optimizer.zero_grad()
        out = model(input_ids, attention_mask, image, image_present, nums, ipq)
        loss = criterion(out, targets)
        if not torch.isfinite(loss):
            accelerator.print("⚠️  Non-finite loss; skipping batch.")
            continue
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()
        tot += loss.item()
        prog.set_postfix(loss=loss.item())
    return tot / max(1, len(train_loader))

def train_fold(fold, train_df, val_df, accelerator):
    accelerator.print(f"\n========== Fold {fold} ==========")
    tokenizer  = AutoTokenizer.from_pretrained(CFG.text_model_name)
    transforms = get_transforms()
    train_ds = ProductDataset(train_df, tokenizer, transforms, CFG.image_dir, with_targets=True)
    val_ds   = ProductDataset(val_df,   tokenizer, transforms, CFG.image_dir, with_targets=True)
    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True, num_workers=8, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=CFG.batch_size*2, shuffle=False, num_workers=8, collate_fn=collate_fn)

    model = MultimodalModel(CFG.text_model_name, CFG.image_model_name,
                            num_numeric=len(ProductDataset.NUMERIC_COLS))

    # Stability knobs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Phase 1: head warmup
    optimizer = make_optimizer(model, phase="head")
    steps = CFG.epochs_head * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(steps*CFG.warmup_ratio)), max(1, steps))
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, val_loader, scheduler)
    criterion = nn.HuberLoss(delta=0.5)

    best_smape = float('inf'); best_state = None; early_bad = 0
    for e in range(CFG.epochs_head):
        tr_loss = train_one_epoch(model, train_loader, optimizer, scheduler, accelerator, criterion)
        val_smape = validate(model, val_loader, accelerator)
        accelerator.print(f"[Head] Epoch {e+1}/{CFG.epochs_head} - loss {tr_loss:.4f} - SMAPE {val_smape:.3f}")
        if val_smape < best_smape:
            best_smape = val_smape; early_bad = 0
            accelerator.wait_for_everyone()
            best_state = accelerator.unwrap_model(model).state_dict()
        else:
            early_bad += 1

    # Phase 2: unfreeze & fine-tune
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    if best_state is not None:
        unwrapped.load_state_dict(best_state)
    accelerator.free_memory()

    optimizer = make_optimizer(unwrapped, phase="full")
    steps = CFG.epochs_full * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(steps*CFG.warmup_ratio)), max(1, steps))
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(unwrapped, optimizer, train_loader, val_loader, scheduler)

    patience = 3
    for e in range(CFG.epochs_full):
        tr_loss = train_one_epoch(model, train_loader, optimizer, scheduler, accelerator, criterion)
        val_smape = validate(model, val_loader, accelerator)
        accelerator.print(f"[Full] Epoch {e+1}/{CFG.epochs_full} - loss {tr_loss:.4f} - SMAPE {val_smape:.3f}")
        if val_smape < best_smape:
            best_smape = val_smape; early_bad = 0
            accelerator.wait_for_everyone()
            best_state = accelerator.unwrap_model(model).state_dict()
            accelerator.print(f"🏅 New best SMAPE {best_smape:.3f}")
        else:
            early_bad += 1
            if early_bad >= patience:
                accelerator.print("⏹ Early stopping.")
                break

    # Save best
    accelerator.wait_for_everyone()
    accelerator.unwrap_model(model).load_state_dict(best_state)
    os.makedirs(CFG.output_dir, exist_ok=True)
    save_path = os.path.join(CFG.output_dir, f"best_model_fold_{fold}.pth")
    accelerator.save(accelerator.unwrap_model(model).state_dict(), save_path)
    accelerator.print(f"✅ Fold {fold} saved to {save_path}. Best SMAPE: {best_smape:.3f}")

    # cleanup
    del model, optimizer, train_loader, val_loader, scheduler
    gc.collect(); torch.cuda.empty_cache()

def main():
    accelerator = Accelerator(mixed_precision="bf16")  # or "no"
    os.makedirs(CFG.output_dir, exist_ok=True)
    set_seed(CFG.seed)

    df = pd.read_csv(CFG.processed_train_csv)
    df = df[df['price'].notnull()].copy()
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0.0).clip(lower=0.0, upper=1e8)

    # --- choose splitter robustly ---
    use_group = 'brand_guess' in df.columns
    if use_group:
        groups = df['brand_guess'].fillna('unknown').astype(str)
        n_groups = groups.nunique()
        if n_groups >= CFG.num_folds:
            print(f"Using GroupKFold with {n_groups} unique groups.")
            splitter = GroupKFold(n_splits=CFG.num_folds)
            split_iter = splitter.split(df, groups=groups)
        else:
            print(f"⚠️  Only {n_groups} unique groups (< {CFG.num_folds}). "
                  f"Falling back to standard KFold with shuffle.")
            splitter = KFold(n_splits=CFG.num_folds, shuffle=True, random_state=CFG.seed)
            split_iter = splitter.split(df)
    else:
        print("brand_guess not found; using standard KFold.")
        splitter = KFold(n_splits=CFG.num_folds, shuffle=True, random_state=CFG.seed)
        split_iter = splitter.split(df)

    for fold, (tr_idx, va_idx) in enumerate(split_iter):
        train_df = df.iloc[tr_idx]
        val_df   = df.iloc[va_idx]
        train_fold(fold, train_df, val_df, accelerator)

if __name__ == "__main__":
    main()

