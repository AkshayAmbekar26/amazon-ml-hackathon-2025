import pandas as pd
import requests
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import re

# --- Configuration ---
TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"
IMAGE_DIR = "images"
PROCESSED_DATA_DIR = "processed"
NUM_WORKERS = 32 # Adjustt based on your network and CPU cores

# --- Create Directories ---
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(os.path.join(IMAGE_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(IMAGE_DIR, "test"), exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)


# --- Image Downloader ---
def download_image(args):
    """Downloads a single image with retries."""
    sample_id, url, save_path = args
    if os.path.exists(save_path):
        return sample_id, "exists"
    try:
        response = requests.get(url, stream=True, timeout=15)
        response.raise_for_status()
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return sample_id, "success"
    except requests.exceptions.RequestException as e:
        return sample_id, f"failed: {e}"

def download_images_parallel(df, split='train'):
    """Downloads images in parallel using a thread pool."""
    print(f"Starting image download for {split} split...")
    save_dir = os.path.join(IMAGE_DIR, split)
    
    tasks = []
    for _, row in df.iterrows():
        sample_id = row['sample_id']
        url = row['image_link']
        filename = f"{sample_id}.jpg"
        save_path = os.path.join(save_dir, filename)
        tasks.append((sample_id, url, save_path))

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(download_image, tasks), total=len(tasks), desc=f"Downloading {split} images"))

    success_count = sum(1 for r in results if r[1] == "success")
    exist_count = sum(1 for r in results if r[1] == "exists")
    failed_count = len(results) - success_count - exist_count
    print(f"Download complete for {split} split.")
    print(f"Successfully downloaded: {success_count}, Already existed: {exist_count}, Failed: {failed_count}")


# --- Feature Engineering ---
def extract_ipq(text):
    """Extracts Item Pack Quantity (IPQ) from text using regex."""
    text = str(text).lower()
    
    # Pattern: "pack of X", "X pack", "X-pack"
    match = re.search(r'(?:pack of|packs of|pack)\s*(\d+)|(\d+)\s*(?:pack|packs|-pack)', text)
    if match:
        return int(match.group(1) or match.group(2))

    # Pattern: "X count", "(X ct)", "X ct"
    match = re.search(r'(\d+)\s*(?:count|ct)', text)
    if match:
        return int(match.group(1))

    # Pattern: "IPQ: X"
    match = re.search(r'ipq:\s*(\d+)', text)
    if match:
        return int(match.group(1))

    # Pattern: "Set of X"
    match = re.search(r'set of\s*(\d+)', text)
    if match:
        return int(match.group(1))

    return 1 # Default to 1 if no pattern is found

def process_dataframe(df):
    """Applies IPQ extraction and basic text cleaning."""
    print("Extracting IPQ and cleaning text...")
    df['ipq'] = df['catalog_content'].apply(extract_ipq)
    
    # A simple clean by removing the IPQ-like text might help the text model
    df['cleaned_text'] = df['catalog_content'].str.lower().str.replace(r'ipq:\s*\d+', '', regex=True)
    return df


if __name__ == "__main__":
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    # Download images
    download_images_parallel(train_df, 'train')
    download_images_parallel(test_df, 'test')
    
    # Process dataframes
    train_df_processed = process_dataframe(train_df.copy())
    test_df_processed = process_dataframe(test_df.copy())
    
    # Save processed data
    processed_train_path = os.path.join(PROCESSED_DATA_DIR, "train_processed.csv")
    processed_test_path = os.path.join(PROCESSED_DATA_DIR, "test_processed.csv")
    
    train_df_processed.to_csv(processed_train_path, index=False)
    test_df_processed.to_csv(processed_test_path, index=False)
    
    print(f"\nProcessed data saved to:")
    print(f"- {processed_train_path}")
    print(f"- {processed_test_path}")
    print("\nPreparation complete. You can now run 02_train.py")