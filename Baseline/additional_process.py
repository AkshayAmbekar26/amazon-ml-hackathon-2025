# 01_augment_processed_csv.py
import pandas as pd
import numpy as np
import os
import re

PROCESSED_DIR = "processed"
TRAIN = os.path.join(PROCESSED_DIR, "train_processed.csv")
TEST  = os.path.join(PROCESSED_DIR, "test_processed.csv")

def guess_brand(s: str) -> str:
    s = str(s or "")
    # crude brand guess: take the text before first -, |, :, or ,
    parts = re.split(r'[\-\|\,:]', s, maxsplit=1)
    return parts[0].strip().lower()[:40] if parts else ""

def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # safety casts
    df['catalog_content'] = df['catalog_content'].astype(str)
    if 'cleaned_text' not in df.columns:
        df['cleaned_text'] = df['catalog_content'].str.lower()
    else:
        df['cleaned_text'] = df['cleaned_text'].astype(str)

    # brand-ish feature
    if 'brand_guess' not in df.columns:
        df['brand_guess'] = df['catalog_content'].apply(guess_brand)
    else:
        df['brand_guess'] = df['brand_guess'].fillna("").astype(str).str.lower().str[:40]

    # simple text meta-features
    df['len_chars']  = df['cleaned_text'].str.len().clip(0, 2000)
    df['len_words']  = df['cleaned_text'].str.split().apply(len).clip(0, 500)
    df['num_digits'] = df['cleaned_text'].str.count(r'\d+').clip(0, 100)

    # ipq safety + z-score
    df['ipq']    = pd.to_numeric(df.get('ipq', 1.0), errors='coerce').fillna(1.0).clip(lower=0.0, upper=1e5)
    mu, sd      = df['ipq'].mean(), df['ipq'].std() + 1e-8
    df['ipq_z'] = (df['ipq'] - mu) / sd

    # standardize the text length features
    for c in ['len_chars','len_words','num_digits']:
        m, s = df[c].mean(), df[c].std() + 1e-8
        df[c] = (df[c] - m) / s

    return df

if __name__ == "__main__":
    assert os.path.exists(TRAIN), f"Missing: {TRAIN}"
    assert os.path.exists(TEST),  f"Missing: {TEST}"

    tr = pd.read_csv(TRAIN)
    te = pd.read_csv(TEST)

    tr = enrich(tr)
    te = enrich(te)

    tr.to_csv(TRAIN, index=False)
    te.to_csv(TEST,  index=False)
    print("✅ Augmented CSVs in-place with brand_guess + numeric meta-features.")
