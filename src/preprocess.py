# src/preprocess.py
import json
import re
from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

ARTIFACT_DIR = Path("artifacts")
DATA_DIR = ARTIFACT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW = DATA_DIR / "raw.csv"
LABEL_MAP = DATA_DIR / "label_map.json"

CLEANED = DATA_DIR / "cleaned.csv"
TRAIN = DATA_DIR / "train.csv"
VAL = DATA_DIR / "val.csv"
TEST = DATA_DIR / "test.csv"

def basic_clean(text: str) -> str:
    # Lowercase (leave emojis), normalize urls/handles/hashtags, collapse spaces, trim
    t = text

    # Normalize URLs and @handles to placeholders (keeps model focused on sentiment words)
    t = re.sub(r"http[s]?://\S+", " <URL> ", t, flags=re.IGNORECASE)
    t = re.sub(r"@\w+", " <USER> ", t)
    # Normalize hashtags but keep the word (e.g., #great -> great)
    t = re.sub(r"#(\w+)", r" \1 ", t)

    # Reduce repeated punctuation & letters (cooool -> cool)
    t = re.sub(r"([!?.,])\1{2,}", r"\1\1", t)  # cap repeats of punctuation to 2
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)       # cap repeated characters to 2

    # Lowercase after placeholders to preserve bracket casing
    t = t.lower()

    # Collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t

def stratified_splits(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Stratify by (domain, label) combo to maintain both distributions
    df = df.copy()
    df["strata"] = df["domain"].astype(str) + "_" + df["label"].astype(str)

    train_df, temp_df = train_test_split(
        df, test_size=test_size + val_size, stratify=df["strata"], random_state=seed
    )
    # Recompute strata for temp to ensure exact stratification on second split
    temp_df = temp_df.copy()
    temp_df["strata"] = temp_df["domain"].astype(str) + "_" + temp_df["label"].astype(str)

    rel_val = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(
        temp_df, test_size=1 - rel_val, stratify=temp_df["strata"], random_state=seed
    )

    for d in (train_df, val_df, test_df):
        d.drop(columns=["strata"], inplace=True)
    return train_df, val_df, test_df

def main():
    assert RAW.exists(), f"Missing raw dataset at {RAW}. Run: python -m src.data_gen"

    with open(LABEL_MAP) as f:
        label_map = json.load(f)

    df = pd.read_csv(RAW)

    # Basic cleaning
    df["text_clean"] = df["text"].astype(str).apply(basic_clean)

    # Minimal sanity: if cleaning somehow empties text, fall back to original
    empty_mask = df["text_clean"].str.len() < 2
    df.loc[empty_mask, "text_clean"] = df.loc[empty_mask, "text"].astype(str)

    # Save a cleaned full copy (optional, handy for EDA)
    df.to_csv(CLEANED, index=False)

    # Columns the trainer expects
    keep_cols = ["id", "domain", "text_clean", "label", "label_text"]
    df_kept = df[keep_cols].rename(columns={"text_clean": "text"})

    # Make splits
    train_df, val_df, test_df = stratified_splits(df_kept, test_size=0.15, val_size=0.15, seed=42)

    # Persist
    train_df.to_csv(TRAIN, index=False)
    val_df.to_csv(VAL, index=False)
    test_df.to_csv(TEST, index=False)

    print(f"[preprocess] cleaned -> {CLEANED}")
    print(f"[preprocess] train/val/test -> {TRAIN} / {VAL} / {TEST}")
    print("\n[preprocess] Size by split:")
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(name, len(d))
    print("\n[preprocess] Label distribution (train):")
    print(train_df.groupby(["domain", "label"]).size())

if __name__ == "__main__":
    main()