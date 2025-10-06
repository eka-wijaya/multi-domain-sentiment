# src/train.py
import os
import json
import inspect
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

# Silence the tokenizers fork warning (cosmetic)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# --- Accelerate compatibility shim ------------------------------------------
# Fixes: TypeError: Accelerator.unwrap_model() got an unexpected kwarg 'keep_torch_compile'
try:
    from accelerate import Accelerator  # type: ignore

    _sig_unwrap = inspect.signature(Accelerator.unwrap_model)
    if "keep_torch_compile" not in _sig_unwrap.parameters:
        _orig_unwrap = Accelerator.unwrap_model

        def _unwrap_compat(self, model, *args, **kwargs):
            kwargs.pop("keep_torch_compile", None)
            return _orig_unwrap(self, model, *args, **kwargs)

        Accelerator.unwrap_model = _unwrap_compat  # monkey-patch
        print("[compat] Patched accelerate.Accelerator.unwrap_model to ignore keep_torch_compile")
except Exception:
    pass
# ---------------------------------------------------------------------------

# Optional EarlyStopping if available (won't matter much since we disabled checkpoints)
try:
    from transformers import EarlyStoppingCallback  # type: ignore
    _HAS_EARLY_STOP = True
except Exception:
    _HAS_EARLY_STOP = False

# ------------------ Paths & config ------------------
ARTIFACT_DIR = Path("artifacts")
DATA_DIR = ARTIFACT_DIR / "data"
MODEL_DIR = ARTIFACT_DIR / "model"
LOG_DIR = ARTIFACT_DIR / "logs"
CKPT_DIR = ARTIFACT_DIR / "tmp_checkpoints"  # temp folder (we'll avoid writing here anyway)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN = DATA_DIR / "train.csv"
VAL = DATA_DIR / "val.csv"
TEST = DATA_DIR / "test.csv"
LABEL_MAP = DATA_DIR / "label_map.json"

MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased")
MAX_LEN = int(os.getenv("MAX_LEN", 160))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
EPOCHS = int(os.getenv("EPOCHS", 3))
LR = float(os.getenv("LR", 5e-5))
SEED = int(os.getenv("SEED", 42))

torch.manual_seed(SEED)
np.random.seed(SEED)

assert TRAIN.exists() and VAL.exists() and TEST.exists(), \
    "Missing train/val/test CSVs. Run: python -m src.data_gen && python -m src.preprocess"

with open(LABEL_MAP) as f:
    lm = json.load(f)
LABEL2ID: Dict[str, int] = lm["label2id"]
ID2LABEL: Dict[int, str] = {int(k): v for k, v in lm["id2label"].items()}
NUM_LABELS = len(LABEL2ID)

# ------------------ Data loading ------------------
def load_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = {"text", "label"}
    assert needed.issubset(df.columns), f"{path} must contain {needed}"
    return df

train_df = load_df(TRAIN)
val_df = load_df(VAL)
test_df = load_df(TEST)

# ------------------ Tokenization ------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

@dataclass
class EncodedDataset(torch.utils.data.Dataset):
    encodings: Dict[str, List[int]]
    labels: List[int]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

def tokenize_texts(texts: List[str]):
    return tokenizer(
        texts,
        truncation=True,
        padding=False,      # dynamic padding via collator
        max_length=MAX_LEN,
    )

train_enc = tokenize_texts(train_df["text"].tolist())
val_enc   = tokenize_texts(val_df["text"].tolist())
test_enc  = tokenize_texts(test_df["text"].tolist())

train_ds = EncodedDataset(train_enc, train_df["label"].astype(int).tolist())
val_ds   = EncodedDataset(val_enc,   val_df["label"].astype(int).tolist())
test_ds  = EncodedDataset(test_enc,  test_df["label"].astype(int).tolist())

# ------------------ Model ------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)

# ------------------ Metrics ------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    pr, rc, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": pr, "recall": rc, "f1": f1}

# ------------------ TrainingArguments (checkpointing disabled) ---------------
def make_training_args() -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__)
    params = set(sig.parameters.keys())

    kwargs = {
        "output_dir": str(CKPT_DIR),
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE,
        "num_train_epochs": EPOCHS,
        "learning_rate": LR,
        "weight_decay": 0.01,
        "seed": SEED,
        "logging_steps": 50,
    }

    if "logging_dir" in params:
        kwargs["logging_dir"] = str(LOG_DIR)
    if "fp16" in params:
        kwargs["fp16"] = torch.cuda.is_available()
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = 0.1

    # Evaluate each epoch
    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluate_during_training" in params:
        kwargs["evaluate_during_training"] = True

    # *** Disable checkpoint saving to avoid optimizer/scheduler writes ***
    if "save_strategy" in params:
        kwargs["save_strategy"] = "no"  # no checkpoints
    elif "save_steps" in params:
        kwargs["save_steps"] = 10**12   # effectively never
    # If present, make sure we don't expect a best checkpoint
    if "load_best_model_at_end" in params:
        kwargs["load_best_model_at_end"] = False
    if "save_total_limit" in params:
        kwargs["save_total_limit"] = 1
    if "metric_for_best_model" in params:
        kwargs["metric_for_best_model"] = "f1"
    if "greater_is_better" in params:
        kwargs["greater_is_better"] = True
    if "report_to" in params:
        kwargs["report_to"] = ["tensorboard"]
    if "save_safetensors" in params:
        kwargs["save_safetensors"] = True

    return TrainingArguments(**kwargs)

args = make_training_args()
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

callbacks = []
if _HAS_EARLY_STOP:
    # Early stopping requires checkpoints to load the "best" model.
    # Since checkpoints are off, this has little effect; include only if supported.
    callbacks.append(EarlyStoppingCallback(early_stopping_patience=2))

trainer_kwargs = {
    "model": model,
    "args": args,
    "train_dataset": train_ds,
    "eval_dataset": val_ds,
    "data_collator": data_collator,
    "compute_metrics": compute_metrics,
}
# tokenizer arg is deprecated on newest versions but needed on some older ones
trainer_sig = inspect.signature(Trainer.__init__)
if "tokenizer" in trainer_sig.parameters:
    trainer_kwargs["tokenizer"] = tokenizer
if callbacks:
    trainer_kwargs["callbacks"] = callbacks

trainer = Trainer(**trainer_kwargs)

# ------------------ Train ------------------
train_output = trainer.train()
print("\n[train] Finished. Best/last metrics:", getattr(train_output, "metrics", {}))

# ------------------ Evaluate on val + test ------------------
val_metrics = trainer.evaluate(eval_dataset=val_ds)
print("\n[eval/val]", val_metrics)
test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
print("\n[eval/test]", test_metrics)

# ------------------ Save FINAL model (only) ------------------
save_dir = MODEL_DIR
trainer.model.save_pretrained(save_dir, safe_serialization=True)
tokenizer.save_pretrained(save_dir)

with open(save_dir / "label_map.json", "w") as f:
    json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)

with open(save_dir / "MODEL_CARD.md", "w") as f:
    f.write(f"""# Multi-Domain Sentiment (DistilBERT)
- base: {MODEL_NAME}
- epochs: {EPOCHS}
- batch_size: {BATCH_SIZE}
- max_len: {MAX_LEN}
- seed: {SEED}

## Validation
{json.dumps(val_metrics, indent=2)}

## Test
{json.dumps(test_metrics, indent=2)}
""")

print(f"\n[saved] Model + tokenizer -> {save_dir}")
print(f"[tensorboard] tensorboard --logdir {LOG_DIR}")