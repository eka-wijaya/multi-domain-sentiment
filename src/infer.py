# src/infer.py
from pathlib import Path
import json
from typing import List, Dict

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = Path("artifacts/model")

class SentimentPipeline:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)

        with open(model_dir / "label_map.json") as f:
            lm = json.load(f)
        self.id2label = {int(k): v for k, v in lm["id2label"].items()}

    @torch.inference_mode()
    def predict(self, texts: List[str]) -> List[Dict]:
        enc = self.tokenizer(
            texts, truncation=True, padding=True, max_length=160, return_tensors="pt"
        ).to(self.device)
        logits = self.model(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)

        out = []
        for i, text in enumerate(texts):
            label_id = int(preds[i])
            out.append({
                "text": text,
                "label": self.id2label[label_id],
                "confidence": float(probs[i][label_id]),
                "probs": {self.id2label[j]: float(probs[i][j]) for j in range(probs.shape[1])},
            })
        return out

# Quick manual test
if __name__ == "__main__":
    pipe = SentimentPipeline()
    samples = [
        "Absolutely love this keyboard! Works perfectly.",
        "Just another day... nothing special.",
        "Problem persists after the suggested fix. Really frustrating.",
    ]
    for res in pipe.predict(samples):
        print(res)