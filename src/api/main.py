# src/api/main.py
from __future__ import annotations

import os
from typing import List, Optional, Dict, Any
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from starlette.middleware.cors import CORSMiddleware

# Local inference helper
from src.infer import SentimentPipeline, MODEL_DIR

APP_NAME = "Multi-Domain Sentiment API"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR))  # default: artifacts/model

# ------------ Schemas (Pydantic v2-compatible) ------------

class PredictRequest(BaseModel):
    text: Optional[str] = Field(default=None, description="Single text to classify")
    texts: Optional[List[str]] = Field(default=None, description="Batch of texts to classify")

    @model_validator(mode="after")
    def ensure_payload(cls, values: "PredictRequest") -> "PredictRequest":
        # Accept either `text` OR `texts`
        if (values.text is None) and (values.texts is None):
            raise ValueError("Provide either `text` or `texts`.")
        if values.text is not None and values.texts is not None:
            raise ValueError("Provide only one of `text` or `texts`, not both.")
        # Normalize to texts list for downstream
        if values.text is not None:
            values.texts = [values.text]
            values.text = None
        # Basic sanity on list
        if values.texts is not None:
            if not isinstance(values.texts, list) or len(values.texts) == 0:
                raise ValueError("`texts` must be a non-empty list of strings.")
            if any((t is None) or (not isinstance(t, str)) or (not t.strip()) for t in values.texts):
                raise ValueError("Every entry in `texts` must be a non-empty string.")
            # Optional: hard cap the batch size to avoid abuse
            max_batch = int(os.getenv("MAX_BATCH", "64"))
            if len(values.texts) > max_batch:
                raise ValueError(f"Batch too large: max {max_batch} items.")
        return values

class Prediction(BaseModel):
    label: str
    confidence: float
    probs: Dict[str, float]

class PredictResponse(BaseModel):
    items: List[Prediction]

# ------------ App setup ------------

app = FastAPI(
    title=APP_NAME,
    version="0.1.0",
    summary="DistilBERT sentiment classifier for reviews/social/support.",
    description="Send a single `text` or a list of `texts` to `/predict`.",
)

# (Optional) Allow local testing from browser tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for demo; tighten in production
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# Lazy singleton pipeline
_PIPE: Optional[SentimentPipeline] = None
def get_pipeline() -> SentimentPipeline:
    global _PIPE
    if _PIPE is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model directory not found at: {MODEL_PATH}. "
                               "Train first or set MODEL_PATH env var.")
        _PIPE = SentimentPipeline(model_dir=MODEL_PATH)  # uses GPU if available
    return _PIPE

# ------------ Routes ------------

@app.get("/healthz")
def healthcheck() -> Dict[str, Any]:
    try:
        pipe = get_pipeline()
        # Tiny smoke-run with an empty list (no forward pass)
        return {
            "status": "ok",
            "model_dir": str(MODEL_PATH.resolve()),
            "labels": list(pipe.id2label.values()),
        }
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "detail": str(e)})

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        pipe = get_pipeline()
        results = pipe.predict(request.texts or [])
        # Map to schema (drop original text from response for privacy by default)
        items = [Prediction(label=r["label"], confidence=r["confidence"], probs=r["probs"]) for r in results]
        return PredictResponse(items=items)
    except ValueError as ve:
        # Validation-type errors
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        # Unexpected
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

@app.get("/")
def root():
    return {
        "name": APP_NAME,
        "docs": "/docs",
        "health": "/healthz",
        "predict": {"POST": "/predict", "schema": {"text": "str OR texts: list[str]"}},
    }