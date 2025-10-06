# Multi-Domain Sentiment Analysis API (DistilBERT + FastAPI)

A compact, production-ish demo that shows **end-to-end AI engineering**:  
synthetic data → preprocessing → fine-tune DistilBERT → FastAPI inference → Docker packaging.

> **Important:** This repository does **not** include trained model weights.  
> You’ll train the model locally (fast) and it will be saved under `artifacts/model/`.

---

## Why this project?

- Demonstrates the full workflow you’d perform on a real team, but simplified.
- Clear separation of concerns:
  - `src/data_gen.py` – synthetic multi-domain data (reviews, social, support)
  - `src/preprocess.py` – light cleaning + stratified train/val/test splits
  - `src/train.py` – DistilBERT fine-tuning with TensorBoard logs
  - `src/infer.py` – reusable inference helper
  - `src/api/main.py` – FastAPI app with `/predict`
- Lightweight experiment tracking via **TensorBoard**.
- Dockerized API for portable serving.

---

## Repo Structure

```

multi-domain-sentiment/
├─ README.md
├─ LICENSE
├─ requirements.txt
├─ .gitignore
├─ .dockerignore
├─ Dockerfile
├─ docker-compose.yml
├─ scripts/
│  ├─ train.sh           # data -> preprocess -> train
│  ├─ run_api.sh         # uvicorn dev server
│  └─ demo.py            # small client that hits /predict and prints a table
├─ artifacts/
│  ├─ .gitkeep           # model/logs will be generated here after training
│  ├─ model/             # (created after training) saved model + tokenizer
│  └─ logs/              # (created by training) tensorboard logs
└─ src/
├─ data_gen.py
├─ preprocess.py
├─ train.py
├─ infer.py
└─ api/
└─ main.py         # FastAPI app

````

---

## Requirements

- Python 3.11 (recommended)
- macOS/Linux/WSL (Windows works too)
- (Optional) Docker + Docker Compose for containerized serving

---

## Setup (from scratch)

```bash
# 1) Clone
git clone https://github.com/<your-user>/multi-domain-sentiment.git
cd multi-domain-sentiment

# 2) Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt
````

---

## Workflow at a Glance

1. **Generate data** → `artifacts/data/raw.csv`
2. **Preprocess & split** → `train.csv`, `val.csv`, `test.csv`
3. **Train** (fine-tune DistilBERT) → saves model to `artifacts/model/`
4. **Serve** with FastAPI → `/predict` endpoint (local or Docker)

---

## Train your own model (required)

> We do **not** commit large model files. Run the following to produce `artifacts/model/`.

### All-in-one

```bash
bash scripts/train.sh
```

### Or step-by-step

```bash
# 1) Generate synthetic multi-domain data
python -m src.data_gen

# 2) Preprocess & create splits
python -m src.preprocess

# 3) Fine-tune DistilBERT (saves to artifacts/model/)
python -m src.train
```

**TensorBoard (optional):**

```bash
tensorboard --logdir artifacts/logs
```

**Adjust training quickly via env vars:**

```bash
EPOCHS=3 BATCH_SIZE=16 MAX_LEN=160 python -m src.train
```

---

## Local API Usage

### Start the server

```bash
bash scripts/run_api.sh
# or
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open docs:
`http://localhost:8000/docs`

### Health

```bash
curl -s http://localhost:8000/healthz | jq
```

### Predict (single)

```bash
curl -s -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"Absolutely love this keyboard! Works perfectly."}'
```

### Predict (batch)

```bash
curl -s -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"texts":["Just another day... nothing special.","Problem persists after the fix."]}'
```

### Demo script

```bash
python scripts/demo.py
```

**Response shape**

```json
{
  "items": [
    {
      "label": "positive",
      "confidence": 0.98,
      "probs": {"negative": 0.01, "neutral": 0.01, "positive": 0.98}
    }
  ]
}
```

> Note: The API omits raw input text from the response by default (privacy).
> You can re-enable it in `src/infer.py` / API mapping if needed.

---

## Docker (optional, when you have resources)

**Build & run**

```bash
docker compose build
docker compose up
# → http://localhost:8000/docs
```

The container reads the model from `${MODEL_PATH}` (default `/app/artifacts/model`).
The compose file mounts your local `./artifacts` folder so the container can use your trained model.

**Health & predict inside Docker**

```bash
curl -s http://localhost:8000/healthz | jq
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"This product is amazing!"}' | jq
```

---

## Configuration

Environment variables (sensible defaults):

* **Training**

  * `MODEL_NAME` (default `distilbert-base-uncased`)
  * `EPOCHS`, `BATCH_SIZE`, `MAX_LEN`, `LR`, `SEED`
* **API**

  * `MODEL_PATH` (default `artifacts/model`)
  * `MAX_BATCH` (default `64`)
  * `TOKENIZERS_PARALLELISM=false` to silence fork warnings

---

## Troubleshooting

* **“Model directory not found”** when starting API
  → Run training first; ensure `artifacts/model/` exists.

* **Version mismatches (transformers/accelerate)**
  → The training script includes compatibility shims. If needed:

  ```bash
  pip install -U "transformers>=4.40,<5" "accelerate>=0.28,<1"
  ```

* **Disk space tight**

  * Remove caches: `rm -rf ~/.cache/huggingface ~/.cache/torch`
  * Keep HF cache in repo (easy cleanup): `export HF_HOME="$(pwd)/.hf_home"`

* **Slow CPU training**

  * Lower `EPOCHS`, `MAX_LEN`, or `N_PER_DOMAIN` (env var in `src/data_gen.py`).

---

## FAQ

**Q: Why isn’t the trained model committed?**
A: To keep the repo light and vendor-agnostic. Anyone can reproduce locally with a single command.

**Q: Can I use this on my own data?**
A: Yes—swap `src/data_gen.py` with your dataset loader and keep the same columns.

**Q: Is this production-ready?**
A: It’s a **portfolio-grade** skeleton. Add auth, observability, scaling, CI/CD, and robust testing for production.

---

## License

MIT — see [LICENSE](./LICENSE).