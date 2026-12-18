# NutriBot PK – RAG over the Food Composition Table for Pakistan (2001)

A free, lightweight Retrieval-Augmented Generation app:

- **Knowledge base:** Food Composition Table for Pakistan (Revised 2001). It has 198 foods × 19 nutrients, RDAs, the food basket, weaning mixes, 17 traditional dishes and methodology notes.
- **Embeddings:** `fastembed` (ONNX, CPU, no PyTorch), built at startup.
- **Vector store:** FAISS (`IndexFlatIP`, cosine).
- **Hybrid retrieval:** FAISS semantic search plus exact food-name matching (English and Urdu), plus precomputed ranking chunks, so "which food has the most iron?" works.
- **LLM:** Groq API (`llama-3.3-70b-versatile`, with automatic fallback to `llama-3.1-8b-instant`).
- **UI:** a built-in chat page served by Flask.

> The PDF is a scanned image with no text layer, so its tables were transcribed into `app.py`.
> The PDF does not need to be in the repo.
> A few printed values look like misprints in the source (e.g. okra vitamin A 70830, turmeric thiamin 16.8). They are flagged and excluded from rankings.

## 1. Get a free Groq API key
Create a key at https://console.groq.com/keys (free tier).

## 2. Run in Google Colab (free)
Upload `app.py` and `requirements.txt` to the Colab file panel, then run:

```python
!pip install -q -r requirements.txt

import os
os.environ["GROQ_API_KEY"] = "gsk_xxx"      # or add a Colab Secret named GROQ_API_KEY

import app as rag
rag.wait_ready()                              # builds embeddings (~30-60 s)
print(rag.answer("How much vitamin C is in 100 g of guava?")[0])

rag.run_colab()                               # optional: chat UI inside Colab
```

## 3. Upload to GitHub (through the UI)
1. Go to github.com → **New repository** (e.g. `nutribot-pk`) → Create.
2. Click **Add file → Upload files**.
3. Drag in `app.py`, `requirements.txt` and `readme.md`, then click **Commit changes**.

## 4. Deploy on Render (free)
1. Go to https://render.com → **New → Web Service** → connect your GitHub repo.
2. Settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT`
   - **Instance type:** Free
3. **Environment variables:**
   - `GROQ_API_KEY` = your key
   - `PYTHON_VERSION` = `3.11.9`
   - (optional) `GROQ_MODEL` = `llama-3.3-70b-versatile,llama-3.1-8b-instant`
4. Click **Create Web Service**. When the logs show `Index ready`, open your `onrender.com` URL.

### Free-tier notes
- The service sleeps after ~15 min idle. The first request after sleep takes about 30–60 s while the embedding model downloads and the index rebuilds. The chat page shows a "building" status meanwhile.
- Keep `--workers 1` to stay within 512 MB RAM. If memory is tight, set `EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2`.
- Groq's free tier has rate limits. If you hit one, the app falls back to the 8B model.

## Local run
```bash
pip install -r requirements.txt
export GROQ_API_KEY=gsk_xxx
python app.py            # http://localhost:8000
python app.py --cli      # terminal chat
```

## Example questions
- *Palak mein kitna iron hota hai?*
- *Which fruits are richest in vitamin C?*
- *Compare cooked chickpeas and cooked masoor lentils.*
- *How many calories in 2 chapatis (about 80 g each)?*
- *What is the RDA of iron for pregnant women?*
- *Give the recipe and nutrients of haleem.*

## Endpoints
- `GET /` – chat UI
- `POST /ask` – `{"question": "...", "history": [...]}` → `{"answer": "...", "sources": [...]}`
- `GET /health` – index status
