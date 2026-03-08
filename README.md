# Semantic Search System
## 20 Newsgroups · Fuzzy Clustering · Semantic Cache · FastAPI

A lightweight semantic search system built from first principles over the [20 Newsgroups dataset](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups).

**Key design choices** (see `DESIGN.md` for full rationale):
- `all-MiniLM-L6-v2` embeddings → 384-dim dense vectors, persisted as NumPy mmap
- Pure-NumPy Fuzzy C-Means (FCM) — no `skfuzzy`; K chosen by Xie-Beni + Partition Coefficient
- Hand-engineered semantic cache — no Redis; cluster-filtered lookup, LRU eviction, TTL sweep
- FastAPI with lifespan state management; single `uvicorn` startup command

---

## Quick Start

### 1. Set up the environment

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File setup_venv.ps1
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
bash setup_venv.sh
source .venv/bin/activate
```

### 2. Build the data artefacts (run in order)

```bash
# Step 1 — clean and deduplicate the corpus (~2 min)
python scripts/preprocess.py --data_dir data/full

# Step 2 — embed with all-MiniLM-L6-v2 and build flat vector index (~3-5 min on CPU)
python scripts/embed_and_index.py --data_dir data/full

# Step 3 — UMAP reduction + Fuzzy C-Means training (~10-15 min on CPU)
python scripts/cluster.py --data_dir data/full
```

Each script logs its progress and final artefact paths to stdout.

### 3. Start the API

```powershell
# Windows (PowerShell)
$env:DATA_DIR="data/full"; python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
# Linux / macOS
DATA_DIR="data/full" uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The service is live at **http://localhost:8000**. Interactive docs: **http://localhost:8000/docs**

### 4. Test the API

Open a new terminal and send your first semantic query:

```powershell
# Windows (PowerShell)
Invoke-RestMethod -Uri "http://localhost:8000/query" `
  -Method Post `
  -Body '{"query": "what programming languages are best for windows?", "top_k": 3}' `
  -ContentType "application/json" | ConvertTo-Json -Depth 10
```

```bash
# Linux / macOS
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "what programming languages are best for windows?", "top_k": 3}' | python -m json.tool
```

---

## API Reference

### `POST /query`

Semantic search with cache-first lookup.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "what programming languages are used for scientific computing?"}'
```

**Response (cache miss):**
```json
{
  "query": "what programming languages are used for scientific computing?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": [
    {"doc_id": "doc_04821", "score": 0.913, "text_snippet": "...", "category": "comp.os.ms-windows.misc"}
  ],
  "dominant_cluster": 7
}
```

**Response (cache hit — same query or paraphrase):**
```json
{
  "query": "best languages for scientific programming?",
  "cache_hit": true,
  "matched_query": "what programming languages are used for scientific computing?",
  "similarity_score": 0.923,
  "result": [...],
  "dominant_cluster": 7
}
```

### `GET /cache/stats`

```bash
curl http://localhost:8000/cache/stats
```

```json
{"total_entries": 42, "hit_count": 17, "miss_count": 25, "hit_rate": 0.405}
```

### `DELETE /cache`

Flush all cache entries and reset counters.

```bash
curl -X DELETE http://localhost:8000/cache
# → 204 No Content
```

### `GET /health`

Liveness probe for load balancers.

```bash
curl http://localhost:8000/health
```

---

## Docker (Bonus)

Populate `data/` first (see step 2 above), then:

```bash
# Build and start
# First build downloads ML dependencies (~5-8 min)
docker compose up --build

# Or run standalone
docker build -t semantic-search .

# Linux / macOS
docker run -p 8000:8000 -v $(pwd)/data:/app/data semantic-search

# Windows (PowerShell)
docker run -p 8000:8000 -v ${PWD}/data:/app/data semantic-search
```

---

## Project Structure

```
trademarkia/
├── app/
│   ├── main.py          # FastAPI app, lifespan, endpoints
│   ├── embedder.py      # sentence-transformer wrapper
│   ├── vector_index.py  # custom NumPy flat index
│   ├── clustering.py    # FCM runtime inference (384-dim centroids)
│   └── cache.py         # semantic cache (LRU + TTL + cluster filtering)
├── scripts/
│   ├── preprocess.py    # data cleaning pipeline
│   ├── embed_and_index.py  # embedding + index build
│   └── cluster.py       # UMAP + FCM training
├── notebooks/
│   ├── cluster_analysis.md      # cluster quality analysis
│   └── threshold_study.md       # θ threshold exploration
├── data/                        # gitignored; regenerate via scripts/
├── DESIGN.md                    # engineering rationale for all major decisions
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── setup_venv.sh                # Linux/macOS
└── setup_venv.ps1               # Windows PowerShell
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CACHE_THRESHOLD` | `0.90` | Cosine similarity threshold θ for cache hits |
| `CACHE_MAX_SIZE` | `1000` | Max number of entries before LRU eviction |
| `CACHE_TTL` | `3600` | Entry time-to-live in seconds |

## Semantic Cache Similarity Mechanics

The semantic cache bypasses traditional string-matching limitations by computing the instantaneous cosine similarity ($\theta$) between an incoming query vector and stored cache keys.

By default, the system enforces a strict **`CACHE_THRESHOLD` of `0.90`**.

### Why do some paraphrased queries miss?

If a user asks:
1. *"are background checks required for buying firearms at gun shows?"*
2. *"do I need to pass a background check to purchase a weapon at a gun show?"*

While human intent is identical, the underlying mathematical representation diverges due to vocabulary substitution (e.g., "required" → "need", "buying" → "purchase", "firearms" → "weapon"). This divergence can drop the cosine similarity metric to ~`0.85` - `0.88`.

Because `0.88` $< \theta_{0.90}$, the cache conservatively registers a **`cache_hit: false`** to prevent catastrophic false-positive collisions (e.g. confusing "What is a gun?" with "Where is the gun?"). 

### Tuning the Threshold Tension

Adjusting `CACHE_THRESHOLD` is a deliberate engineering tradeoff between cache hit-rate and exactitude. See `notebooks/threshold_study.md` for a comprehensive empirical breakdown.

| $\theta$ | System Behaviour under Threshold |
|---|-----------|
| **`0.80`** | **Permissive.** Aggressively catches structural paraphrases ("purchase a weapon" hits on "buying firearms"). High risk of false-positive semantic collisions. |
| **`0.85`** | **Moderate.** Excellent recall of standard grammatical paraphrases. |
| **`0.90`** | **Strict (Default).** Balances vocabulary variance while safely protecting against logical negation or structural flips. |
| **`0.95`** | **Conservative.** Requires near-identical vocabulary construction to hit. |
| **`0.99`** | **Degenerate.** Functionally degrades the semantic cache into a traditional keyword-match cache. |
