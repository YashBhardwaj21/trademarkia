"""
app/main.py
─────────────────────────────────────────────────────────────────────────────
Phase 5 — FastAPI Service

Sub-phase 5a: Setup, Pydantic models, and lifespan event.

Imports needed:
    pip install fastapi==0.111.0 uvicorn[standard]==0.29.0 pydantic==2.7.1
"""

import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.cache import CacheEntry, SemanticCache
from app.clustering import ClusteringModule
from app.embedder import Embedder
from app.vector_index import FlatVectorIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ── Global State ──────────────────────────────────────────────────────────────

class AppState:
    """Holds references to loaded models so they persist across requests."""
    cache: SemanticCache
    embedder: Embedder
    index: FlatVectorIndex
    clustering: ClusteringModule
    metadata: list[dict]

state = AppState()


# ── Pydantic Models ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class DocResult(BaseModel):
    doc_id: str
    score: float
    text_snippet: str
    category: str


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: str | None
    similarity_score: float | None
    result: list[DocResult]
    dominant_cluster: int


# ── Lifespan Event ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all models and artefacts into memory before accepting traffic.
    Clean up on shutdown.
    """
    # 1. Read environment variables
    data_dir = Path(os.getenv("DATA_DIR", "data/mini"))
    cache_thresh = float(os.getenv("CACHE_THRESHOLD", "0.90"))
    cache_size = int(os.getenv("CACHE_MAX_SIZE", "1000"))
    cache_ttl = float(os.getenv("CACHE_TTL", "3600"))

    log.info("Starting up service...")
    log.info("Using data_dir=%s", data_dir)

    # 2. Verify all files exist
    req_files = ["embeddings.npy", "metadata.json", "centroids_384.npy"]
    for f in req_files:
        if not (data_dir / f).exists():
            log.error("Missing required artefact: %s", data_dir / f)
            sys.exit(1)

    # 3. Load Cache
    log.info("Initialising SemanticCache (thresh=%.2f, size=%d, ttl=%.0f)...", 
             cache_thresh, cache_size, cache_ttl)
    state.cache = SemanticCache(
        threshold=cache_thresh, 
        max_size=cache_size, 
        ttl_seconds=cache_ttl
    )
    # Start the TTL sweep loop as a background task tied to this event loop
    asyncio.create_task(state.cache._sweep_expired())

    # 4. Load Embedder
    log.info("Loading Embedder...")
    state.embedder = Embedder()

    # 5. Load Vector Index
    log.info("Loading FlatVectorIndex...")
    state.index = FlatVectorIndex(data_dir)

    # 6. Load Clustering Module
    log.info("Loading ClusteringModule...")
    centroids = np.load(data_dir / "centroids_384.npy")
    state.clustering = ClusteringModule(centroids)

    # 7. Load Metadata
    log.info("Loading Metadata...")
    with open(data_dir / "metadata.json", encoding="utf-8") as f:
        state.metadata = json.load(f)

    # Check sync
    if len(state.metadata) != len(state.index):
        log.error("Mismatch: %d metadata docs != %d index embeddings", 
                  len(state.metadata), len(state.index))
        sys.exit(1)

    log.info("Lifespan setup complete. Ready for traffic.")
    yield
    
    # --- Shutdown ---
    log.info("Shutting down service...")


# ── App Definition ────────────────────────────────────────────────────────────

app = FastAPI(title="Semantic Search API", lifespan=lifespan)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
async def semantic_search(req: QueryRequest):
    """
    Core semantic search pipeline:
    1. Embed query (L2-normalised 384D vector)
    2. Route query to fuzzy clusters (sub-millisecond)
    3. Check semantic cache
       - If HIT: return cached results immediately
       - If MISS:
    4. Exact k-NN similarity search on FlatVectorIndex
    5. Reconstruct payload with text snippets and save to cache
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. Embed query -> (384,)
    q_vec = state.embedder.embed_single(req.query)

    # 2. Cluster Routing -> (11,) membership weights
    memberships = state.clustering.get_memberships(q_vec)
    dom_cluster = int(np.argmax(memberships))

    # 3. Cache lookup
    cached_entry = await state.cache.get(req.query, q_vec, memberships)
    if cached_entry is not None:
        # Cache hit
        # We also need to compute exact cosine sim between the query and the cache key 
        # just for the response payload completeness.
        sim = float(np.dot(q_vec, cached_entry.embedding))
        return QueryResponse(
            query=req.query,
            cache_hit=True,
            matched_query=cached_entry.query_text,
            similarity_score=sim,
            result=cached_entry.result,
            dominant_cluster=dom_cluster,
        )

    # 4. Cache miss -> Exact Search
    raw_results = state.index.query(q_vec, top_k=req.top_k)

    # 5. Reconstruct Payload
    results = [DocResult(**r) for r in raw_results]

    # Save to Cache
    import time
    new_entry = CacheEntry(
        query_text=req.query,
        embedding=q_vec,
        memberships=memberships,
        dominant_cluster=dom_cluster,
        result=[r.model_dump() for r in results],
        timestamp=time.time(),
        hit_count=0,
    )
    await state.cache.put(req.query, new_entry)

    return QueryResponse(
        query=req.query,
        cache_hit=False,
        matched_query=None,
        similarity_score=None,
        result=results,
        dominant_cluster=dom_cluster,
    )


@app.get("/cache/stats")
def cache_stats():
    """Returns hit/miss ratios and current capacity."""
    return state.cache.stats()


@app.delete("/cache", status_code=204)
async def flush_cache():
    """Wipes the semantic cache entirely."""
    await state.cache.flush()
    return


@app.get("/health")
def health_check():
    """Liveness probe."""
    return {"status": "ok"}
