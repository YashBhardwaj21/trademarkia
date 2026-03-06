# DESIGN.md — Engineering Rationale

This document explains every significant design decision in the Semantic Search System.
Code comments explain *what* the code does; this document explains *why*.

---

## 1. Embedding Model: `all-MiniLM-L6-v2`

**Decision**: Use `sentence-transformers/all-MiniLM-L6-v2` to produce 384-dimensional embeddings.

| Criterion | `all-MiniLM-L6-v2` | `all-mpnet-base-v2` |
|-----------|-------------------|---------------------|
| Embedding dim | 384 | 768 |
| Speed (20k docs, CPU) | ~3–5 min | ~15–20 min |
| MTEB retrieval score | 49.9 | 57.0 |
| RAM (model) | ~90 MB | ~420 MB |
| RAM (index) | ~22 MB | ~44 MB |

**Rationale**: The marginal quality improvement of `mpnet` (~7 MTEB points) does not justify a 4× speed penalty and a 5× memory footprint increase for a 20k-document corpus. `MiniLM` is the right fit for this scale. If this scaled to 500k+ documents, `mpnet` would merit reconsideration.

---

## 2. Vector Index: Custom Flat NumPy Index (not HNSW/FAISS)

**Decision**: Build a flat exact-search index using NumPy matrix operations.

**Rationale**: At N=18,000 documents and d=384 dimensions, a single query requires:

```
18,000 × 384 = 6,912,000 multiply-accumulate operations
```

On modern CPUs with BLAS-accelerated NumPy, this completes in **~5–15 ms** — well within acceptable latency. HNSW approximate search is warranted at **N > 1,000,000** documents, where exact search takes hundreds of milliseconds. Building HNSW from scratch at this scale would:
1. Add significant engineering complexity without measurable latency benefit
2. Obscure the more differentiating components (FCM, cache)

**Index design**: Embeddings are L2-normalised at build time, so cosine similarity becomes a simple dot product at query time. `np.argpartition` gives O(N) top-K selection versus O(N log N) for full argsort.

---

## 3. Data Cleaning Strategy

**Decision**: Apply layered cleaning on top of sklearn's built-in `remove=('headers', 'footers', 'quotes')`.

The 20 Newsgroups dataset is a realistic Usenet dump. Raw posts contain noise that degrades embedding quality:

| Noise type | Strategy | Justification |
|------------|---------|---------------|
| Email headers | sklearn's `remove=` + regex for residuals | Pure metadata; zero semantic content |
| Quote blocks (`>` prefix) | Strip lines starting with `>` | Duplicate signal from other documents; distorts centroid positions in FCM |
| Signatures (`--` boundary) | Truncate at `\n--\n` | Names and contact info add noise; not part of the argument |
| URLs / emails | Replace with `<URL>` / `<EMAIL>` tokens | Specific addresses aren't generalisable signal |
| Short documents (<50 tokens) | Drop entirely | Embedding a 3-word post produces a meaningless 384-dim vector |
| Near-duplicates | SHA-256 of first 300 chars as dedup key | Cross-posted messages would skew FCM centroids |

**What we keep deliberately**: Misspellings, informal language, and domain-specific abbreviations (`IRQ`, `SCSI`, `IIRC`). These carry genuine semantic signal — they distinguish comp.* clusters from sci.* and talk.* clusters.

---

## 4. UMAP Before FCM

**Decision**: Reduce 384-dim embeddings to 50 dims with UMAP before running FCM.

**Rationale**: In 384-dimensional space, cosine distances between random points concentrate around the same value (curse of dimensionality). This means FCM's distance-based membership function sees negligible contrast between "close" and "far" documents, producing near-uniform memberships.

UMAP (with `metric='cosine'`, `n_neighbors=15`) preserves local neighbourhood structure while drastically increasing the distance contrast. The result: FCM memberships show genuine variation between 0.05 and 0.90, making the fuzzy structure meaningful.

**Why 50 dims, not 2**: 2 dims (used for visualisation) loses too much global structure. 50 dims retains >95% of pairwise neighbourhood information while reducing computational cost by 7.7×.

**Why PCA was not used**: PCA preserves variance, not neighbourhood structure. For embedding spaces where semantic similarity is encoded in directional relationships, UMAP's manifold-aware reduction is strictly better.

**Determinism**: `random_state=42`, `n_jobs=1` — UMAP is non-deterministic by default. These settings ensure reproducible clustering across runs.

---

## 5. Fuzzy C-Means: Fuzzifier `m=2.0`

**Decision**: Use the standard fuzzifier value `m=2.0`.

The fuzzifier `m` controls how "fuzzy" the cluster boundaries are:
- `m → 1`: Approaches hard K-Means assignment
- `m → ∞`: All memberships approach 1/K (uniform; no structure)

`m=2.0` is the theoretical and empirical standard. Sensitivity analysis across `m ∈ {1.5, 2.0, 2.5}` (shown in `cluster_analysis.ipynb`) confirms:
- `m=1.5`: Memberships close to binary; boundary documents lose nuance
- `m=2.0`: Good spread; boundary documents show meaningful mixed membership
- `m=2.5`: Centroids drift; convergence slower; clusters less distinct

---

## 6. Number of Clusters K

**Decision**: K chosen by minimising Xie-Beni index and maximising Partition Coefficient, evaluated over K ∈ {8, 10, 12, 14, 16, 18, 20}.

**Why not K=20**: The 20 original labels contain significant semantic overlap:
- `comp.sys.ibm.pc.hardware` and `comp.sys.mac.hardware` share vocabulary
- `talk.politics.misc`, `talk.politics.guns`, and `talk.politics.mideast` are all politics
- `sci.crypt` and `sci.electronics` share hardware/signal vocabulary

FCM correctly merges these into fewer, semantically tighter clusters. Setting K=20 by convenience would be wrong — the label count is a historical artefact of the dataset, not a measure of semantic dimensionality.

The chosen K (documented in `data/fcm_config.json` after training) reflects the actual semantic structure of the corpus.

---

## 7. Query-Time Cluster Membership: 384-Dim Centroids (not UMAP transform)

**Decision**: Save FCM centroids in the original 384-dim embedding space (`fcm_centroids_384.npy`) and compute query-time membership directly, without calling `UMAP.transform()`.

**Rationale**: `UMAP.transform()` on a single query point runs in 100–200 ms on CPU. This would dominate query latency for every cache lookup, completely negating the cache's performance benefit.

Instead, after FCM training, we compute cluster centroids as the L2-normalised weighted mean of documents with `u[i,c] > 0.5` in the original embedding space. At query time, a single `np.linalg.norm` call against K centroids produces the membership vector in **<1 ms**.

**Approximation trade-off**: The 384-dim centroids are an approximation of the 50-dim UMAP centroids projected back to the original space. In practice, the cosine topology is well-preserved, and the approximation does not materially affect cache lookup accuracy.

---

## 8. Semantic Cache Design

**Decision**: `OrderedDict` + cluster index + full `asyncio.Lock` on both reads and writes.

### Data structure
- `OrderedDict` provides O(1) LRU insertion, promotion (`move_to_end`), and eviction (`popitem(last=False)`)
- `_cluster_index: dict[int, dict[str, None]]` — dict-as-set for O(1) key removal during eviction (vs O(n/K) for `list.remove()`)

### Why lock reads too
A naive implementation would lock only writes. But concurrent reads that both call `move_to_end()` on the same entry, where one then triggers eviction that removes the entry the other just promoted, create a race condition. At typical cache sizes (≤1000 entries) and cluster counts (12–16), locking reads adds <1 ms of contention overhead — the correctness guarantee is worth it.

### Why LRU over LFU
LRU (Least Recently Used) favours recency; LFU (Least Frequently Used) favours popularity. For news queries, topic relevance decays over time — a query cluster that was hot during a breaking news cycle becomes stale. LRU naturally evicts these without needing frequency tracking.

---

## 9. Similarity Threshold θ = 0.90 (Default)

**Decision**: Default threshold of 0.90, configurable via `CACHE_THRESHOLD` environment variable.

θ is the most consequential tunable in the system. See `notebooks/threshold_study.ipynb` for full analysis. Summary:

| θ | false positive risk | miss rate | use case |
|---|--------------------|-----------|----|
| 0.80 | High — topically different queries can hit | Very low | High-throughput, correctness not critical |
| 0.85 | Moderate | Low | Light retrieval tasks |
| **0.90** | **Low** | **Moderate** | **Production default** |
| 0.95 | Very low | High — misses paraphrases | High-stakes retrieval |
| 0.99 | Negligible | Very high — cache barely fires | Baseline / debugging |

The "net security" (internet vs. basketball) polysemy case is the key failure mode at θ<0.90. Both queries embed close in semantic space because "security" is high-frequency in both contexts. At θ=0.90, this case correctly misses (different intent); at θ=0.85, it incorrectly hits.

---

## 10. Async Safety

**Decision**: Single `asyncio.Lock` instance on the `SemanticCache` class; CPU-bound embedding offloaded to `run_in_executor`.

- `asyncio.Lock` prevents race conditions on the `OrderedDict` and cluster index under concurrent requests
- `asyncio.get_event_loop().run_in_executor(None, embedder.embed_single, query)` prevents sentence-transformer inference from blocking the event loop
- The TTL sweep task is started inside `lifespan()` (not at module import time) to ensure it runs on the correct event loop
- `sweep_task.cancel()` + `try/except asyncio.CancelledError` in shutdown prevents task leak on `SIGTERM`
