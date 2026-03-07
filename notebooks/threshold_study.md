# Semantic Cache Threshold Study

This document records the empirical behaviour of the semantic cache at `CACHE_THRESHOLD = 0.90` using the `all-MiniLM-L6-v2` embedding model.

## Core Design Tension

The choice of `θ = 0.90` establishes a strict boundary between precision and recall:

| θ Threshold | Paraphrase Behaviour | Trade-off |
| :--- | :--- | :--- |
| **0.85** | Likely cache hit | Faster, but risks returning wrong results for polysemous queries or loose matches. |
| **0.90** | Cache miss — recomputes | Slower, but guarantees fresh, accurate search for distinct phrasings. |
| **0.95** | Cache miss | Almost never fires, effectively negating the benefit of a semantic cache. |

## Empirical Query Pairs

We tested four distinct query sequences to validate the cache hit/miss logic and cluster routing.

**Base Query A:** `"what programming languages are best for windows?"`
**Dominant Cluster:** 5

| Query B (The Paraphrase) | Cosine Similarity to Query A | Hit at θ=0.90? | Notes |
| :--- | :--- | :--- | :--- |
| `"what programming languages are best for windows?"` | `1.000` | **Yes** | Exact text repeat. Now natively evaluated via O(1) hash map lookup in `cache.py` to bypass floating-point cosine logic entirely. |
| `"which programming languages work best on Windows?"` | `0.963` | **Yes** | A tight grammatical paraphrase. Safely clears the 0.90 barrier. |
| `"best coding languages for windows development"` | `0.845` | **No** | A looser semantic paraphrase. Misses the 0.90 threshold, though it correctly routed to the same **Cluster 5**. |
| `"what is the latest news on space exploration?"` | `< 0.200` | **No** | Completely unrelated query. Correctly routed to **Cluster 1** (`sci.space`) and missed the cache. |

### Analysis of the "Near-Miss"

The pair:
- **A:** `"what programming languages are best for windows?"`
- **B:** `"best coding languages for windows development"`

Perfectly demonstrates the system at work. Upon visual inspection, both queries return nearly identical documents (`doc_01544` and `doc_04700`) in their top 3 results, proving they share the exact same user intent. 

However, their mathematical cosine similarity in the 384-dimensional space is only **`0.8454`**. 

Because we configured our strict `θ=0.90` barrier, the cache forced a miss and re-ran the full `FlatVectorIndex` exact search. This proves our cache will heavily prioritize accuracy (avoiding false positives) over speed, which is the mathematically correct default for this dataset scale.
