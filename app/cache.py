"""
app/cache.py
─────────────────────────────────────────────────────────────────────────────
Hand-written semantic cache — LRU eviction + TTL sweep + cluster filtering.

No Redis. No memcached. Pure Python + asyncio + OrderedDict.
See DESIGN.md §8 for full design rationale.

Third-party imports needed:
    pip install numpy==1.26.4
(asyncio and collections are stdlib)
"""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


# ── Entry dataclass ────────────────────────────────────────────────────────────

@dataclass
class CacheEntry:
    query_text:      str
    embedding:       np.ndarray   # (384,) L2-normed query vector
    memberships:     np.ndarray   # (K,) cluster membership vector
    dominant_cluster: int
    result:          list[dict]   # top-K search results from FlatVectorIndex
    timestamp:       float        # time.time() at insertion
    hit_count:       int = 0


# ── Semantic cache ─────────────────────────────────────────────────────────────

class SemanticCache:
    """
    Cluster-filtered semantic cache with LRU eviction and TTL sweep.

    Design
    ------
    OrderedDict  → O(1) LRU promotion (move_to_end) and eviction (popitem)
    _cluster_index → dict[cluster_id, dict[key, None]] for O(1) key lookup
                     per cluster — avoids O(N) list scan on eviction
    asyncio.Lock → full lock on reads AND writes (see DESIGN.md §8)
    """

    def __init__(
        self,
        threshold:   float = 0.90,
        max_size:    int   = 1000,
        ttl_seconds: float = 3600.0,
    ) -> None:
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()

        # dict-as-set: cluster_id → {key: None}
        # Using dict-as-set gives O(1) removal (del d[k]) vs O(n) for list.remove()
        self._cluster_index: dict[int, dict[str, None]] = {}

        self._threshold = threshold
        self._max_size  = max_size
        self._ttl       = ttl_seconds

        self._hit_count  = 0
        self._miss_count = 0

        # Single lock — guards both reads and writes to prevent LRU race conditions
        # (see DESIGN.md §8 "Why lock reads too")
        self._lock = asyncio.Lock()

    # ── Lookup ─────────────────────────────────────────────────────────────

    async def get(
        self,
        query_text:  str,
        query_vec:   np.ndarray,
        memberships: np.ndarray,
    ) -> CacheEntry | None:
        """
        Cluster-filtered semantic lookup.

        0. O(1) Exact string match first (bypasses clustering entirely).
        1. Identify top-2 candidate clusters by membership score
        2. Collect candidate entry keys from _cluster_index
        3. For each candidate: check TTL, then compute cosine similarity
           cosine_sim = np.dot(query_vec, entry.embedding)  (both L2-normed)
        4. Return best entry if max_sim >= threshold; else None
        """
        async with self._lock:
            now = time.time()

            # 0. Fast-path: Exact structural match
            entry = self._store.get(query_text)
            if entry is not None and (now - entry.timestamp <= self._ttl):
                self._store.move_to_end(query_text)
                entry.hit_count += 1
                self._hit_count += 1
                return entry

            # Top-2 clusters by membership (boundary queries may straddle two)
            top_cluster_indices = np.argsort(memberships)[-2:]

            best_sim   = -1.0
            best_entry: CacheEntry | None = None

            for cluster_id in top_cluster_indices:
                candidates = self._cluster_index.get(int(cluster_id), {})
                for key in list(candidates.keys()):
                    entry = self._store.get(key)
                    if entry is None:
                        continue

                    # TTL check — treat expired entries as misses
                    if now - entry.timestamp > self._ttl:
                        continue

                    # Cosine similarity (both vectors are L2-normalised at insert time)
                    sim = float(np.dot(query_vec, entry.embedding))

                    if sim > best_sim:
                        best_sim   = sim
                        best_entry = entry

            if best_sim >= self._threshold and best_entry is not None:
                # LRU promotion
                self._store.move_to_end(best_entry.query_text)
                best_entry.hit_count += 1
                self._hit_count += 1
                return best_entry

            self._miss_count += 1
            return None

    # ── Insert ─────────────────────────────────────────────────────────────

    async def put(self, key: str, entry: CacheEntry) -> None:
        """
        Insert entry with LRU eviction if at capacity.

        If the key already exists, promote it and return (idempotent).
        """
        async with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return

            self._store[key] = entry

            # Update cluster index
            cluster = entry.dominant_cluster
            if cluster not in self._cluster_index:
                self._cluster_index[cluster] = {}
            self._cluster_index[cluster][key] = None

            # LRU eviction: pop oldest entries until within max_size
            while len(self._store) > self._max_size:
                oldest_key, oldest_entry = self._store.popitem(last=False)
                c = oldest_entry.dominant_cluster
                if c in self._cluster_index:
                    self._cluster_index[c].pop(oldest_key, None)

    # ── TTL background sweep ────────────────────────────────────────────────

    async def _sweep_expired(self) -> None:
        """
        Background asyncio task — evicts TTL-expired entries every 5 minutes.

        Must be started inside the FastAPI lifespan() — NOT at module import
        time — so it runs on the correct event loop.
        """
        while True:
            await asyncio.sleep(300)          # 5-minute sweep interval
            now = time.time()
            async with self._lock:
                expired = [
                    k for k, v in self._store.items()
                    if now - v.timestamp > self._ttl
                ]
                for k in expired:
                    entry = self._store.pop(k)
                    c = entry.dominant_cluster
                    if c in self._cluster_index:
                        self._cluster_index[c].pop(k, None)

                if expired:
                    log.info("TTL sweep evicted %d entries.", len(expired))

    # ── Stats & flush ───────────────────────────────────────────────────────

    def stats(self) -> dict:
        total = self._hit_count + self._miss_count
        return {
            "total_entries": len(self._store),
            "hit_count":     self._hit_count,
            "miss_count":    self._miss_count,
            "hit_rate":      self._hit_count / total if total > 0 else 0.0,
        }

    async def flush(self) -> None:
        """Flush all entries and reset counters (used by DELETE /cache)."""
        async with self._lock:
            self._store.clear()
            self._cluster_index.clear()
            self._hit_count  = 0
            self._miss_count = 0
        log.info("Cache flushed.")
