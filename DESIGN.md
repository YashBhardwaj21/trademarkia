# Design Decisions

## Clustering Architecture
- **Pure NumPy Fuzzy C-Means (FCM):** We chose to implement FCM entirely from scratch using vectorized NumPy operations instead of relying on `skfuzzy` or `sklearn`. This ensures minimal dependencies and complete control over the clustering process. Initialization uses a custom K-Means++ implementation to avoid degenerate random assignments in high-dimensional space.
- **UMAP Dimensionality Reduction:** We use UMAP to reduce the normalized 384-dimensional embeddings down to 15 dimensions prior to clustering. FCM struggles with the curse of dimensionality; reducing to 15 dimensions allows the distance metrics to remain meaningful while preserving local and global semantic structure.
- **Query-Time Optimization (The "384-D Mapping" Trick):** Running UMAP is computationally expensive and stateful. We cannot afford to run UMAP on every incoming user query at runtime. Instead, after training FCM on the 15-D UMAP space, we "harden" the fuzzy assignments (argmax) and compute the exact mean of the original 384-D embeddings for each cluster. At query time, we simply calculate the cosine similarity between the query's 384-D vector and these K 384-D centroids. This enables sub-millisecond cluster routing.

## K-Selection and Cluster Validity
- **Automated K-Selection:** We implemented automated scanning of K using three cluster validity metrics: Xie-Beni Index (XB), Partition Coefficient (PC), and Partition Entropy (PE).
- **The Xie-Beni (XB) Index:** XB is used as the primary metric for selecting the optimal K. It perfectly balances fuzzy compactness (variance within clusters) against cluster separation (distance between centroids). The K that minimizes XB is selected automatically.
- **K=8 Instability (Mini Dataset):** During testing on the 1,529 document `mini_newsgroups` dataset, a significant anomaly was observed at K=8. The XB index would frequently spike to >1.3, while surrounding values (K=7, K=9) remained ~0.2-0.3. Repeated independent runs with different random seeds confirmed this is an instability inherent to the geometry of the mini dataset in UMAP space, rather than a single bad initialization. The algorithm correctly avoids K=8 and typically selects K=11 for the mini dataset.

## Caching Strategy
- **Semantic Cache:** A custom LRU cache prevents redundant embedding and indexing operations. Instead of strict keyword caching, we use cosine similarity against past queries.
- **Threshold Sensitivity:** The cache threshold (θ) defines what constitutes a "semantic hit". A threshold of 0.90 is recommended as it provides a strong balance between catching rephrasings and avoiding false positives.
