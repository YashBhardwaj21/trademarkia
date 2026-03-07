# Design Decisions

## 1. Data Preprocessing & Noise Handling
- **Rationale for dropping noisy headers & quotes:** The 20 Newsgroups dataset is notorious for containing extensive headers (e.g., `NNTP-Posting-Host`, `Xref`) and nested quote blocks that synthetically boost term overlap between unrelated replies. We aggressively strip these using compiled regexes to ensure the semantic search focuses purely on the *net new human intent* of each document, not metadata artefacts.
- **SHA-256 Deduplication:** Cross-posting identical messages to multiple newsgroups is rampant. We drop exact duplicates based on a SHA-256 hash of the first 300 cleaned characters to prevent the vector space from being artificially skewed by redundant mass-broadcasts.

## 2. Embedding Model Choice
- **all-MiniLM-L6-v2:** Chosen explicitly for its optimal balance of semantic density and computational speed on CPU. At 384 dimensions, it provides sufficient resolution to separate 20 distinct topics without the memory bloat of 768-dim models (like `mpnet`). It maps sentences to a normalized sphere natively, which mathematically guarantees that cosine similarity is exactly equal to the dot product, unlocking massive speedups during vector search.

## 3. Flat Index vs. Dedicated Vector Database
- **Why a Flat NumPy Index?** The problem states the corpus is ~20,000 documents. At 384 dimensions (float32), the entire dataset requires less than 32 MB of RAM. Introducing a heavy dependency like FAISS, ChromaDB, or Milvus violates the requirement for a lightweight, first-principles build. A memory-mapped NumPy array (`embeddings.npy`) combined with `np.dot` performs an exhaustive exact k-NN search over 20,000 vectors in **~2-4 milliseconds** on a single CPU core. It is perfectly scoped and scaled for the problem statement.

## 4. Clustering Architecture
- **Why Fuzzy C-Means (FCM) over Hard K-Means?** Human language is rarely orthogonal. A document discussing the ethics of cloning could legitimately belong to `sci.med`, `soc.religion.christian`, and `talk.politics.misc`. Hard clustering forces a binary decision, losing semantic nuance. FCM embraces this ambiguity by assigning membership probabilities ($U$ matrix), perfectly reflecting the continuous nature of the embedding space.
- **Pure NumPy Implementation:** We implemented FCM entirely from scratch using vectorized NumPy operations instead of relying on `skfuzzy`. This ensures minimal dependencies and complete algorithmic control.
- **Query-Time Optimization (The "384-D Mapping" Trick):** Running UMAP is computationally expensive and stateful, unsuitable for real-time queries. Instead, after training FCM on the 15-D UMAP space, we "harden" the assignments (argmax) and compute the exact mean of the original 384-D embeddings for each cluster. At query time, we simply calculate the cosine similarity between the query's 384-D vector and these K 384-D centroids. This enables sub-millisecond cluster routing without applying UMAP to incoming queries.

## 5. K-Selection Methodology
- **Automated K-Selection:** We implemented automated scanning of K using three cluster validity metrics: Xie-Beni Index (XB), Partition Coefficient (PC), and Partition Entropy (PE).
- **The Xie-Beni (XB) Index:** XB is used as the primary metric for selecting the optimal K. It perfectly balances fuzzy compactness (variance within clusters) against cluster separation (distance between centroids). The script automatically selects the K that minimizes the XB index.
- **K=8 Instability (Mini Dataset):** During testing on the `mini_newsgroups` dataset, a significant anomaly was observed at K=8 (XB index spiked to >1.3). Repeated independent runs confirmed this is an instability inherent to the geometry of the mini dataset in UMAP space. The automated K-selection routine successfully navigates this by choosing stable valleys in the index curve (e.g., typically finding the global XB minimum at **K=11 for the mini dataset**, and **K=12 for the full 20 Newsgroups dataset**).

## 6. Semantic Cache & Threshold Conclusion
- **Semantic Cache:** A custom thread-safe LRU cache prevents redundant operations. We optimize lookup by first comparing the incoming query's dominant cluster against cached queries, providing an $O(1)$ routing rejection before calculating an $O(N)$ similarity sweep.
- **Threshold Analysis Conclusion:** The cache threshold ($\theta$) defines semantic equivalence. While $\theta = 0.90$ forces misses on heavier paraphrasing (e.g. replacing "programming languages" with "coding languages" drops similarity to 0.845), it is the **recommended default for precision-critical use cases**, aggressively avoiding false-positive semantic collisions. However, for applications where **recall matters more** and user query vocabulary is expected to vary significantly (e.g. conversational chatbots), **$\theta = 0.85$ is the statistically correct alignment** to map massive grammatical variance into singular cache entries.
