"""
scripts/generate_analysis.py

Generates a markdown report of Fuzzy C-Means clusters, 
highlighting dominant themes and boundary cases for semantic search evaluation.
"""

import json
import logging
from collections import defaultdict
import numpy as np
from pathlib import Path

def analyze_clusters():
    data_dir = Path("data/full")
    with open(data_dir / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    
    with open(data_dir / "clean_docs.json", encoding="utf-8") as f:
        docs = json.load(f)
        
    U = np.load(str(data_dir / "fcm_U.npy"))
    K = U.shape[1]
    
    # 1. Cluster Dominance (What lives in them)
    dominant_assignments = np.argmax(U, axis=1)
    
    cluster_docs = defaultdict(list)
    for i, cluster in enumerate(dominant_assignments):
        cluster_docs[cluster].append({
            "id": metadata[i]["id"],
            "category": metadata[i]["category"],
            "confidence": U[i, cluster],
            "text": docs[i]["text"][:200]
        })
        
    # Write analysis to markdown
    with open("notebooks/cluster_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Fuzzy Cluster Analysis\n\n")
        f.write("This document justifies the semantic meaning of the discovered clusters and demonstrates the value of fuzzy boundaries.\n\n")
        
        f.write("## 1. What Lives Inside the Clusters (High Confidence)\n\n")
        for k in range(K):
            f.write(f"### Cluster {k}\n")
            top_docs = sorted(cluster_docs[k], key=lambda x: x["confidence"], reverse=True)[:5]
            
            # Simple category count to show theme
            cats = [d["category"] for d in cluster_docs[k]]
            if len(cats) > 0:
                top_cat = max(set(cats), key=cats.count)
                f.write(f"**Primary Theme:** `{top_cat}` (Count: {len(cats)})\n\n")
                
            f.write("**Top Confident Documents:**\n")
            for doc in top_docs:
                f.write(f"- `{doc['id']}` ({doc['category']}) - Confidence: {doc['confidence']:.3f}\n")
                f.write(f"  > {doc['text']}...\n")
            f.write("\n")
            
        # 2. Boundary Cases (What sits between them)
        f.write("## 2. Boundary Cases (Fuzzy Membership)\n\n")
        f.write("Fuzzy C-Means excels when documents inherently span multiple topics. Here are examples of high-uncertainty documents where the model split membership heavily across two clusters:\n\n")
        
        # Find docs where the top 2 clusters are very close in probability
        sorted_U = np.sort(U, axis=1)
        # Margin between 1st place and 2nd place
        margins = sorted_U[:, -1] - sorted_U[:, -2]
        
        # Get the 10 docs with the smallest margins (most boundary-like)
        boundary_indices = np.argsort(margins)[:10]
        
        for idx in boundary_indices:
            top_2_clusters = np.argsort(U[idx])[-2:][::-1]
            c1, c2 = top_2_clusters
            p1, p2 = U[idx, c1], U[idx, c2]
            
            doc = docs[idx]
            meta = metadata[idx]
            f.write(f"### Document `{meta['id']}` (`{meta['category']}`)\n")
            f.write(f"- **Margin:** {margins[idx]:.4f}\n")
            f.write(f"- **Cluster {c1} Weight:** {p1:.3f}\n")
            f.write(f"- **Cluster {c2} Weight:** {p2:.3f}\n")
            f.write(f"> {doc['text'][:400]}...\n\n")

if __name__ == "__main__":
    analyze_clusters()
    print("cluster_analysis.md generated.")
