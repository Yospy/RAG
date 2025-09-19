import faiss
import numpy as np

# Example dataset: 1000 vectors, each 128-dim
d = 128
nb = 1000
np.random.seed(42)
embeddings = np.random.random((nb, d)).astype('float32')

# 1. Build an HNSW index inside FAISS
M = 32  # number of neighbors in HNSW graph
index = faiss.IndexHNSWFlat(d, M)
index.hnsw.efSearch = 64   # recall vs speed trade-off
index.hnsw.efConstruction = 200

# 2. Add vectors
index.add(embeddings)

# 3. Query
query = np.random.random((1, d)).astype('float32')
k = 5
distances, indices = index.search(query, k)

print("Nearest neighbors:", indices)
print("Distances:", distances)
