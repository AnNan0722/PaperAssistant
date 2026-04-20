import faiss
from core.chunker import Chunk
import numpy as np

class VectorStore:
    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP | None = None
        self.chunks = list[Chunk] = []

    def build_index(self, chunks: list[Chunk], embeddings: np.ndarray) -> list[tuple[Chunk,float]]:
        self.chunks = chunks
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self,query_embedding: np.ndarray,top_k: int = 5):
        if self.index is None or len(self.chunks) == 0:
            return []
        k = min(top_k,len(self.chunks))
        scores, indices = self.index.search(query_embedding.reshape(1,-1),k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results