"""FAISS-based vector store for document chunk retrieval."""

import torch  # Import torch before faiss to avoid macOS OpenMP (libomp) collision
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple

# Load the embedding model once (lightweight model, ~80MB)
_model = None


def get_embedding_model() -> SentenceTransformer:
    """Lazily load and cache the embedding model on GPU when available."""
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    return _model


class VectorStore:
    """
    Simple FAISS vector store that holds document chunks and supports
    similarity search via cosine similarity.
    """

    def __init__(self):
        self.index = None          # FAISS index
        self.chunks: List[Dict] = []  # Stored chunk metadata + text
        self.dimension = 384       # Embedding dimension for all-MiniLM-L6-v2

    def add_chunks(self, chunks: List[Dict]) -> int:
        """
        Embed and add document chunks to the vector store.

        Returns the total number of chunks in the store.
        """
        model = get_embedding_model()

        texts = [chunk["text"] for chunk in chunks]
        embeddings = model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for the most relevant chunks given a natural language query.

        Returns a list of (chunk, similarity_score) tuples.
        """
        if self.index is None or len(self.chunks) == 0:
            return []

        model = get_embedding_model()

        query_embedding = model.encode([query], show_progress_bar=False)
        query_embedding = np.array(query_embedding, dtype="float32")
        faiss.normalize_L2(query_embedding)

        # Search; limit top_k to available chunks
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def clear(self):
        """Remove all chunks and reset the index."""
        self.index = None
        self.chunks = []

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
