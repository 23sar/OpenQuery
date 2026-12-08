"""Persistent FAISS-based vector store for document chunk retrieval."""

import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import torch  # Import torch before faiss to avoid macOS OpenMP (libomp) collision
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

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
    FAISS vector store that holds document chunks, supports cosine similarity
    search, and optionally persists the index and metadata to disk.
    """

    def __init__(self, storage_dir: Optional[Union[str, Path]] = None):
        self.index = None
        self.chunks: List[Dict] = []
        self.dimension = 384  # Embedding dimension for all-MiniLM-L6-v2
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        if self.storage_dir is not None:
            self.load()

    @property
    def _index_path(self) -> Optional[Path]:
        return (self.storage_dir / "index.faiss") if self.storage_dir else None

    @property
    def _meta_path(self) -> Optional[Path]:
        return (self.storage_dir / "chunks.json") if self.storage_dir else None

    def load(self) -> bool:
        """Load persisted FAISS index and chunk metadata from disk if present."""
        if self.storage_dir is None:
            return False
        if not self._index_path.exists() or not self._meta_path.exists():
            return False

        try:
            loaded_index = faiss.read_index(str(self._index_path))
            loaded_chunks = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_chunks, list) or loaded_index.ntotal != len(loaded_chunks):
                raise ValueError("Index count does not match metadata count")
            self.index = loaded_index if loaded_index.ntotal > 0 else None
            self.chunks = loaded_chunks
            return True
        except Exception as exc:
            print(f"Warning: could not load persisted vector store ({exc}), starting fresh.")
            self.index = None
            self.chunks = []
            return False

    def save(self):
        """Persist FAISS index and chunk metadata atomically to disk."""
        if self.storage_dir is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        if self.index is None or len(self.chunks) == 0:
            for p in (self._index_path, self._meta_path):
                if p and p.exists():
                    p.unlink()
            return

        tmp_index = self.storage_dir / "index.faiss.tmp"
        tmp_meta = self.storage_dir / "chunks.json.tmp"
        faiss.write_index(self.index, str(tmp_index))
        tmp_meta.write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_index), str(self._index_path))
        os.replace(str(tmp_meta), str(self._meta_path))

    def get_uploaded_files(self) -> List[str]:
        """Return unique indexed filenames in insertion order."""
        return list(dict.fromkeys(c["filename"] for c in self.chunks if c.get("filename")))

    def add_chunks(self, chunks: List[Dict]) -> int:
        """
        Embed and add document chunks to the vector store.
        If a filename already exists in the store, replaces its old chunks first.

        Returns the total number of chunks in the store.
        """
        if not chunks:
            return len(self.chunks)

        incoming_names = {c.get("filename") for c in chunks if c.get("filename")}
        for fname in incoming_names:
            if any(c.get("filename") == fname for c in self.chunks):
                self.remove_file(fname, persist=False)

        model = get_embedding_model()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)

        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.save()
        return len(self.chunks)

    def remove_file(self, filename: str, persist: bool = True) -> bool:
        """Remove all chunks belonging to a filename and rebuild the FAISS index."""
        kept_indices = [i for i, c in enumerate(self.chunks) if c.get("filename") != filename]
        if len(kept_indices) == len(self.chunks):
            return False

        if not kept_indices:
            self.index = None
            self.chunks = []
        else:
            vectors = np.vstack([self.index.reconstruct(i) for i in kept_indices]).astype("float32")
            new_index = faiss.IndexFlatIP(self.dimension)
            new_index.add(vectors)
            self.index = new_index
            self.chunks = [self.chunks[i] for i in kept_indices]

        if persist:
            self.save()
        return True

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

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def clear(self):
        """Remove all chunks and delete persisted index files."""
        self.index = None
        self.chunks = []
        self.save()

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
