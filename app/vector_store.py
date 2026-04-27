import os
import json
import numpy as np
from typing import List, Dict, Any, Optional

# Try to import sentence-transformers; if unavailable, fall back to a
# lightweight deterministic placeholder so ingestion and basic flows work
# without heavy ML dependencies or incompatible huggingface_hub versions.
try:
    from sentence_transformers import SentenceTransformer
    MODEL = "all-MiniLM-L6-v2"
    _HAVE_ST = True
except Exception:
    SentenceTransformer = None  # type: ignore
    _HAVE_ST = False


class SimpleVectorStore:
    """A tiny vector store that persists summaries and embeddings to disk.

    If `sentence-transformers` is available, it will compute embeddings.
    Otherwise it stores placeholder zero embeddings and returns recent
    sessions for queries (non-semantic fallback).
    """

    def __init__(self, path: str = "vector_store.json"):
        self.path = path
        self.data: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.model = SentenceTransformer(MODEL) if _HAVE_ST else None
        if os.path.exists(self.path):
            self._load()

    def _load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.data = saved.get("data", [])
        if self.data and self.data[0].get("embedding") is not None:
            self.embeddings = np.vstack([np.array(d["embedding"]) for d in self.data])
        else:
            self.embeddings = None

    def _save(self):
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"data": self.data}, f, ensure_ascii=False, indent=2)

    def _make_placeholder_embedding(self, text: str, dim: int = 64):
        # Deterministic placeholder embedding: use byte values of text
        b = text.encode("utf-8")
        vec = np.zeros(dim, dtype=float)
        for i, val in enumerate(b):
            vec[i % dim] += val
        # normalize
        norm = np.linalg.norm(vec) + 1e-12
        return (vec / norm).tolist()

    def add(self, session_id: str, trader_id: str, summary: str, metadata: Dict[str, Any] = None):
        metadata = metadata or {}
        if self.model:
            emb = self.model.encode(summary).tolist()
        else:
            emb = self._make_placeholder_embedding(summary)
        rec = {"session_id": session_id, "trader_id": trader_id, "summary": summary, "metadata": metadata, "embedding": emb}
        self.data.append(rec)
        if self.data and self.data[0].get("embedding") is not None:
            self.embeddings = np.vstack([np.array(d["embedding"]) for d in self.data])
        else:
            self.embeddings = None
        self._save()

    def query(self, trader_id: str, top_k: int = 5, text: str = "") -> List[Dict[str, Any]]:
        # If text provided and we have a real model, perform semantic search;
        # otherwise just return the most recent sessions for the trader.
        candidates = [d for d in self.data if d["trader_id"] == trader_id]
        if not candidates:
            return []
        if text and self.model and self.embeddings is not None:
            q = self.model.encode(text)
            mats = np.vstack([np.array(d["embedding"]) for d in candidates])
            sims = (mats @ q) / (np.linalg.norm(mats, axis=1) * (np.linalg.norm(q) + 1e-12))
            idx = np.argsort(-sims)[:top_k]
            return [candidates[i] for i in idx]
        else:
            # sort by insertion order (recent last)
            return candidates[-top_k:][::-1]
