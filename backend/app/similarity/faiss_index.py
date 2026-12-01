from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.core.logging import logger


class FaissSimilarityIndex:
    """FAISS IndexFlatIP (cosine similarity on L2-normalized embeddings) with metadata filtering."""

    def __init__(self, dim: int = 512, index_path: Optional[str] = None, meta_path: Optional[str] = None):
        self.dim = dim
        self.index_path = Path(index_path) if index_path else None
        self.meta_path = Path(meta_path) if meta_path else None
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        self.metadata: List[Dict[str, Any]] = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def rebuild(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> int:
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings count must match metadata count.")
        if len(embeddings) == 0:
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []
            return 0

        normed = self._normalize(embeddings)
        self.dim = normed.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(normed)
        self.metadata = list(metadata)
        self.save()
        return self.index.ntotal

    def add_items(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> List[int]:
        if len(embeddings) == 0:
            return []
        normed = self._normalize(embeddings)
        start_id = self.index.ntotal
        self.index.add(normed)
        self.metadata.extend(metadata)
        self.save()
        return list(range(start_id, self.index.ntotal))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        country_code: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if self.index.ntotal == 0:
            return []

        q = self._normalize(query_embedding)
        # Over-fetch when filtering by metadata so we still return up to top_k matches
        fetch_k = min(self.index.ntotal, top_k * 5 if (country_code or category) else top_k)
        scores, indices = self.index.search(q, fetch_k)

        results: List[Tuple[Dict[str, Any], float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if country_code and meta.get("country_code", "").upper() != country_code.upper():
                continue
            if category and meta.get("category", "").lower() != category.lower():
                continue
            # Clamp cosine similarity to [-1, 1] and convert to [0, 1] displayable range or keep cosine
            results.append((meta, float(max(0.0, min(1.0, score)))))
            if len(results) >= top_k:
                break
        return results

    def save(self) -> None:
        if self.index_path:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self.index_path))
        if self.meta_path:
            self.meta_path.parent.mkdir(parents=True, exist_ok=True)
            self.meta_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.index_path or not self.meta_path:
            return False
        if not self.index_path.exists() or not self.meta_path.exists():
            return False
        try:
            self.index = faiss.read_index(str(self.index_path))
            self.dim = self.index.d
            self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
            logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors (dim={self.dim}).")
            return True
        except Exception as exc:
            logger.warning(f"Failed to load FAISS index: {exc}")
            return False
