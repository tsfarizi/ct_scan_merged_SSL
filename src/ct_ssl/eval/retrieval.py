"""FAISS-backed content-based medical image retrieval."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:  # pragma: no cover
    _HAS_FAISS = False


class Retriever:
    """Stores L2-normalised embeddings and returns top-K most similar items.

    Uses FAISS IndexFlatIP if available, else falls back to torch matmul.
    """

    def __init__(self, dim: int, use_faiss: Optional[bool] = None) -> None:
        self.dim = dim
        self.use_faiss = (use_faiss if use_faiss is not None else _HAS_FAISS)
        self.embs: Optional[torch.Tensor] = None  # (N, D) on CPU
        self.index = None
        if self.use_faiss:
            self.index = faiss.IndexFlatIP(dim)

    def fit(self, embs: torch.Tensor) -> None:
        embs = F.normalize(embs.float(), dim=-1).cpu()
        self.embs = embs
        if self.use_faiss:
            self.index.reset()
            self.index.add(embs.numpy().astype(np.float32))

    def top_k(self, query: torch.Tensor, k: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) of shape (B, k)."""
        q = F.normalize(query.float(), dim=-1).cpu()
        if self.use_faiss and self.index is not None:
            scores, idx = self.index.search(q.numpy().astype(np.float32), k)
            return scores, idx
        # Torch fallback
        sims = q @ self.embs.t()  # (B, N)
        scores, idx = torch.topk(sims, k, dim=-1)
        return scores.numpy(), idx.numpy()
