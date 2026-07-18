from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False


class Retriever:

    def __init__(self, dim: int, use_faiss: Optional[bool] = None) -> None:
        self.dim = dim
        self.use_faiss = (use_faiss if use_faiss is not None else _HAS_FAISS)
        self.embs: Optional[torch.Tensor] = None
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
        q = F.normalize(query.float(), dim=-1).cpu()
        if self.use_faiss and self.index is not None:
            scores, idx = self.index.search(q.numpy().astype(np.float32), k)
            return scores, idx
        sims = q @ self.embs.t()
        scores, idx = torch.topk(sims, k, dim=-1)
        return scores.numpy(), idx.numpy()
