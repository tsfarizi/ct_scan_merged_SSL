from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .alignment import AlignmentMap
from .transforms import CTConfig, ct_preprocess, val_augment


@dataclass
class TupleBatch:
    views: torch.Tensor
    paths: List[str]
    slice_idx: int


class MultiViewTupleDataset(Dataset):

    def __init__(
        self,
        alignment: AlignmentMap,
        cfg: CTConfig,
        augment=None,
        cache_size: int = 256,
        use_disk_cache: bool = True,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.alignment = alignment
        self.cfg = cfg
        self.augment = augment if augment is not None else val_augment
        self.cache_size = cache_size
        self.use_disk_cache = use_disk_cache
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir else None
        if self.disk_cache_dir:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: "OrderedDict[int, TupleBatch]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.alignment)

    def views(self) -> List[str]:
        return list(self.alignment.views)

    def __getitem__(self, idx: int) -> TupleBatch:
        if idx in self._mem_cache:
            self._mem_cache.move_to_end(idx)
            cached = self._mem_cache[idx]
            return cached

        tup = self.alignment.tuples[idx]
        views = []
        paths: List[str] = []
        for v in self.alignment.views:
            p = tup[v]
            t = self._load_or_decode(p)
            t = self.augment(t)
            views.append(t)
            paths.append(p)
        batch = TupleBatch(
            views=torch.stack(views, dim=0),
            paths=paths,
            slice_idx=tup.get("_slice", idx),
        )

        self._mem_cache[idx] = batch
        if len(self._mem_cache) > self.cache_size:
            self._mem_cache.popitem(last=False)
        return batch

    def _cache_key(self, path: str) -> str:
        return hashlib.md5(path.encode("utf-8")).hexdigest()[:16]

    def _cache_path(self, path: str) -> Optional[Path]:
        if not (self.use_disk_cache and self.disk_cache_dir):
            return None
        return self.disk_cache_dir / f"{self._cache_key(path)}.pt"

    def _load_or_decode(self, path: str) -> torch.Tensor:
        cp = self._cache_path(path)
        if cp and cp.exists():
            try:
                return torch.load(cp, map_location="cpu")
            except Exception:
                cp.unlink(missing_ok=True)
        t = ct_preprocess(path, self.cfg, augment=val_augment)
        if cp:
            try:
                torch.save(t, cp)
            except Exception:
                pass
        return t


def tuple_collate(samples: List[TupleBatch]):
    views = torch.stack([s.views for s in samples], dim=0)
    return views
