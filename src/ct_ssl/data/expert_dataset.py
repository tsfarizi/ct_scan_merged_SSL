from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from .augment import RadiologyAugConfig, radiology_augment
from .transforms import CTConfig, load_png_as_gray, to_tensor_with_window


def list_pngs_in_dirs(root: Path, subdirs: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for sub in subdirs:
        d = root / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            paths.append(p)
    return paths


class ExpertSimCLRDataset(Dataset):

    def __init__(
        self,
        png_paths: Sequence[Path],
        ct_config: CTConfig,
        aug_config: Optional[RadiologyAugConfig] = None,
        cache_size: int = 256,
        use_disk_cache: bool = True,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.paths: List[Path] = [Path(p) for p in png_paths]
        self.ct = ct_config
        self.aug = aug_config or RadiologyAugConfig()
        self.cache_size = cache_size
        self.use_disk_cache = use_disk_cache
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir else None
        if self.disk_cache_dir:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: "OrderedDict[int, torch.Tensor]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.paths)

    def views(self) -> List[str]:
        return [p.parent.name for p in self.paths]

    def paths_list(self) -> List[str]:
        return [str(p) for p in self.paths]

    def _key(self, path: Path) -> str:
        return hashlib.md5(str(path).encode("utf-8")).hexdigest()[:16]

    def _cache_path(self, path: Path) -> Optional[Path]:
        if not (self.use_disk_cache and self.disk_cache_dir):
            return None
        return self.disk_cache_dir / f"{self._key(path)}.pt"

    def _load_or_decode(self, idx: int) -> torch.Tensor:
        if idx in self._mem:
            self._mem.move_to_end(idx)
            return self._mem[idx]
        p = self.paths[idx]
        cp = self._cache_path(p)
        if cp and cp.exists():
            try:
                t = torch.load(cp, map_location="cpu")
            except Exception:
                cp.unlink(missing_ok=True)
                t = self._decode(p)
        else:
            t = self._decode(p)
        self._mem[idx] = t
        if len(self._mem) > self.cache_size:
            self._mem.popitem(last=False)
        return t

    def _decode(self, p: Path) -> torch.Tensor:
        arr = load_png_as_gray(str(p))
        t = to_tensor_with_window(arr, self.ct)
        cp = self._cache_path(p)
        if cp:
            try:
                torch.save(t, cp)
            except Exception:
                pass
        return t

    def __getitem__(self, idx: int) -> torch.Tensor:
        base = self._load_or_decode(idx).clone()
        v1 = radiology_augment(base, self.aug)
        v2 = radiology_augment(base, self.aug)
        return torch.stack([v1, v2], dim=0)


def expert_collate(batch: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(batch, dim=0)
