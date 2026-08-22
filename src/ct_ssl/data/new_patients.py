from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import CTConfig, to_tensor_with_window


class NewPatientsDataset(Dataset):

    _PATTERN = re.compile(r'^(AX_\w+?)_slice_(\d+)\.png$')

    def __init__(
        self,
        validation_dir: str | Path,
        ct_config: CTConfig | None = None,
    ) -> None:
        self.validation_dir = Path(validation_dir)
        self.ct_config = ct_config or CTConfig()

        self.patients: Dict[str, List[Path]] = {}
        self.samples: List[Tuple[str, int, Path]] = []

        self._discover_patients()

    def _discover_patients(self) -> None:
        for png_path in sorted(self.validation_dir.glob('*.png')):
            m = self._PATTERN.match(png_path.name)
            if m:
                pid = m.group(1)
                sidx = int(m.group(2))
                self.patients.setdefault(pid, []).append(png_path)
                self.samples.append((pid, sidx, png_path))

        self.samples.sort(key=lambda x: (x[0], x[1]))
        for pid in self.patients:
            self.patients[pid].sort()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        patient_id, slice_idx, img_path = self.samples[idx]
        arr = np.array(Image.open(img_path).convert("L"), dtype=np.uint8)
        tensor = to_tensor_with_window(arr, self.ct_config)
        return {
            'image': tensor,
            'patient_id': patient_id,
            'slice_idx': slice_idx,
            'path': str(img_path),
        }

    def get_patient_ids(self) -> List[str]:
        return sorted(self.patients.keys())

    def get_patient_slices(self, patient_id: str) -> List[int]:
        return [s[1] for s in self.samples if s[0] == patient_id]
