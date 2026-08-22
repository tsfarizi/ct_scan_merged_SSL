from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from .manifest import ManifestFrame


@dataclass
class AlignmentMap:
    tuples: List[Dict[str, str]]
    views: List[str]

    def __len__(self) -> int:
        return len(self.tuples)

    def __repr__(self) -> str:
        return f"AlignmentMap(n_tuples={len(self)}, views={self.views})"

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.tuples)

    def to_json(self) -> dict:
        return {"views": self.views, "tuples": self.tuples}

    @classmethod
    def from_json(cls, blob: dict) -> "AlignmentMap":
        return cls(tuples=blob["tuples"], views=blob["views"])


def build_alignment(
    manifest: ManifestFrame,
    selected_views: Optional[List[str]] = None,
) -> AlignmentMap:
    by_view = manifest.by_view
    if selected_views is None:
        order_pref = ["Axial", "Sagital", "Koronal"]
        selected_views = [v for v in order_pref if v in by_view]
        if not selected_views:
            selected_views = list(by_view.keys())

    if not selected_views:
        raise ValueError("Manifest has no recognised views")

    slice_sets = [set(by_view[v]["slice"].astype(int).tolist()) for v in selected_views]
    common = sorted(set.intersection(*slice_sets)) if slice_sets else []
    if not common:
        raise RuntimeError("No shared slice indices across selected views")

    lookup: Dict[str, Dict[int, str]] = {}
    for v in selected_views:
        sub = by_view[v]
        lookup[v] = {int(r["slice"]): str(r["path"]) for _, r in sub.iterrows()}

    tuples: List[Dict[str, str]] = []
    for s in common:
        tup = {v: lookup[v][s] for v in selected_views}
        tup["_slice"] = int(s)
        tuples.append(tup)

    return AlignmentMap(tuples=tuples, views=selected_views)
