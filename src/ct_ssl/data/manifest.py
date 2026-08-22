from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
from PIL import Image

_SLICE_RE = re.compile(r"\.(\d+)\.png$", re.IGNORECASE)
_DIR_VIEW_RE = re.compile(r"(?i)(aksial|axial|sagital|sagittal|koronal|coronal)")
_LEADING_PREFIX_RE = re.compile(r"^(\d{2})_")


def _canonical_view(dir_name: str, aliases: Dict[str, str]) -> str:
    m = _DIR_VIEW_RE.search(dir_name)
    if not m:
        return "Unknown"
    raw = m.group(1).lower()
    if raw in ("aksial", "axial"):
        key = "axial"
    elif raw in ("sagital", "sagittal"):
        key = "sagittal"
    elif raw in ("koronal", "coronal"):
        key = "coronal"
    else:
        return "Unknown"
    return aliases[key]


@dataclass
class ManifestFrame:
    df: pd.DataFrame
    by_view: Dict[str, pd.DataFrame]

    @property
    def n_rows(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"ManifestFrame(n_rows={self.n_rows}, views={list(self.by_view.keys())})"


def _parse_filename(stem: str) -> tuple[str, int]:
    parts = stem.split(".")
    slice_idx = int(parts[-1]) if parts and parts[-1].isdigit() else -1
    uid = ".".join(parts[:-1]) if len(parts) >= 2 else stem
    if _LEADING_PREFIX_RE.match(uid):
        uid = _LEADING_PREFIX_RE.sub("", uid, count=1)
    return uid, slice_idx


def build_manifest(
    data_root: Path,
    view_aliases: Dict[str, str],
    excluded_dirs=(),
) -> ManifestFrame:
    data_dir = data_root / "data"
    if data_dir.is_dir():
        return _build_manifest_new(data_dir, view_aliases, excluded_dirs)
    return _build_manifest_legacy(data_root, view_aliases, excluded_dirs)


def _build_manifest_new(
    data_dir: Path, view_aliases: Dict[str, str], excluded_dirs: tuple
) -> ManifestFrame:
    records: List[dict] = []
    for view_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        if view_dir.name in excluded_dirs:
            continue
        view = _canonical_view(view_dir.name, view_aliases)
        if view == "Unknown":
            continue
        for sub in sorted(p for p in view_dir.iterdir() if p.is_dir()):
            for f in sorted(sub.glob("*.png")):
                _append_record(records, f, sub.name, view)
        for f in sorted(view_dir.glob("*.png")):
            _append_record(records, f, view_dir.name, view)
    return _finalise(records)


def _build_manifest_legacy(
    data_root: Path, view_aliases: Dict[str, str], excluded_dirs: tuple
) -> ManifestFrame:
    records: List[dict] = []
    for d in sorted(p for p in data_root.iterdir() if p.is_dir()):
        if d.name in excluded_dirs:
            continue
        view = _canonical_view(d.name, view_aliases)
        if view == "Unknown":
            continue
        for f in sorted(d.glob("*.png")):
            _append_record(records, f, d.name, view)
    return _finalise(records)


def _append_record(records: List[dict], f: Path, dir_name: str, view: str) -> None:
    stem = f.name[:-4]
    uid, slice_idx = _parse_filename(stem)
    try:
        with Image.open(f) as im:
            mode = im.mode
            size = im.size
    except Exception as e:
        print(f"[manifest] failed to open {f}: {e}")
        return
    records.append(
        {
            "path": str(f),
            "dir": dir_name,
            "view": view,
            "uid": uid,
            "slice": slice_idx,
            "mode": mode,
            "w": size[0],
            "h": size[1],
        }
    )


def _finalise(records: List[dict]) -> ManifestFrame:
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return ManifestFrame(df=df, by_view={})
    df = df.sort_values(["view", "uid", "slice"]).reset_index(drop=True)
    by_view = {v: g.reset_index(drop=True) for v, g in df.groupby("view", sort=False)}
    return ManifestFrame(df=df, by_view=by_view)
