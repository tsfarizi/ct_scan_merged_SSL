"""One-shot data reorganisation script.

Moves every PNG from the legacy top-level folders into a single
``data/`` directory organised by anatomical view.  To prevent filename
collisions when multiple series share the same slice index, the
two-digit series index is prepended to each filename.

Legacy → new mapping
--------------------
01_CT_Aksial_Bawah_Kepala   → data/Axial/Aksial Bawah Kepala/01_*.png
02_CT_Aksial_Atas_Kepala    → data/Axial/Aksial Atas Kepala/02_*.png
03_CT_Sagital_Kepala_1      → data/Sagittal/Sagittal Kepala/03_*.png
04_CT_Koronal_Wajah         → data/Coronal/Coronal Wajah/04_*.png
05_CT_Aksial_Wajah          → data/Axial/Aksial Wajah/05_*.png
06_CT_Sagital_Kepala_2      → data/Sagittal/Sagittal Kepala/06_*.png
08_CT_Koronal_Wajah_2       → data/Coronal/Coronal Wajah/08_*.png
09_CT_Aksial_Tengah_Kepala  → data/Axial/Aksial Tengah Kepala/09_*.png
10_CT_Sagital_Kepala_3      → data/Sagittal/Sagittal Kepala/10_*.png
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MIGRATION = [
    # (legacy_folder, new_subpath, prefix_to_prepend)
    ("01_CT_Aksial_Bawah_Kepala",  "data/Axial/Aksial Bawah Kepala",  "01_"),
    ("02_CT_Aksial_Atas_Kepala",   "data/Axial/Aksial Atas Kepala",   "02_"),
    ("03_CT_Sagital_Kepala_1",     "data/Sagittal/Sagittal Kepala",   "03_"),
    ("04_CT_Koronal_Wajah",        "data/Coronal/Coronal Wajah",      "04_"),
    ("05_CT_Aksial_Wajah",         "data/Axial/Aksial Wajah",         "05_"),
    ("06_CT_Sagital_Kepala_2",     "data/Sagittal/Sagittal Kepala",   "06_"),
    ("08_CT_Koronal_Wajah_2",      "data/Coronal/Coronal Wajah",      "08_"),
    ("09_CT_Aksial_Tengah_Kepala", "data/Axial/Aksial Tengah Kepala", "09_"),
    ("10_CT_Sagital_Kepala_3",     "data/Sagittal/Sagittal Kepala",   "10_"),
]


def main() -> int:
    total = 0
    for legacy, new_subpath, prefix in MIGRATION:
        src_dir = REPO / legacy
        dst_dir = REPO / new_subpath
        if not src_dir.exists():
            print(f"  [skip] source missing: {legacy}")
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for src in sorted(src_dir.glob("*.png")):
            dst = dst_dir / f"{prefix}{src.name}"
            shutil.copy2(src, dst)
            n += 1
        print(f"  {legacy:32s}  →  {new_subpath}   ({n} files)")
        total += n
    print(f"\nTotal files copied: {total}")

    # Sanity: list the new tree.
    print("\nNew data/ structure:")
    for p in sorted((REPO / "data").rglob("*.png")):
        rel = p.relative_to(REPO / "data")
        print(f"  {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
