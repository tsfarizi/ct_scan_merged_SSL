from __future__ import annotations

import hashlib
import json
import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_str(s: str) -> str:
    return _sha256_bytes(s.encode("utf-8"))


def compute_code_fingerprint(src_root: Path, notebook_py: Path) -> str:
    h = hashlib.sha256()
    py_files = sorted(src_root.rglob("*.py"))
    for fp in py_files:
        h.update(fp.name.encode())
        h.update(fp.read_bytes())
    if notebook_py.exists():
        h.update(b"__notebook__")
        h.update(notebook_py.read_bytes())
    return h.hexdigest()


def compute_config_fingerprint(params: Dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, default=str)
    return _sha256_str(canonical)


def compute_data_fingerprint(file_entries: Sequence[tuple]) -> str:
    h = hashlib.sha256()
    for path_str, size in sorted(file_entries, key=lambda t: t[0]):
        h.update(f"{path_str}:{size}".encode())
    return h.hexdigest()


def manifest_to_entries(manifest) -> list[tuple]:
    entries = []
    for _, row in manifest.df.iterrows():
        p = Path(row["path"])
        sz = p.stat().st_size if p.exists() else 0
        entries.append((str(p), sz))
    return entries


def compute_composite_fingerprint(
    code_hash: str,
    config_hash: str,
    data_hash: str,
) -> str:
    return _sha256_str(f"{code_hash}|{config_hash}|{data_hash}")


def _meta_path(artifact_path: Path) -> Path:
    return artifact_path.with_suffix(".meta.json")


def save_metadata(
    artifact_path: Path,
    code_hash: str,
    config_hash: str,
    data_hash: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    meta = {
        "artifact": artifact_path.name,
        "code_hash": code_hash,
        "config_hash": config_hash,
        "data_hash": data_hash,
        "composite_hash": compute_composite_fingerprint(code_hash, config_hash, data_hash),
        "extra": extra or {},
        "created_at": datetime.datetime.now().isoformat(),
    }
    mp = _meta_path(artifact_path)
    mp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return mp


def load_metadata(artifact_path: Path) -> Optional[Dict[str, Any]]:
    mp = _meta_path(artifact_path)
    if not mp.exists():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_stale(
    artifact_path: Path,
    current_code_hash: str,
    current_config_hash: str,
    current_data_hash: str,
) -> bool:
    if not artifact_path.exists() or artifact_path.stat().st_size == 0:
        return True
    meta = load_metadata(artifact_path)
    if meta is None:
        return True
    expected = compute_composite_fingerprint(
        current_code_hash, current_config_hash, current_data_hash
    )
    return meta.get("composite_hash") != expected


def describe_staleness(
    artifact_path: Path,
    current_code_hash: str,
    current_config_hash: str,
    current_data_hash: str,
) -> str:
    if not artifact_path.exists():
        return f"{artifact_path.name} does not exist"
    meta = load_metadata(artifact_path)
    if meta is None:
        return f"{artifact_path.name} has no metadata sidecar"
    reasons = []
    if meta.get("code_hash") != current_code_hash:
        reasons.append("code changed")
    if meta.get("config_hash") != current_config_hash:
        reasons.append("config changed")
    if meta.get("data_hash") != current_data_hash:
        reasons.append("data changed")
    if not reasons:
        return f"{artifact_path.name} is up-to-date"
    return f"{artifact_path.name} is STALE ({', '.join(reasons)})"
