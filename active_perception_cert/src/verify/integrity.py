"""Pure-stdlib run integrity receipts (receipt.json) and SHA-256 manifest management."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunReceipt:
    """Structured audit receipt written to ``runs/<exp_id>/receipt.json``."""

    exp_id: str
    gate_status: str  # "PASS" | "FAIL"
    seed: int
    solver_versions: dict[str, str]
    lp_calls: int
    elapsed_seconds: float
    inputs: dict[str, Any]
    results: dict[str, Any]
    gate_checks: list[dict[str, Any]] = field(default_factory=list)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    platform_info: str = field(default_factory=platform.platform)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "exp_id": self.exp_id,
            "timestamp_utc": self.timestamp_utc,
            "gate_status": self.gate_status,
            "seed": self.seed,
            "python_version": self.python_version,
            "platform": self.platform_info,
            "solver_versions": self.solver_versions,
            "lp_calls": self.lp_calls,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "gate_checks": self.gate_checks,
            "inputs": self.inputs,
            "results": self.results,
        }


def write_receipt(receipt: RunReceipt, output_dir: Path) -> Path:
    """Write ``receipt.json`` deterministically into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / "receipt.json"
    payload = json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
    receipt_path.write_text(payload + "\n", encoding="utf-8")
    return receipt_path


def update_sha256_manifest(
    project_root: Path,
    tracked_files: list[Path],
    manifest_path: Path | None = None,
) -> Path:
    """Record SHA-256 digests for tracked files into ``manifests/SHA256SUMS.json``."""
    if manifest_path is None:
        manifest_path = project_root / "manifests" / "SHA256SUMS.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    files_map: dict[str, dict[str, Any]] = dict(existing.get("files", {}))
    now_utc = datetime.now(timezone.utc).isoformat()

    for file_path in tracked_files:
        resolved = file_path.resolve()
        rel = resolved.relative_to(project_root.resolve()).as_posix()
        files_map[rel] = {
            "sha256": sha256_file(resolved),
            "bytes": resolved.stat().st_size,
            "updated_utc": now_utc,
        }

    manifest_doc = {
        "schema_version": "1.0.0",
        "updated_utc": now_utc,
        "files": dict(sorted(files_map.items())),
    }
    manifest_path.write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def verify_sha256_manifest(project_root: Path, manifest_path: Path | None = None) -> tuple[bool, list[str]]:
    """Verify all entries in ``manifests/SHA256SUMS.json`` against disk."""
    if manifest_path is None:
        manifest_path = project_root / "manifests" / "SHA256SUMS.json"
    if not manifest_path.exists():
        return (False, [f"Manifest not found: {manifest_path}"])
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, meta in doc.get("files", {}).items():
        fpath = project_root / rel
        if not fpath.exists():
            errors.append(f"Missing file: {rel}")
            continue
        actual = sha256_file(fpath)
        if actual != meta.get("sha256"):
            errors.append(f"SHA256 mismatch for {rel}: expected {meta.get('sha256')}, got {actual}")
    return (len(errors) == 0, errors)
