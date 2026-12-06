# Reproduction & Verification Guide (`REPRODUCE.md`)

> **Note**: In `GITHUB_HANDOFF` read-only mode, do **not** execute scripts unless explicitly authorized by the user. All frozen results are already recorded in [`active_perception_cert/runs/*/receipt.json`](active_perception_cert/runs/) and indexed in [`active_perception_cert/FREEZE_MANIFEST_v2.0.md`](active_perception_cert/FREEZE_MANIFEST_v2.0.md).

## 1. Exact Environment

- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python**: `3.12.10` (invoke via `python`, not `python3`)
- **Dependencies** ([`active_perception_cert/pyproject.toml`](active_perception_cert/pyproject.toml)):
  - `scipy == 1.18.1`
  - `numpy == 2.5.4`
  - `scikit-fem == 12.0.2` (required for `exp06`–`exp11` independent 2D continuum FEM benchmarks)

## 2. Read-Only SHA-256 Integrity Verification

Verify all 43 frozen core artifacts against [`active_perception_cert/manifests/SHA256SUMS.json`](active_perception_cert/manifests/SHA256SUMS.json):

```powershell
python -c "import sys; sys.path.insert(0, 'active_perception_cert'); from pathlib import Path; from src.verify.integrity import verify_sha256_manifest; print(verify_sha256_manifest(Path('active_perception_cert')))"
```

Expected output: `(True, [])`.

## 3. Full Benchmark Suite (`exp01`–`exp13`)

When authorized to run verification, execute from the repository root:

```powershell
Get-ChildItem active_perception_cert\runs\exp*.py | Sort-Object Name | ForEach-Object { python $_.FullName; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
```

Each script writes/verifies `active_perception_cert/runs/<exp_id>/receipt.json` and exits `0` iff all `gate_checks` report `PASS`.
