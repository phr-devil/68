# Active Perception Certification (`active_perception_cert`, `AP-v2.0`)

Engineering implementation, exact rational verification, and independent 2D continuum FEM benchmark suite for **Embodied Active Perception Certification Algorithms (AP-A)** (`v2.0-final`).

> **Scope Notice**: This project focuses strictly on theory-aligned certification algorithms, exact rational verification, and physical simulation benchmarks (`scikit-fem`). No physical hardware experiments are performed.

---

## Core Architecture & Governance

1. **Zero False Safety (Pure-Stdlib `Fraction` Isolation)**: Floating-point optimizers (`scipy.optimize.linprog` / `milp` with HiGHS) only *propose* candidate dual multipliers, intervals, or collision witnesses. Every final verdict (`SEPARATED` / `COLLISION` / `UNRESOLVED`) is independently adjudicated in `src/verify/` using pure Python standard-library `fractions.Fraction` Neumaier-Shcherbina dual certificates on the original nonlinear model.
2. **Run Integrity & Receipts**: Every benchmark writes `runs/<exp_id>/receipt.json` and updates `manifests/SHA256SUMS.json`.
3. **Staged Utility Gates & Honest Boundaries**: All negative results, `UNRESOLVED` boundaries, and OOD coverage limits are logged in [LESSONS.md](LESSONS.md) and [FREEZE_MANIFEST_v2.0.md](FREEZE_MANIFEST_v2.0.md).

---

## Directory Structure

```text
active_perception_cert/
├── FREEZE_MANIFEST_v2.0.md        # v2.0-final freeze manifest (exp01-exp13)
├── LESSONS.md                     # Lineage & boundary audit log
├── pyproject.toml
├── handoff/                       # Paper-writing handoff package
│   ├── 01_PAPER_WRITING_BRIEF.md
│   ├── 02_THEORY_COMPENDIUM.md
│   └── 03_EXPERIMENTS_EVIDENCE.md
├── manifests/
│   └── SHA256SUMS.json            # 43-file SHA-256 integrity manifest
├── runs/
│   ├── exp01_2taxel_analytic_bench.py
│   ├── exp02_tier0_exact_alignment.py
│   ├── exp03_stage2_drift_and_sat_break.py
│   ├── exp04_drift_ceg_explorer.py
│   ├── exp05_reparam_milp_bench.py
│   ├── exp06_fem_stress_test.py
│   ├── exp07_force_dependent_fem_envelope.py
│   ├── exp08_strong_baselines_comparison.py
│   ├── exp09_phase_map_and_ablation.py
│   ├── exp10_cert_completeness_and_fair_wcd.py
│   ├── exp11_independent_fem_holdout.py
│   ├── exp12_pmin_codesign_pareto.py
│   └── exp13_high_dim_and_soft_sat.py
└── src/
    ├── models/                    # Pure-stdlib forward models + independent scikit-fem oracle
    ├── solvers/                   # CEG-Explorer, outer-t, q=g/k MILP, soft_rational, Tier-0
    └── verify/                    # Pure-stdlib Fraction verifier & SHA-256 integrity
```

---

## Exact Environment & Reproduction

Tested on **Python `3.12.10`** (`Windows-11`):
- `scipy == 1.18.1`
- `numpy == 2.5.4`
- `scikit-fem == 12.0.2`

### Verify Frozen SHA-256 Manifest

```powershell
python -c "import sys; sys.path.insert(0, 'active_perception_cert'); from pathlib import Path; from src.verify.integrity import verify_sha256_manifest; print(verify_sha256_manifest(Path('active_perception_cert')))"
```

### Reproduce All 13 Benchmarks (`exp01`–`exp13`)

```powershell
Get-ChildItem active_perception_cert\runs\exp*.py | Sort-Object Name | ForEach-Object { python $_.FullName; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
```
