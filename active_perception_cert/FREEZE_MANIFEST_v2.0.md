# `AP-v2.0` Release Freeze Manifest (`active_perception_cert`)

- **Release Tag**: `v2.0-final` (`AP-v2.0`)
- **Freeze Date (Local)**: `2026-12-06`
- **Status**: **FROZEN / ALL 13 BENCHMARKS PASS (`exp01`–`exp13`)**

---

## 1. Runtime & Solver Environment

| Component | Exact Version |
| :--- | :--- |
| Python | `3.12.10` |
| Platform | `Windows-11-10.0.26300-SP0` |
| `scipy` (HiGHS LP / MILP) | `1.18.1` |
| `numpy` | `2.5.4` |
| `scikit-fem` (`skfem`) | `12.0.2` |
| Exact Verifier | Pure Python stdlib `fractions.Fraction` (zero tolerance, zero float/solver imports) |

---

## 2. Zero-False-Safety & Pure-Stdlib Isolation Audit

- **Verifier Isolation (`src/verify/*.py`)**: AST static audit in every benchmark (`exp01`–`exp13`) confirms `src/verify/` imports **only** Python standard library modules and pure-stdlib `src.models` modules (`numpy`, `scipy`, `skfem`, `cvxpy`, `pulp`, `ortools`, `gurobipy`, `src.solvers` are strictly absent).
- **Tier-0 Analytic Baseline (`src/solvers/tier0_interface.py`)**: AST static audit in `exp02` and `exp03` confirms 100% pure `fractions.Fraction` arithmetic with zero `float` literals, `float()` calls, `numpy`, `scipy`, or `math`.
- **MILP Certification Completeness (`exp10`)**: Full-branch mode coverage, Dinkelbach termination strictness (over-tight proposals rejected as `UNRESOLVED`), and `AP-T-10-rev` heterogeneous-gain threshold (`2*delta + (g + g')*rho_c`) all verified `PASS`.

---

## 3. Full Benchmark Suite Summary (`exp01`–`exp13`)

| Exp ID | Stage | Gate | Passed/Total | Calls (`LP`/`MILP`) | Elapsed (s) | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01_2taxel_analytic_bench` | Stage 1 | `PASS` | 8/8 | 42 | 0.0714 | [receipt.json](runs/exp01_2taxel_analytic_bench/receipt.json) |
| `exp02_tier0_exact_alignment` | Stage 1 | `PASS` | 9/9 | 475 | 0.4897 | [receipt.json](runs/exp02_tier0_exact_alignment/receipt.json) |
| `exp03_stage2_drift_and_sat_break` | Stage 2 | `PASS` | 8/8 | 78 | 0.1102 | [receipt.json](runs/exp03_stage2_drift_and_sat_break/receipt.json) |
| `exp04_drift_ceg_explorer` | Stage 2.5 | `PASS` | 4/4 | 150 | 0.1834 | [receipt.json](runs/exp04_drift_ceg_explorer/receipt.json) |
| `exp05_reparam_milp_bench` | Stage 2.6 | `PASS` | 7/7 | 121 | 0.2233 | [receipt.json](runs/exp05_reparam_milp_bench/receipt.json) |
| `exp06_fem_stress_test` | Stage 3 | `PASS` | 5/5 | 264 | 1.6187 | [receipt.json](runs/exp06_fem_stress_test/receipt.json) |
| `exp07_force_dependent_fem_envelope` | Stage 4 | `PASS` | 3/3 | 455 | 2.1187 | [receipt.json](runs/exp07_force_dependent_fem_envelope/receipt.json) |
| `exp08_strong_baselines_comparison` | Stage 4 | `PASS` | 4/4 | 6524 | 15.4308 | [receipt.json](runs/exp08_strong_baselines_comparison/receipt.json) |
| `exp09_phase_map_and_ablation` | Stage 5 | `PASS` | 4/4 | 3935 | 8.8287 | [receipt.json](runs/exp09_phase_map_and_ablation/receipt.json) |
| `exp10_cert_completeness_and_fair_wcd` | Stage 6 | `PASS` | 6/6 | 13952 | 22.5364 | [receipt.json](runs/exp10_cert_completeness_and_fair_wcd/receipt.json) |
| `exp11_independent_fem_holdout` | Stage 6 | `PASS` | 3/3 | 1015 | 3.1619 | [receipt.json](runs/exp11_independent_fem_holdout/receipt.json) |
| `exp12_pmin_codesign_pareto` | Stage 7 | `PASS` | 4/4 | 3945 | 9.3526 | [receipt.json](runs/exp12_pmin_codesign_pareto/receipt.json) |
| `exp13_high_dim_and_soft_sat` | Stage 7 | `PASS` | 3/3 | 2095 | 2.9439 | [receipt.json](runs/exp13_high_dim_and_soft_sat/receipt.json) |

---

## 4. Aggregate SHA-256 Integrity Verification

- **Manifest Path**: `manifests/SHA256SUMS.json`
- **Tracked Files**: `43` files
- **Manifest Verification (`verify_sha256_manifest`)**: `PASS` (`0` errors)
- **Manifest File SHA-256**: `21b489e18f1170e6dbe7d862a621035a2891d112756f0c34ce7db3cf51e8f82e`
