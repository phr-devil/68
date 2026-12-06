# `AP-v1.0-rc` Release Freeze Manifest (`active_perception_cert`)

- **Release Tag**: `AP-v1.0-rc`
- **Freeze Date (Local)**: `2026-12-06`
- **Status**: **FROZEN / ALL 9 BENCHMARKS PASS (`exp01`–`exp09`)**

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

- **Verifier Isolation (`src/verify/*.py`)**: AST static audit executed in every benchmark (`exp01`–`exp09`) confirms `src/verify/` imports **only** Python standard library modules and `src.models` pure-stdlib modules (`numpy`, `scipy`, `skfem`, `cvxpy`, `pulp`, `ortools`, `gurobipy`, `src.solvers` are strictly absent).
- **Tier-0 Analytic Baseline (`src/solvers/tier0_interface.py`)**: AST static audit in `exp02` and `exp03` confirms 100% pure `fractions.Fraction` arithmetic with zero `float` literals, `float()` calls, `numpy`, `scipy`, or `math`.
- **Tamper Resistance (`exp01` Case 2a/2b)**: Forged collision witnesses (`gap <= 2*tau`) and forged zero-dual separation certificates are strictly rejected as `UNRESOLVED`.

---

## 3. Full Benchmark Regression Summary (`exp01`–`exp09`)

All 9 benchmarks were executed sequentially in full regression on `2026-12-06` with `0` failures:

| Exp ID | Stage | Gate Status | Calls (`LP`/`MILP`) | Elapsed | Core Verified Metrics | Receipt Path |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `exp01_2taxel_analytic_bench` | Stage 1 | `PASS` (8/8) | 42 | 0.1714s | Static `COLLISION` (`gap≈2.8943`), Step-2 `SEPARATED` (`u=(13/4, 1/8)`, `dual_bound=1211/4420`), tamper tests `UNRESOLVED` | [receipt.json](runs/exp01_2taxel_analytic_bench/receipt.json) |
| `exp02_tier0_exact_alignment` | Stage 1 | `PASS` (9/9) | 475 | 0.5052s | Case A: `k_sat=4`, `u1*=(3/2, 1)`, `exact_max_dual_bound=1` (0 dev), CEG min force `3/2`; Case B: `ACTIVE_NO_GO` unbreakable across `[10,12]x[0,1]` | [receipt.json](runs/exp02_tier0_exact_alignment/receipt.json) |
| `exp03_stage2_drift_and_sat_break` | Stage 2 | `PASS` (8/8) | 78 | 0.1117s | D1: `P_sat_min=1`, scale-invariant No-Go verified across `[0, 9/10]^2`; D2: `g in [27/10, 31/10]` (`NOT_APPLICABLE`), post-press `k1 in [1.7576, 2.3200]` (`w=0.5624 <= 1.0`, `SEPARATED`) | [receipt.json](runs/exp03_stage2_drift_and_sat_break/receipt.json) |
| `exp04_drift_ceg_explorer` | Stage 2.5 | `PASS` (4/4) | 150 | 0.1912s | Probe 1 (`delta=0`, `B=2`): Step-0 `k1 in [9/5, 9/4]`, Step-1 `[2, 2]` (`w=0`); Probe 2 (`delta=1/50`): CEG `T=2`, `k1 in [1.9065, 2.1111]` (`w=0.2046`, 96 calls) | [receipt.json](runs/exp04_drift_ceg_explorer/receipt.json) |
| `exp05_reparam_milp_bench` | Stage 2.6 | `PASS` (7/7) | 121 | 0.2256s | 5-case A/B (`N=2` & `N=4`): `reparam` 47 calls / 98.96ms vs `outer-t` 74 calls / 111.61ms (`1.57x` fewer calls, up to `2.56x` speedup, `0/5` `UNRESOLVED`) | [receipt.json](runs/exp05_reparam_milp_bench/receipt.json) |
| `exp06_fem_stress_test` | Stage 3 | `PASS` (5/5) | 264 | 1.7545s | Independent 2D `scikit-fem` (12 specimens): Mech 1 `2.93x` tighter (`1.3871` vs `4.0656`); Uninflated cov `4/12` (`33.3%`, 7 empty) vs Robust cov `12/12` (`100%`, 0 empty) | [receipt.json](runs/exp06_fem_stress_test/receipt.json) |
| `exp07_force_dependent_fem_envelope` | Stage 4 | `PASS` (3/3) | 455 | 2.1510s | Per-channel linear `rho_i(p_t)`: Mech 2 `4.8645 -> 0.3713` (`13.10x` tighter, `SEPARATED`); 12-specimen cov `12/12` (`100%`), mean width `1.6946 -> 1.1243` (`1.51x` tighter), `SEP=4/12` | [receipt.json](runs/exp07_force_dependent_fem_envelope/receipt.json) |
| `exp08_strong_baselines_comparison` | Stage 4 | `PASS` (4/4) | 6524 | 15.7140s | `N=4`: CEG `100%` SEP, `w=0.1741`, `1.00` steps, `108` calls (`13.6x` fewer than WCD); 2D FEM: CEG `100%` SEP (`0%` UNRES), `w=0.6900`, `2.67` steps, `187` calls (`19.4x` fewer than WCD) | [receipt.json](runs/exp08_strong_baselines_comparison/receipt.json) |
| `exp09_phase_map_and_ablation` | Stage 5 | `PASS` (4/4) | 3935 | 8.9403s | 90-pt `(c, F_max)` phase map (`ACTIVE_NO_GO=10`, `SEPARATED_T2=38`, `SEPARATED_T3+=15`, `COLLISION=20`, `UNRESOLVED=7`, `all_sound=True`); Tier-0 pruned `10/10` No-Go in 0 calls (saved 355 calls) | [receipt.json](runs/exp09_phase_map_and_ablation/receipt.json) |

---

## 4. Paper-Ready Artifacts (`exp09`)

- **2D Phase Map CSV**: `runs/exp09_phase_map_and_ablation/phase_map_c_vs_Fmax.csv` (90 grid points: `c in [0, 0.45]` x `F_max in [0.8, 6.0]`)
- **Unified Component Ablation CSV**: `runs/exp09_phase_map_and_ablation/ablation_summary.csv` (7 rows covering Tier-0 pruning, `q=g/k` Reparam MILP, and force-dependent continuum envelope)

---

## 5. Aggregate SHA-256 Integrity Verification

- **Manifest Path**: `manifests/SHA256SUMS.json`
- **Tracked Files**: `33` files (all core `src/models/`, `src/verify/`, `src/solvers/`, `runs/exp01..exp09` scripts, receipts, and `exp09` CSV artifacts)
- **Manifest Verification (`verify_sha256_manifest`)**: `PASS` (`0` mismatches, `0` missing files)
- **Manifest File SHA-256**: `bd7464641c581c7f542b92850165d8a4d539ddc07ceb761e2a6283524f26b549`
