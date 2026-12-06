# AP-v2.0 Experiments & Verified Evidence Index (`exp01`–`exp13`)

> Auto-generated directly from frozen `runs/*/receipt.json` and `runs/*/*.csv` artifacts. Zero manual transcription.

---

## 1. Master Benchmark Index (`exp01`–`exp13`)

| Exp ID | Stage | Gate | Checks | Calls | Elapsed (s) | Seed | Receipt Path |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp01_2taxel_analytic_bench` | Stage 1 | `PASS` | 8/8 | 42 | 0.0714 | `20260401` | `runs/exp01_2taxel_analytic_bench/receipt.json` |
| `exp02_tier0_exact_alignment` | Stage 1 | `PASS` | 9/9 | 475 | 0.4897 | `20260402` | `runs/exp02_tier0_exact_alignment/receipt.json` |
| `exp03_stage2_drift_and_sat_break` | Stage 2 | `PASS` | 8/8 | 78 | 0.1102 | `20260403` | `runs/exp03_stage2_drift_and_sat_break/receipt.json` |
| `exp04_drift_ceg_explorer` | Stage 2.5 | `PASS` | 4/4 | 150 | 0.1834 | `20260404` | `runs/exp04_drift_ceg_explorer/receipt.json` |
| `exp05_reparam_milp_bench` | Stage 2.6 | `PASS` | 7/7 | 121 | 0.2233 | `20260405` | `runs/exp05_reparam_milp_bench/receipt.json` |
| `exp06_fem_stress_test` | Stage 3 | `PASS` | 5/5 | 264 | 1.6187 | `20260406` | `runs/exp06_fem_stress_test/receipt.json` |
| `exp07_force_dependent_fem_envelope` | Stage 4 | `PASS` | 3/3 | 455 | 2.1187 | `20260407` | `runs/exp07_force_dependent_fem_envelope/receipt.json` |
| `exp08_strong_baselines_comparison` | Stage 4 | `PASS` | 4/4 | 6524 | 15.4308 | `20260408` | `runs/exp08_strong_baselines_comparison/receipt.json` |
| `exp09_phase_map_and_ablation` | Stage 5 | `PASS` | 4/4 | 3935 | 8.8287 | `20260409` | `runs/exp09_phase_map_and_ablation/receipt.json` |
| `exp10_cert_completeness_and_fair_wcd` | Stage 6 | `PASS` | 6/6 | 13952 | 22.5364 | `20260410` | `runs/exp10_cert_completeness_and_fair_wcd/receipt.json` |
| `exp11_independent_fem_holdout` | Stage 6 | `PASS` | 3/3 | 1015 | 3.1619 | `20260411` | `runs/exp11_independent_fem_holdout/receipt.json` |
| `exp12_pmin_codesign_pareto` | Stage 7 | `PASS` | 4/4 | 3945 | 9.3526 | `20260412` | `runs/exp12_pmin_codesign_pareto/receipt.json` |
| `exp13_high_dim_and_soft_sat` | Stage 7 | `PASS` | 3/3 | 2095 | 2.9439 | `20260413` | `runs/exp13_high_dim_and_soft_sat/receipt.json` |

---

## 2. Solver Reparameterization A/B (`exp05_reparam_milp_bench`)

| Case | Dim | Baseline `outer-t` Calls / Time | Candidate `reparam` Calls (MILP, LP) / Time | $k_1$ Width | Call Reduction | Time Speedup |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `exp03_D2_N2` | 2 | 6 / 14.54ms | 8 (0, 8) / 8.40ms | 0.56242 | 0.75x | 1.73x |
| `exp04_probe1_N2_noiseless` | 2 | 20 / 24.46ms | 10 (4, 6) / 9.16ms | 0.00000 | 2.0x | 2.671x |
| `exp04_probe2_N2_noisy` | 2 | 28 / 35.14ms | 10 (4, 6) / 23.80ms | 0.20464 | 2.8x | 1.476x |
| `N4_dual_anchor_delta_004` | 4 | 4 / 9.85ms | 8 (0, 8) / 10.56ms | 0.25705 | 0.5x | 0.932x |
| `N4_coupled_attenuator_delta_002` | 4 | 16 / 27.87ms | 11 (5, 6) / 43.80ms | 0.13348 | 1.455x | 0.636x |
| **Aggregate (5 cases)** | — | **74 / 111.86ms** | **47 / 95.73ms** | **0/5 UNRES** | **1.574x** | **1.168x** |

---

## 3. Strong Baselines & Fair WCD Attribution (`exp08` & `exp10`)

### 3.1 `exp08`: 4-Strategy Comparison (`T_max = 4`)

| Benchmark | Strategy | `SEPARATED` | Coverage | Mean $k_1$ Width | Max $k_1$ Width | Mean Steps | Calls | Time (s) | `UNRESOLVED` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| N=4 Drift Array | `bayesian_eig_bald` | 100.0% | 100.0% | 0.1941 | 0.3236 | 2.50 | 321 | 0.670 | 0.0% |
| N=4 Drift Array | `ceg_reparam_milp` | 100.0% | 100.0% | 0.1741 | 0.2770 | 1.00 | 108 | 0.257 | 0.0% |
| N=4 Drift Array | `random_uniform` | 100.0% | 100.0% | 0.4021 | 0.9808 | 2.17 | 225 | 0.478 | 0.0% |
| N=4 Drift Array | `worst_case_diameter` | 100.0% | 100.0% | 0.1741 | 0.2770 | 1.00 | 1464 | 3.298 | 0.0% |
| 2D scikit-fem | `bayesian_eig_bald` | 66.7% | 100.0% | 1.5352 | 5.0000 | 3.50 | 262 | 0.673 | 33.3% |
| 2D scikit-fem | `ceg_reparam_milp` | 100.0% | 100.0% | 0.6900 | 0.8686 | 2.67 | 187 | 0.389 | 0.0% |
| 2D scikit-fem | `random_uniform` | 83.3% | 100.0% | 0.8487 | 1.0750 | 3.50 | 337 | 0.955 | 0.0% |
| 2D scikit-fem | `worst_case_diameter` | 83.3% | 100.0% | 0.5726 | 1.0032 | 3.67 | 3620 | 8.239 | 16.7% |

### 3.2 `exp10`: Policy Gain vs Solver Gain Decomposition (`wcd_outer_t` vs `wcd_reparam_milp` vs `ceg_reparam_milp`)

| Benchmark | Strategy | `SEPARATED` | Coverage | Mean $k_1$ Width | Calls | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| N=4 Drift Array | `ceg_reparam_milp` | 100.0% | 100.0% | 0.17407 | 108 | 0.2532 |
| N=4 Drift Array | `wcd_outer_t` | 100.0% | 100.0% | 0.17407 | 3854 | 4.8356 |
| N=4 Drift Array | `wcd_reparam_milp` | 100.0% | 100.0% | 0.17407 | 1464 | 3.2488 |
| 2D scikit-fem | `ceg_reparam_milp` | 100.0% | 100.0% | 0.69001 | 187 | 0.3866 |
| 2D scikit-fem | `wcd_outer_t` | 100.0% | 33.3% | 0.33310 | 4719 | 5.4140 |
| 2D scikit-fem | `wcd_reparam_milp` | 83.3% | 100.0% | 0.57255 | 3620 | 7.9124 |

- **N=4 Attribution**: Solver gain = `2.633x` calls (`1.488x` time); Policy gain = `13.556x` calls (`12.829x` time); Total = `35.685x` calls (`19.095x` time).
- **2D FEM Attribution**: Solver gain = `1.304x` calls (`0.684x` time); Policy gain = `19.358x` calls (`20.465x` time); Total = `25.235x` calls (`14.003x` time).

---

## 4. Phase Map & Component Ablation (`exp09_phase_map_and_ablation`)

- **90-Point Phase Map (`runs/exp09_phase_map_and_ablation/phase_map_c_vs_Fmax.csv`)**: `ACTIVE_NO_GO = 10`, `SEPARATED_T2 = 38`, `SEPARATED_T3+ = 15`, `COLLISION = 20`, `UNRESOLVED = 7`.

| Component | Variant | Source | Coverage | Separated/Metric | Width Metric | Calls / Time | Gain Summary |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `Tier0_Analytic_Pruning` | `No_Tier0_Pruning (90pt Phase Map)` | `exp09_phase_map_and_ablation` | 1.0 | 53/90 | N/A (90pt scan) | 3935 / 8.80212 | Baseline (runs full CEG on 10 No-Go points) |
| `Tier0_Analytic_Pruning` | `With_Tier0_Pruning (AP-T-03)` | `exp09_phase_map_and_ablation` | 1.0 | 53/90 | N/A (10/10 No-Go pruned in 0 calls) | 3580 / 8.42426 | Saved 355 calls (1.10x) & 377.9ms on No-Go row |
| `Solver_Architecture` | `Outer_t_Splitting (seq_drift_inversion)` | `exp05_reparam_milp_bench` | 1.0 | 5/5 | Exact match (0.00000 to 0.56242) | 74 / 0.111858 | Baseline (8 outer-t slices) |
| `Solver_Architecture` | `Reparam_MILP (q=g/k, zero t-grid)` | `exp05_reparam_milp_bench` | 1.0 | 5/5 | Exact match (0.00000 to 0.56242) | 47 / 0.095729 | 1.574x fewer calls, 1.168x overall speedup (up to 2.56x) |
| `Continuum_Mismatch_Envelope` | `Uninflated (2*delta only)` | `exp06_fem_stress_test` | 0.3333 | 7/12 false-empty | mean=0.19604 (broken coverage) | N/A / N/A | UNSOUND: only 33.3% coverage on 2D FEM |
| `Continuum_Mismatch_Envelope` | `Global_Constant (2*delta + 2*g_max*rho_hat)` | `exp07_force_dependent_fem_envelope` | 1.0 | 0/12 | 12spec_mean=1.69457, mech2=4.86446 | N/A / N/A | 100% coverage, 0 empty, conservative on Mech2 |
| `Continuum_Mismatch_Envelope` | `Per_Channel_Linear (delta + g*rho_i(p_t))` | `exp07_force_dependent_fem_envelope` | 1.0 | 4/12 | 12spec_mean=1.12427, mech2=0.37132 | N/A / N/A | 100% coverage, 13.101x tighter Mech2, 1.507x tighter 12spec mean |

---

## 5. Independent 3-Split 2D FEM Hold-Out & OOD (`exp11_independent_fem_holdout`)

- **Fit Set**: 20 specimens (calibration only, excluded from test metrics).

| Split | $n$ | Empirical Coverage | 95% Clopper-Pearson LCB | Empty Rate | `SEPARATED` Rate | Mean $k_1$ Width | Max $k_1$ Width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hold-Out (Unseen Inclusions)** | 60 | 60/60 (100.0%) | **95.13%** | 0/60 (0.0%) | 21/60 (35.0%) | 1.06388 | 1.52164 |
| **OOD Challenge (Extreme)** | 20 | 8/20 (40.0%) | 21.71% | 7/20 (35.0%) | 4/20 (20.0%) | 1.30481 | 2.00657 |

---

## 6. Co-Design Pareto (`exp12`) & High-Dim / Soft-Sat (`exp13`)

### 6.1 `exp12` Pareto Front (`runs/exp12_pmin_codesign_pareto/pareto_c_S_energy.csv`, 60 designs, 52/60 `SEPARATED`)

| Coupling $c$ | Saturation $S$ | Steps $T$ | Total Energy $\sum F_t$ | $k_1$ Width | Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (0.0) | `3/4` (0.75) | 2 | 2.4 | 0.243409 | 27 |
| `1/10` (0.1) | `2` (2.0) | 3 | 4.6 | 0.122025 | 44 |
| `1/5` (0.2) | `1` (1.0) | 2 | 4.4 | 0.133040 | 46 |

### 6.2 `exp13` High-Dimensional Banded Scaling ($w=1, c=1/8$) & `soft_rational`

| Dimension $N$ | Vars $(q,g,b)$ | Status | Coverage | Steps | $k_1$ Width | Calls | Elapsed (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 10 | `SEPARATED` | True | 1 | 0.14510 | 15 | 0.02425 |
| 16 | 18 | `SEPARATED` | True | 1 | 0.14397 | 15 | 0.02224 |
| 32 | 34 | `SEPARATED` | True | 1 | 0.13975 | 15 | 0.04641 |

- **`soft_rational` Low-Force (`p_max=1/5`)**: `COLLISION`, `k1_width = 2.222468`, `lp_calls = 18`.
- **`soft_rational` Variable-Load (`p_0=(6,0), p_1=(1,0)`)**: `SEPARATED`, `k1_width = 0.72408`, `lp_calls = 2032`.
