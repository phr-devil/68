# FREEZE_MANIFEST_v3.0 (`ap-v3.0`)

- **Python**: `3.12.10` (`Windows-11-10.0.26300-SP0`)
- **Core Libraries**: `numpy 2.5.4`, `scipy 1.18.1`, `scikit-fem 12.0.2`, `torch 2.6.0+cu124` (CUDA=True), `python-flint 0.9.0`
- **Optional Backends**: `python-flint` available (`3.69x-4.01x` rational dot-product speedup); `pyscipopt`, `scip`, `soplex`, `gmpy2`, `febio`, `dolfinx`, `sofa` not installed.
- **v2.0 Frozen Baseline (`exp01`-`exp13`)**: 43/43 files verified intact via `manifests/SHA256SUMS.json` (`0` missing, `0` mismatch).

## v2.0 Frozen Reference Gates (`exp01`-`exp13`)

| Experiment ID | Gate | Elapsed (s) | Receipt |
| :--- | :---: | ---: | :--- |
| `exp01_2taxel_analytic_bench` | **PASS** | 0.071412 | `runs/exp01_2taxel_analytic_bench/receipt.json` |
| `exp02_tier0_exact_alignment` | **PASS** | 0.489675 | `runs/exp02_tier0_exact_alignment/receipt.json` |
| `exp03_stage2_drift_and_sat_break` | **PASS** | 0.110238 | `runs/exp03_stage2_drift_and_sat_break/receipt.json` |
| `exp04_drift_ceg_explorer` | **PASS** | 0.183434 | `runs/exp04_drift_ceg_explorer/receipt.json` |
| `exp05_reparam_milp_bench` | **PASS** | 0.223324 | `runs/exp05_reparam_milp_bench/receipt.json` |
| `exp06_fem_stress_test` | **PASS** | 1.618669 | `runs/exp06_fem_stress_test/receipt.json` |
| `exp07_force_dependent_fem_envelope` | **PASS** | 2.118708 | `runs/exp07_force_dependent_fem_envelope/receipt.json` |
| `exp08_strong_baselines_comparison` | **PASS** | 15.430807 | `runs/exp08_strong_baselines_comparison/receipt.json` |
| `exp09_phase_map_and_ablation` | **PASS** | 8.828696 | `runs/exp09_phase_map_and_ablation/receipt.json` |
| `exp10_cert_completeness_and_fair_wcd` | **PASS** | 22.536445 | `runs/exp10_cert_completeness_and_fair_wcd/receipt.json` |
| `exp11_independent_fem_holdout` | **PASS** | 3.161927 | `runs/exp11_independent_fem_holdout/receipt.json` |
| `exp12_pmin_codesign_pareto` | **PASS** | 9.352572 | `runs/exp12_pmin_codesign_pareto/receipt.json` |
| `exp13_high_dim_and_soft_sat` | **PASS** | 2.943902 | `runs/exp13_high_dim_and_soft_sat/receipt.json` |

## v3.0 Stage 8-10 Gates (`ap-v3.0`)

| Experiment ID | Gate | Solver Calls | Elapsed (s) | Receipt |
| :--- | :---: | ---: | ---: | :--- |
| `v3_exp11r_closed_loop_fem` | **PASS** | 3732 | 7.846088 | `runs/v3/v3_exp11r_closed_loop_fem/receipt.json` |
| `v3_exp13r_soft_sat_fair` | **PASS** | 2488 | 3.357581 | `runs/v3/v3_exp13r_soft_sat_fair/receipt.json` |
| `v3_exp14_extended_gauge_nogo` | **PASS** | 48 | 0.162022 | `runs/v3/v3_exp14_extended_gauge_nogo/receipt.json` |
| `v3_exp15_min_steps_hard_and_soft` | **PASS** | 91 | 0.310662 | `runs/v3/v3_exp15_min_steps_hard_and_soft/receipt.json` |
| `v3_exp16_actuator_coupling_and_Hc` | **PASS** | 627 | 1.708279 | `runs/v3/v3_exp16_actuator_coupling_and_Hc/receipt.json` |
| `v3_exp17_minimax_dp_and_8baselines` | **PASS** | 632 | 4.9263 | `runs/v3/v3_exp17_minimax_dp_and_8baselines/receipt.json` |
| `v3_exp18_dense_fullfield_scaling` | **PASS** | 21694 | 86.4901 | `runs/v3/v3_exp18_dense_fullfield_scaling/receipt.json` |
| `v3_exp19_reciprocal_force_vs_disp` | **PASS** | 930 | 0.8613 | `runs/v3/v3_exp19_reciprocal_force_vs_disp/receipt.json` |
| `v3_exp20_3d_nonlinear_fem` | **PASS** | 0 | 182.3819 | `runs/v3/v3_exp20_3d_nonlinear_fem/receipt.json` |
| `v3_exp21_public_tactile_data` | **PASS** | 0 | 0.6446 | `runs/v3/v3_exp21_public_tactile_data/receipt.json` |
| `v3_exp22_mech_work_codesign` | **PASS** | 0 | 2.5399 | `runs/v3/v3_exp22_mech_work_codesign/receipt.json` |
| `v3_reg_p0_counterexamples` | **PASS** | 7 | 0.032997 | `runs/v3/v3_reg_p0_counterexamples/receipt.json` |

## Manifest Integrity
- `active_perception_cert/manifests/SHA256SUMS.json` (v2.0): `43` files, `0` missing, `0` mismatch.
- `active_perception_cert/manifests/SHA256SUMS_v3.json` (v3.0): `63` files, `0` missing, `0` mismatch.
