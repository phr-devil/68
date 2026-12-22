# AP-v3.0 Experiments Evidence (`03_EXPERIMENTS_EVIDENCE_v3.md`)

Auto-generated directly from `runs/v3/*/receipt.json` and frozen CSVs (zero manual transcription).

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

### `v3_exp11r_closed_loop_fem` (`PASS`)
- `[PASS]` **holdout_60_closed_loop_ceg_certified_and_safe**: Hold-Out (60): CL-CEG cov=60/60 (95%LCB=95.13%), CERT=57/60 (95.0% vs Fixed 31.7%), FalseCertRate=0.0 (95%UCB=5.12%), mean_w=0.7226, steps=3.033
- `[PASS]` **ood_20_false_cert_and_unintercepted_reported**: OOD (20): CL-CEG cov=8/20, empty=2/20, unintercepted_miss=10/20, CERT=16/20, FalseCert=2/16 (95%UCB=34.38%)

### `v3_exp13r_soft_sat_fair` (`PASS`)
- `[PASS]` **equal_precision_var_load_beats_low_force_at_converged_tier**: Tier (6,1): low=2.222468 vs var=2.585911 (0.859x); Tier (12,3): low=2.222468 vs var=1.140205 (1.949x); Tier (16,5): low=2.222468 vs var=0.72408 (3.069x, POSTERIOR_CERTIFIED); relax_bonus(var)=3.57x, relax_bonus(low)=1.00x
- CSV: `runs/v3/v3_exp13r_soft_sat_fair/exp13r_fair_precision.csv`

### `v3_exp14_extended_gauge_nogo` (`PASS`)
- `[PASS]` **v3_t1_gauge_active_nogo_hard_and_soft**: hard=ACTIVE_NO_GO (gap=2), soft_rational=ACTIVE_NO_GO (gap=2)
- `[PASS]` **s_ratio_scan_respects_theoretical_gauge_lb**: S_ratio=1.0: emp_hw=0.10127 >= theo_lb=0.0 (POSTERIOR_CERTIFIED); S_ratio=1.25: emp_hw=0.49023 >= theo_lb=0.4 (POSTERIOR_CERTIFIED); S_ratio=1.5: emp_hw=0.74185 >= theo_lb=0.66667 (AMBIGUOUS_NOW); S_ratio=2.0: emp_hw=1.05639 >= theo_lb=1.0 (AMBIGUOUS_NOW); S_ratio=4.0: emp_hw=1.06015 >= theo_lb=1.0 (AMBIGUOUS_NOW); S_ratio=inf: emp_hw=1.0 >= theo_lb=1.0 (ACTIVE_NO_GO)
- CSV: `runs/v3/v3_exp14_extended_gauge_nogo/exp14_gauge_curve.csv`

### `v3_exp15_min_steps_hard_and_soft` (`PASS`)
- `[PASS]` **v3_t2_no_oracle_mode_confirmation**: No-oracle 2-step certified=7/8 (avg modes=4.00) vs known-mode=7/8 (soft/mid k1 certified without oracle; hard k1>=5 needs >6N to confirm S)
- `[PASS]` **v3_t4_soft_three_load_exact_and_layout_comparison**: delta=0 exact recovery w=0.0: True; at delta=1e-2: low/knee/high w=0.563937 vs uniform w=1.102841 (1.96x tighter)
- CSV: `runs/v3/v3_exp15_min_steps_hard_and_soft/exp15_soft_three_load.csv`

### `v3_exp16_actuator_coupling_and_Hc` (`PASS`)
- `[PASS]` **v3_t3_c0_single_vs_dual_actuator**: c=0 single-actuator=AMBIGUOUS_NOW (w=2.0000) vs dual-actuator=POSTERIOR_CERTIFIED (w=0.0000)
- `[PASS]` **v3_t3_det_H_peaks_at_0_25_and_scan_complete**: |det H(c)| peaks at c=0.25 (|det|=0.075); min cond_norm at c=0.25; best noisy worst_w=1.30907 at c=0.25
- CSV: `runs/v3/v3_exp16_actuator_coupling_and_Hc/exp16_hc_coupling_scan.csv`

### `v3_exp17_minimax_dp_and_8baselines` (`PASS`)
- `[PASS]` **partA_N1_Smax_1_ub_ge_lb**: 
- `[PASS]` **partA_N1_Smax_3/2_ub_ge_lb**: 
- `[PASS]` **partA_N1_Smax_2_ub_ge_lb**: 
- `[PASS]` **partA_N2_hard_ub_ge_lb**: 
- `[PASS]` **partA_N2_soft_rational_ub_ge_lb**: 
- `[PASS]` **v3_t5_3_2_single_taxel_optimal_force_regression**: [{'label': 'p_1.0', 'p': 1.0, 'worst_hw': 0.571429, 'expected_hw': 0.571429}, {'label': 'p_1.6', 'p': 1.6, 'worst_hw': 0.4, 'expected_hw': 0.4}, {'label': 'p_bal', 'p': 1.614734, 'worst_hw': 0.397075, 'expected_hw': 0.397075}]
- `[PASS]` **partB_ceg_v3_100pct_coverage**: 
- `[PASS]` **partB_ceg_v3_beats_or_matches_random_width**: 
- `[PASS]` **partB_exact_minimax_dp_dominates_or_matches_all**: 
- CSV: `runs/v3/v3_exp17_minimax_dp_and_8baselines/exp17_baselines.csv`

### `v3_exp18_dense_fullfield_scaling` (`PASS`)
- `[PASS]` **bnb_matches_leaf_enum_zero_false_pruning**: tau=0.5: enum=POSTERIOR_CERTIFIED bnb=POSTERIOR_CERTIFIED; tau=0.025: enum=AMBIGUOUS_NOW bnb=AMBIGUOUS_NOW
- `[PASS]` **scaling_matrix_completed_with_verified_certificates**: total=90, cert=44, ambig=4, unres=42, avg_ver_cert=0.010629s, avg_ver_unres=0.000000s
- CSV: `runs/v3/v3_exp18_dense_fullfield_scaling/exp18_scaling_matrix.csv`

### `v3_exp19_reciprocal_force_vs_disp` (`PASS`)
- `[PASS]` **disp_no_total_f_is_blind_active_nogo**: ['ACTIVE_NO_GO', 'ACTIVE_NO_GO', 'ACTIVE_NO_GO']
- `[PASS]` **force_indep_and_mixed_unilateral_valid**: mixed_unilateral_p_ge_0=True
- `[PASS]` **correlated_envelope_reduces_false_ambig_with_full_coverage**: {'n_trials': 30, 'correlated_cert_rate': 1.0, 'independent_cert_rate': 0.4, 'correlated_false_ambig_rate': 0.0, 'independent_false_ambig_rate': 0.6, 'correlated_coverage': 1.0, 'independent_coverage': 1.0}
- CSV: `runs/v3/v3_exp19_reciprocal_force_vs_disp/exp19_reciprocal_modes.csv`

### `v3_exp20_3d_nonlinear_fem` (`PASS`)
- `[PASS]` **3d_neohookean_contact_ablations_completed**: ablations=4, depths=4
- `[PASS]` **holdout_ceg_v3_zero_false_cert_and_high_coverage**: cov=1.0 (LCB=0.8871), false_cert=0/0 (UCB=N/A)
- CSV: `runs/v3/v3_exp20_3d_nonlinear_fem/exp20_3d_hyperelastic.csv`
- Evaluation summary (`HoldOut_25` & `OOD_10`):
  - `HoldOut_25` / `ceg_v3`: cov=`1.0` (LCB=`0.8871`), cert=`0/25`, false_cert=`0/0` (UCB=`N/A`)
  - `HoldOut_25` / `fixed_multilevel`: cov=`1.0` (LCB=`0.8871`), cert=`0/25`, false_cert=`0/0` (UCB=`N/A`)
  - `HoldOut_25` / `random`: cov=`1.0` (LCB=`0.8871`), cert=`0/25`, false_cert=`0/0` (UCB=`N/A`)
  - `OOD_10` / `ceg_v3`: cov=`0.8` (LCB=`0.4931`), cert=`1/10`, false_cert=`1/1` (UCB=`1.0`)

### `v3_exp21_public_tactile_data` (`PASS`)
- `[PASS]` **public_real_tactile_data_verified_with_sha256**: files=12, total_bytes=862730
- `[PASS]` **four_counterfactual_audits_completed**: audit_rows=16
- CSV: `runs/v3/v3_exp21_public_tactile_data/exp21_real_data_audit.csv`
- Proxy definition: Dimensionless normalized secant stiffness k_est_norm = median((F_z / f_scale) / (Delta_z / d_scale)) over active contact samples (F_z > 20% peak); raw secant_k_raw_N_per_m = median(F_z / Delta_z) in N/m.
- `mat4` note: mat4 exhibits viscoelastic/sliding tangential hysteresis and stick-slip exceeding the static Hookean + rho=0.15 envelope under raw g=1, b=0.

### `v3_exp22_mech_work_codesign` (`PASS`)
- `[PASS]` **pareto_4d_nonempty**: pareto_4d_count=5/63
- `[PASS]` **c_pos_enables_T2_breakthrough_over_c0**: c0_needs_T3=False, c_pos_T2_ok=True
- `[PASS]` **E_mech_differs_from_sum_F_proxy**: rank_order_differences=36/63
- CSV: `runs/v3/v3_exp22_mech_work_codesign/exp22_mech_work_pareto.csv`

### `v3_reg_p0_counterexamples` (`PASS`)
- `[PASS]` **v3_verifier_isolation**: AST audit confirmed src/v3/v3_verifier.py & semantics.py are pure stdlib
- `[PASS]` **p0_1_apt07_bcrit_3_over_4_zero_contraction**: B_crit_new=3/4 (old=5/4), B=1 > B_crit_new; at y=2, (g=1, b=1) and (g=3, b=-1) both valid -> [1,3] zero contraction
- `[PASS]` **p0_2_apt02_noise_overflow_ambiguous_now**: verdict=AMBIGUOUS_NOW, gap=21/20 > 1, |y_a(p1)-y_b(p1)|=315/3392 <= 2*delta=1/10 (x'=53/20 overflows k_sat=5/2)
- `[PASS]` **p0_3_apt11_c0_unique_solvability**: modes=(('S', 'L', 'L', 'L'),) (unique across full prior), det_4x4=3/100, verdict=POSTERIOR_CERTIFIED, k1_interval=(Fraction(2, 1), Fraction(2, 1))
