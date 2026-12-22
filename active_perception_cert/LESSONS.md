# Lineage & Lessons Log (`LESSONS.md`)

This log records negative results, `UNRESOLVED` boundary cases, solver-vs-theory conflicts (`GATE_FAIL`), and A/B ablation decisions for `active_perception_cert`.

## Entry Format

- **Date / Exp ID**: YYYY-MM-DD / `expXX_...`
- **Category**: `GATE_FAIL` | `UNRESOLVED_BOUNDARY` | `ABLATION_REJECTED` | `INTERFACE_NOTE`
- **Observation**: Concrete numerical/symbolic evidence and receipt path.
- **Root Cause & Action**: Diagnosis and required fix or AP-T alignment item.

---

## Entries

### 2026-12-04 / `stage1_init`
- **Category**: `INTERFACE_NOTE`
- **Observation**: Initialized Stage 1 2-taxel coupled hard-saturation pressing prototype with row-stochastic coupling kernel $K(c) = \begin{pmatrix} 1-c & c \\ c & 1-c \end{pmatrix}$, compliance-space exact polyhedral decomposition ($s_i = 1/k_i$), and Neumaier-Shcherbina exact `Fraction` dual verification.
- **Root Cause & Action**: Confirm exact coupling normalization, task functional $g(k)$, and closed-form Tier 0 formula with AP-T theory track before advancing to Stage 2.

### 2026-12-04 / `exp01_2taxel_analytic_bench` (initial calibration)
- **Category**: `UNRESOLVED_BOUNDARY`
- **Observation**: At `eps = 1/20` (5% of half-scale `S=2`) with `k in [1, 4]` and `delta = 1/2`, the exact `Fraction` verifier revealed two distinct effects: (1) high-stiffness indentation sensitivity scales as `1/k^2 = 1/16`, producing genuine nonlinear collision witnesses around `k2 in [3.4, 3.93]`; (2) global-F(H) compliance lower bounds `s_i_L` can be looser than branch-local compliance lower bounds, causing `UNRESOLVED` on some single-channel actions (`alpha = 0`).
- **Root Cause & Action**: Calibrated Stage 1 smoke benchmark noise box to `eps = 1/50` (1% of full-scale `S=2`), where Step 1 still produces a large saturation-induced `COLLISION` (gap > 2.5) and Step 2 admits a certified `SEPARATED` action. Logged branch-local `s_i_L` tightening as a candidate Stage 2 A/B mechanism.

### 2026-12-04 / `exp02_tier0_exact_alignment` (Stage 1 Closure)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Achieving exact boundary certification (`SEPARATED` with `exact_max_dual_bound == 1 == 2*tau`) at the AP-T optimal minimum-force action `u1* = (3/2, 1)` on `S_sat(u0)` required three exact algebraic refinements without compromising Zero False Safety:
  1. **Zero-gap stiffness-to-compliance threshold**: replaced the loose conservative bound `delta * s_L^2` with the exact algebraic contrapositive `delta * s_L^2 / (1 - delta * s_L)` (for `delta * s_L < 1`), eliminating the relaxation gap at `s1_L = 1/4, delta = 1` (`1/12` exact vs `1/16` loose).
  2. **Branch-local compliance lower-bound proofs**: upper-saturation branches (`U`) restrict `s1 >= 3/4` locally; certifying `s_i_L` per branch via independent Neumaier-Shcherbina dual proofs prevents false `UNRESOLVED` on saturated branches.
  3. **Exact dual rationalization in solver**: HiGHS float duals (e.g. `0.8333333333333334`) introduce `~1e-16` Neumaier residuals right on the `== 2*tau` boundary; snapping candidate duals via `limit_denominator` inside `src/solvers/` (while `src/verify/` checks the rational proof with zero tolerance) recovers exact `Fraction(5, 6)` and exact zero residual.
- **Root Cause & Action**: Both Case A (exact match `k_sat = 4`, `u1* = (3/2, 1)`, `exact_max_dual_bound = 1`, CEG min force `= 3/2`) and Case B (`ACTIVE_NO_GO`, unbreakable witness `(1,1)` vs `(21/10,1)` across `[10, 12] x [0, 1]`) passed 9/9 gates with zero theoretical deviation. Stage 1 closed.

### 2026-12-04 / `exp03_stage2_drift_and_sat_break` (Stage 2 Launch)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Implemented N-taxel static calibration drift `(x, g, b)` model (`drift_array.py`), pure-Fraction Stage 2 Tier-0 saturation-breaking check (`ap_t_tier0_stage2_sat_break_check`), and `LESSON-AP-02` outer-1D `t = 1/g` splitting sequential set inversion (`seq_drift_inversion.py`). Initial run showed boundary floating-point LP primal solutions (`eps_pull=0`) can violate `|y_pred - y_obs| <= delta` by `~1e-16` in exact `Fraction` arithmetic, causing `verify_drift_collision_witness` to reject them as `UNRESOLVED`.
- **Root Cause & Action**: Added exact-`Fraction` history feasibility filtering inside the solver's interior-pull loop (`eps_pull in {0, 1e-12, 1e-9, 1e-6, 1e-4}`) before proposing a `DriftCollisionWitness` to `src/verify`. All 8/8 gates in `exp03` passed: Case D1 confirmed `AP-T-03` scale-invariant Active No-Go across `[0, 9/10]^2`, and Case D2 confirmed exact dual-anchor gain interval `[27/10, 31/10]` (`NOT_APPLICABLE`, never `SEPARATED`) plus `k1` contraction from `[1, 6]` (width `5.0`) to `[1.7576, 2.3200]` (width `0.5624 <= 1.0`, `SEPARATED`) after 1 linear-regime press.

### 2026-12-04 / `exp04_drift_ceg_explorer` (Stage 2.5 Coupled-Attenuator Break-In & CEG-Explorer)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Verified the coupled-attenuator break-in mechanism with no zero-force anchor (`F_min = 1 > 0`) and large bias bound (`B = 2 > (S/2)*(g_max - g_min) = 1`):
  - **Probe 1 (`delta = 0`, `k*=(2,5), g*=2, b*=3/2`)**: Even after Step 0 alone (`p_0 = (6, 0)`, ch1 saturated, ch2 coupled-linear `3/4 < 1`), the coupled channel differential against the saturated channel plus `b <= B = 2` already contracts `k_1` to `[9/5, 9/4]` (width `9/20 = 0.45 <= 1`, `SEPARATED`). After Step 1 (`p_1 = (1, 0)`), `k_1` contracts to exact `[2, 2]` (width `0`), empirically refuting `"B > 1 => Active No-Go"`.
  - **Probe 2 (`delta = 1/50`, closed-loop `ceg_drift_explorer` from empty history)**: Automatically converged in `T = 2` actions (`p_1 = (0, 4)`, `p_2 = (4, 0)`) to certified `k_1 in [265/139, 19/9]` (`[1.9065, 2.1111]`, width `256/1251 ~= 0.2046 <= 1.0`, `SEPARATED`) in `96` LP calls (`0.0978s`).
- **Root Cause & Action**: Cross-channel mechanical coupling (`c = 1/4`) provides an internal linear-vs-saturated differential reference within a single press, breaking unknown `(g, b)` drift without requiring a zero-force anchor. Stage 2.5 complete; all frozen Stage 1/2 benchmarks (`exp01`-`exp03`) remain 100% PASS.

### 2026-12-04 / `exp05_reparam_milp_bench` (Reparameterized q=g/k Solver A/B)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Implemented `q_i = g / k_i` reparameterized piecewise-linear MILP solver (`reparam_drift_inversion.py`) with exact-Fraction mode dual verification (`verify_reparam_drift_k1_enclosure`, zero outer `t`-grid). Initially, classifying saturation slots in `float` created spurious binary variables on exact boundaries (`1.0000000000000002`), slowing 0-binary cases from `~8ms` to `~33ms`. Switching slot classification to exact `Fraction` and dispatching 0-binary Dinkelbach steps to `linprog` resolved the overhead.
- **Root Cause & Action**: Across 5 cases (including two `N=4` arrays), Candidate B achieved **1.57x fewer solver calls** (`74 -> 47`), **1.09x overall speedup** (up to **2.69x** on `exp04_probe1`), `0/5` `UNRESOLVED`, and exact `k_1` width parity with Baseline A. Retained for Stage 3.

### 2026-12-04 / `exp06_fem_stress_test` (Independent 2D scikit-fem Continuum Stress Test)
- **Category**: `UNRESOLVED_BOUNDARY`
- **Observation**: Evaluated the nominal `K(c)` certified solver against an independent 2D plane-stress `scikit-fem` heterogeneous elastic slab (12 soft-matrix + inclusion specimens, `c_nom = 0.1275`).
  - Measured non-homologous mismatch: `rho_hat = 0.04889` (sat-break protocol) and `rho_hat = 0.09778` (coupled-attenuator protocol).
  - **Mechanism 1 (Saturation Break-In)** survived strongly (`2.93x` tighter `k_1` width vs linear-only, `1.3871` vs `4.0656`, covering true `k1_eff = 2.6140`).
  - **Mechanism 2 (Coupled Attenuator, `F_min = 1, B = 2`)** survived under local continuum mismatch (`rho = 0.0028` -> width `0.2852`, `SEPARATED`), but degraded to width `4.8645` under global worst-case inflation (`rho_hat = 0.0978`).
  - **12-Specimen Coverage Audit**: Uninflated (`2*delta`) achieved only `4/12` (`33.3%`) coverage with `7/12` falsely empty sets; robust inflation (`2*delta + 2*g_max*rho_hat`) restored `12/12` (`100.0%`) coverage (`0/12` empty, mean width `1.7044`).
- **Root Cause & Action**: Global constant additive mismatch inflation `g_max * rho_hat` is sound (100% coverage) but overly conservative on low-force channels because FEM cross-coupling error scales with applied force `p`. Stage 3 should adopt force-proportional / per-channel mismatch envelopes `rho(p)` to retain both 100% continuum coverage and tight `SEPARATED` widths.

### 2026-12-04 / `exp07_force_dependent_fem_envelope` (Force-Dependent Linear FEM Envelope)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Upgraded `DriftObservation`, `build_reparam_drift_mode_system_exact`, `reparam_drift_inversion`, and `verify_drift_collision_witness` to support exact linear force-dependent mismatch `g * rho_i(p_t)` in `(q, g, b)` coordinates. On the 12 heterogeneous 2D `scikit-fem` specimens:
  - **Mechanism 2 (Coupled Attenuator, `F_min=1, B=2`)**: certified `k_1` width shrank from `4.8645` (`exp06` global constant) to `1.0383` (isotropic linear, `4.68x` tighter) and `0.3713` (per-channel linear, **`13.10x` tighter**, `SEPARATED`, true `k1_eff` covered).
  - **12-Specimen Audit**: per-channel linear envelope maintained **`12/12` (`100%`) true coverage** and `0/12` false-empty while tightening mean certified width by **`1.51x`** (`1.6946 -> 1.1243`) and raising `SEPARATED` from `0/12` to `4/12`.
- **Root Cause & Action**: Keeping `g` as a linear variable in `g * rho_i(p_t)` and distinguishing diagonal vs cross-taxel shear coupling eliminates the global `g_max * rho_hat` over-conservatism while preserving Zero False Safety.

### 2026-12-04 / `exp08_strong_baselines_comparison` (Fair 4-Way Strong Baseline Benchmark)
- **Category**: `INTERFACE_NOTE`
- **Observation**: Under identical action space `U`, step budget `T_max = 4`, noise/mismatch bounds, and pure-`Fraction` certification:
  - **N=4 Drift Array (6 trials)**: `ceg_reparam_milp` achieved `100%` `SEPARATED`, `100%` coverage, `mean_w = 0.1741`, `steps = 1.00`, matching greedy minimax `worst_case_diameter` with **`13.6x` fewer solver calls** (`108` vs `1464`) and **`12.8x` speedup** (`0.265s` vs `3.387s`), while outperforming `bayesian_eig_bald` (`steps = 2.50`) and `random_uniform` (`mean_w = 0.4021`).
  - **Independent 2D `scikit-fem` Continuum (6 heterogeneous inclusions)**: `ceg_reparam_milp` was the **only** method achieving **`100%` `SEPARATED`** and **`0%` `UNRESOLVED`** (`mean_w = 0.6900`, `max_w = 0.8686`, `steps = 2.67`, `0.398s`), using **`19.4x` fewer calls** and **`21.3x` less time** than `worst_case_diameter` (`83.3%` `SEPARATED`, `8.463s`), and clearly outperforming `bayesian_eig_bald` (`66.7%` `SEPARATED`, `33.3%` `UNRESOLVED`) and `random_uniform` (`83.3%` `SEPARATED`).
- **Root Cause & Action**: Counterexample-guided exploration (`ceg_reparam_milp`) directly targets worst-case feasible ambiguity without brute-force minimax lookahead or particle-filter degeneracy. Stage 4 complete.

### 2026-12-06 / `exp09_phase_map_and_ablation` & `AP-v1.0-rc` Freeze
- **Category**: `INTERFACE_NOTE`
- **Observation**: Completed the 90-point `(c, F_max)` phase map (`c in [0, 0.45]`, `F_max in [0.8, 6.0]`) and unified 7-row component ablation table (`phase_map_c_vs_Fmax.csv`, `ablation_summary.csv`). Phase breakdown: `ACTIVE_NO_GO = 10` (`F_max = 0.8 < P_sat_min = 1`, all 10 pruned by `AP-T-03` Tier-0 in `0` solver calls, saving `355` calls / `387.3ms`), `SEPARATED_T2 = 38`, `SEPARATED_T3+ = 15`, `COLLISION = 20`, `UNRESOLVED = 7` (at intermediate low-force boundaries `F_max in [1.0, 2.0]` where step-budget `T_max=4` or grid resolution leaves residual width just above `1.0`), `all_sound = True` (`100%` true-stiffness coverage).
- **Root Cause & Action**: All 9 benchmarks (`exp01`–`exp09`) passed full regression with `0` errors and `33`-file `manifests/SHA256SUMS.json` verified (`bd7464641c581c7f542b92850165d8a4d539ddc07ceb761e2a6283524f26b549`). Froze `AP-v1.0-rc` in `FREEZE_MANIFEST_v1.0.md`.

### 2026-12-06 / `exp10_cert_completeness_and_fair_wcd` & `exp11_independent_fem_holdout` (Stage 6 P0/P1 Audits)
- **Category**: `INTERFACE_NOTE`
- **Observation**:
  - **`exp10` (Completeness & Fair WCD Attribution)**:
    1. Audited `verify_reparam_drift_k1_enclosure` and `reparam_drift_set_inversion`: confirmed full-branch enumeration across all unpruned saturation modes (`UNRESOLVED` if any mode is missing), strict `Fraction` rejection of over-tight Dinkelbach proposals, and `AP-T-10-rev` heterogeneous-gain collision threshold `2*delta + (g + g')*rho_c`.
    2. Decomposed CEG vs WCD speedup using shared-solver `wcd_reparam_milp`: on `N=4`, **solver gain** (`wcd_outer_t -> wcd_reparam_milp`) = `2.633x` calls (`1.488x` time) and **policy gain** (`wcd_reparam_milp -> ceg_reparam_milp`) = `13.556x` calls (`12.829x` time); on 2D `scikit-fem`, **policy gain** = `19.358x` calls (`20.465x` time) with higher `SEPARATED` rate (`100.0%` vs `83.3%`).
  - **`exp11` (Zero-Leakage 3-Split FEM Hold-Out & OOD)**:
    1. Calibrated `per_channel` linear envelope strictly on 20 Fit specimens.
    2. On **60 unseen Hold-Out inclusions** (new positions/sizes/stiffnesses): **`60/60` (`100.0%`)** true `k1_eff` coverage, **95% one-sided Clopper-Pearson LCB = `95.13%`**, `0/60` empty sets, `21/60` (`35.0%`) `SEPARATED`, mean `k1` width = `1.06388`.
    3. On **20 extreme OOD specimens** (bridging/surface-flush/high-contrast): coverage dropped honestly to **`8/20` (`40.0%`, 95% LCB = `21.71%`)** with `7/20` empty-set abstentions.
- **Root Cause & Action**: Closed all 3 P0/P1 review gaps without touching frozen `exp01`–`exp09`.

### 2026-12-06 / `exp12_pmin_codesign_pareto` & `exp13_high_dim_and_soft_sat` (Stage 7)
- **Category**: `INTERFACE_NOTE`
- **Observation**:
  - **`exp12` (`AP-T-11` H1 + `(c, S, pi)` Co-Design Pareto)**:
    - Verified `AP-T-11` Case H1 in exact `Fraction`: at `c = 0`, `w_a=(2, 2/5, g=3/2, b=0)` and `w_b=(4, 4/5, g'=1, b'=1/2)` yield identical observations `(3/2, 3/4)` and `(3/4, 3/4)` (`COLLISION`, gap `2`); at `c* = 1/5`, they separate strictly (`SEPARATED`, `k1 in [2, 2]`).
    - Scanned 60 `(c, S)` designs under `p_min = 1/5`, `delta = 1/50`: `100%` true coverage, `52/60` `SEPARATED`, 3-point Pareto front with min-energy `(c=0, S=3/4, E=2.4, w=0.2434)` and min-width `(c=1/10, S=2, E=4.6, w=0.1220)`.
  - **`exp13` (`N=8, 16, 32` Sparse Scaling & `soft_rational`)**:
    - Under `w=1` banded tridiagonal coupling (`c=1/8`) and localized probing, `ceg_reparam_milp` scaled cleanly to `N=8` (`0.024s`, `w=0.1451`), `N=16` (`0.022s`, `w=0.1440`), and `N=32` (`0.046s`, `w=0.1398`) with `15` solver calls and `0` `UNRESOLVED`. (Honest boundary: dense simultaneous multi-taxel saturation across all `N` channels would grow `num_sat_modes` exponentially without subgraph decomposition.)
    - Under smooth `soft_rational` (`phi_S(z) = S*z/(S+z)`, no hard clip corner), exact-`Fraction` tangent+secant outer envelopes proved `COLLISION` (`w=2.2225`) in the low-force regime (`p_max=1/5`) vs `SEPARATED` (`w=0.7241`) under variable-load pressing (`p_0=(6,0), p_1=(1,0)`, `delta=1/100`).
- **Root Cause & Action**: Stage 7 complete; all frozen benchmarks (`exp01`–`exp11`) remain intact.

### 2026-12-21 / `v3_exp14_extended_gauge_nogo` (`S_max/S_min = inf` Bug Fix)
- **Category**: `GATE_FAIL` (Audit Fix)
- **Observation**: In Stage 8 `v3_exp14_extended_gauge_nogo.py`, the `S_max / S_min = inf` branch erroneously set `lam_cap = 4` (omitting `g_max / g_min = 2` from `Lambda = min(k_max/k_min, g_max/g_min)`), reporting `theo_lb = 1.5` and hardcoded `emp_half_w = 1.5` under `k in [1, 4], g in [1, 2]`.
- **Root Cause & Action**: Fixed `lam_cap = min(4, 2) = 2` (`theo_lb = 1.0`) and replaced the hardcoded `1.5` with an exact `Fraction` `verify_unknown_s_gauge_nogo` check (`(2, 2, g=1, S=2)` vs `(4, 4, g=2, S=1)`, `gap = 2`, `emp_half_w = 1.0`, `ACTIVE_NO_GO`), explicitly logging `(k, g)` bounds in `exp14_gauge_curve.csv` and `receipt.json`.


### [2026-12-21] `Stage 9` — `solve_unknown_s_inversion` Hard-Sat Scope & `E_mech` vs `sum(F_t)` Rank Reversal
- **Observation**:
  1. `solve_unknown_s_inversion` encodes piecewise-linear hard saturation `clip(z, 0, g*S) + b`; passing `soft_rational` observations into it triggers `MODEL_INCONSISTENT` or invalid interval bounds (seen during `exp17` Part B initial run), whereas `MinimaxDPPlanner` uses `forward_exact` and supports both `hard` and `soft_rational`.
  2. In `exp22_mech_work_codesign`, replacing cumulative force proxy `sum(F_t)` with true quasistatic elastic work `E_mech = 0.5 * p^T A(x, c)^{-1} p` produced `36/63` rank-order differences across the `(c, S)` design grid, demonstrating that force sum is not monotone with elastic mechanical work under coupling `c`.
- **Action**: Restricted `exp17` Part B (which relies on `solve_unknown_s_inversion`) to the `hard` saturation benchmark while retaining both `hard` and `soft_rational` in Part A `MinimaxDPPlanner`, and logged `36/63` rank reversals in `exp22`.


### [2026-12-22] `Stage 11` — `exp20` `FalseCertRate` Denominator / UCB Bug & `K_nom` Calibration
- **Observation**: In the initial `exp20` run, `K_nom` used `[0.7, 0.1, 0.1, 0.1]` instead of the 3D homogeneous Neo-Hookean block's actual compliance coupling (`diag ~ 0.90, neighbor ~ 0.05`), inflating `gamma_0, gamma_1` so `certified_rate = 0.0` (`n_certified = 0`). Meanwhile, `_clopper_pearson_ucb(0, max(cert_cnt, 1))` fell back to `n=1` (`UCB = 0.95`), and `3` Hold-Out samples exceeded `k_max=6.0` (while `k_min=1.0` was also slightly tight for soft matrix `k_sec ~ 1.14`).
- **Action**: Calibrated `K_nom` to `[0.90, 0.05, 0.05, 0.0]` on the homogeneous 3D block, set `k_min=4/5`, and fixed `_clopper_pearson_ucb` to return `None` (`"N/A"` when `n_certified == 0`) and report `n_certified`, `n_false_cert`, and `FalseCertRate = n_false_cert / n_certified` explicitly.
