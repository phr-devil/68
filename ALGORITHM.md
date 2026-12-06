# Algorithm & Code Architecture (`ALGORITHM.md`)

> **Authoritative Source**: All implementation lives under [`active_perception_cert/src/`](active_perception_cert/src/). Do not duplicate or diverge from the frozen source files.

## 1. Strict Verification Isolation (`Zero False Safety`)

Floating-point optimizers (`scipy.optimize.linprog` and `scipy.optimize.milp` via HiGHS) **only propose** candidate bounds, dual multipliers, or collision witnesses. Every final certification verdict (`SEPARATED` / `COLLISION` / `UNRESOLVED`) is independently adjudicated in [`active_perception_cert/src/verify/`](active_perception_cert/src/verify/) using **pure Python standard-library `fractions.Fraction`** arithmetic and Neumaier-Shcherbina dual bounds on the original nonlinear model. AST audits in `exp01`–`exp13` enforce zero `numpy`/`scipy`/`skfem` imports inside `src/verify/`.

## 2. Module Map

| Package / File | Role | Key Entry Points |
| :--- | :--- | :--- |
| [`active_perception_cert/src/models/operators.py`](active_perception_cert/src/models/operators.py) | Coupling kernel $K(c)$, hard/`soft_rational` saturation $\phi_S$, $\ell_\infty$ `NoiseBox` | `CouplingKernel`, `SaturationOperator`, `NoiseBox` |
| [`active_perception_cert/src/models/taxel2_press.py`](active_perception_cert/src/models/taxel2_press.py) | Stage 1 2-taxel active pressing model (`k1_abs`, `stiffness_linf`) | `Taxel2PressModel`, `TaskSpec` |
| [`active_perception_cert/src/models/drift_array.py`](active_perception_cert/src/models/drift_array.py) | Stage 2+ $N$-taxel static drift $(g, b)$ & force-dependent mismatch $\rho_i(p_t)$ | `DriftArrayModel`, `DriftObservation`, `DriftWorldState` |
| [`active_perception_cert/src/models/fem_continuum.py`](active_perception_cert/src/models/fem_continuum.py) | Independent 2D plane-stress `scikit-fem` oracle & inclusion builder | `ContinuumFEM2TaxelOracle`, `InclusionBox`, `calibrate_force_dependent_envelopes` |
| [`active_perception_cert/src/solvers/tier0_interface.py`](active_perception_cert/src/solvers/tier0_interface.py) | Pure-`Fraction` Tier-0 closed-form baselines (`AP-T-01/02/03`) | `tier0_analytic_baseline`, `ap_t_tier0_stage2_sat_break_check` |
| [`active_perception_cert/src/solvers/set_inversion.py`](active_perception_cert/src/solvers/set_inversion.py) | Stage 1 polyhedral set inversion & dual certificate proposer | `certify_set_inversion` |
| [`active_perception_cert/src/solvers/ceg_explorer.py`](active_perception_cert/src/solvers/ceg_explorer.py) | Stage 1 Counterexample-Guided Explorer | `plan_separating_action_ceg` |
| [`active_perception_cert/src/solvers/seq_drift_inversion.py`](active_perception_cert/src/solvers/seq_drift_inversion.py) | `LESSON-AP-02` outer-$t$ splitting with joint $\beta \in [-Bt, Bt]$ | `sequential_drift_set_inversion` |
| [`active_perception_cert/src/solvers/reparam_drift_inversion.py`](active_perception_cert/src/solvers/reparam_drift_inversion.py) | $q_i = g/k_i$ piecewise-linear Dinkelbach MILP + mode dual prover | `reparam_drift_set_inversion` |
| [`active_perception_cert/src/solvers/ceg_drift_explorer.py`](active_perception_cert/src/solvers/ceg_drift_explorer.py) | Stage 2+ closed-loop CEG-Explorer under drift | `run_ceg_drift_explorer` |
| [`active_perception_cert/src/solvers/baselines_drift.py`](active_perception_cert/src/solvers/baselines_drift.py) | Unified runner for `random_uniform`, `bayesian_eig_bald`, `wcd_outer_t`, `wcd_reparam_milp`, `ceg_reparam_milp` | `run_exploration_strategy` |
| [`active_perception_cert/src/solvers/soft_sat_inversion.py`](active_perception_cert/src/solvers/soft_sat_inversion.py) | `soft_rational` tangent+secant exact outer-envelope solver | `solve_soft_rational_outer_envelope` |
| [`active_perception_cert/src/verify/certificates.py`](active_perception_cert/src/verify/certificates.py) | Pure-stdlib `Fraction` verifiers for witnesses & dual proofs | `verify_separation_certificate`, `verify_reparam_drift_k1_enclosure`, `verify_drift_collision_witness` |
| [`active_perception_cert/src/verify/integrity.py`](active_perception_cert/src/verify/integrity.py) | Structured `receipt.json` & `SHA256SUMS.json` integrity checker | `verify_sha256_manifest`, `write_receipt` |
