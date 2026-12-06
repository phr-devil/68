# Paper Writing Brief (`AP-v2.0`)

> **Target Audience**: Co-authors and AI scientific writing assistants.  
> **Companion Documents**: [02_THEORY_COMPENDIUM.md](02_THEORY_COMPENDIUM.md) (exact theory) & [03_EXPERIMENTS_EVIDENCE.md](03_EXPERIMENTS_EVIDENCE.md) (verified data tables).

---

## 1. Core Scientific Thesis (v2.0)

**Title Concept**: *Saturation and Mechanical Coupling as Endogenous Calibration References: Exact-Verified Active Perception under Unknown Drift*

Traditional **Active Fault Detection (AFD)** and **Optimal Experimental Design (OED)** treat sensor saturation and cross-channel mechanical coupling purely as nuisances to be avoided. We prove and empirically verify the opposite under **unknown static calibration drift** $(g, b)$ ($y_t = g \cdot \operatorname{clip}(K (p_t / k), 0, S) + b\mathbf{1} + e_t$):

1. **Scale-Invariance Blind Spot (`AP-T-03`)**: When all admissible actions stay strictly inside the linear regime ($p_{\max} < S k_{\min} / \bar{\kappa}$), $(k, g) \mapsto (\lambda k, \lambda g)$ is an exact observational symmetry—no adaptive policy can identify $k_1$ (`ACTIVE_NO_GO`).
2. **Saturation & Coupling as Endogenous Calibration References (`AP-T-04`–`AP-T-12`)**:
   - **Saturation Break-In**: Intentionally driving one channel onto the known plateau $S$ creates an internal reference $g S + b$ that breaks the $(k, g)$ scaling symmetry.
   - **Coupled Attenuator ($F_{\min} > 0$, Large Bias $B$)**: Even without a zero-force anchor ($p_{\min} > 0$), cross-channel elastic coupling $K(c)$ provides a simultaneous linear-vs-saturated differential within a single press, eliminating $(g, b)$ in $T = 2$ steps.
3. **Zero-False-Safety Exact Certification (`AP-T-09`–`AP-T-10-rev`)**: Floating-point LP/MILP (`q_i = g / k_i` reparameterization) only *proposes* candidate bounds and collision witnesses; every `SEPARATED` / `COLLISION` verdict is independently adjudicated by a pure Python stdlib `fractions.Fraction` verifier using Neumaier-Shcherbina dual certificates on the original nonlinear model.

---

## 2. Main Figures & Tables -> Frozen Data Source Mapping

| Paper Element | Description | Exact Frozen Source Path |
| :--- | :--- | :--- |
| **Fig. 1 / Phase Map** | 90-point $(c, F_{\max})$ phase diagram (`ACTIVE_NO_GO` -> `SEPARATED_T2` transition) | `runs/exp09_phase_map_and_ablation/phase_map_c_vs_Fmax.csv` |
| **Fig. 2 / Pareto Front** | $(c, S, \pi)$ Co-Design Pareto front under $p_{\min} > 0$ ($\sum F_t$ vs $k_1$ width) | `runs/exp12_pmin_codesign_pareto/pareto_c_S_energy.csv` |
| **Fig. 3 / FEM Hold-Out** | 20 Fit / 60 Unseen Hold-Out (100% cov, 95.13% LCB) / 20 OOD (40% cov, 7/20 empty) | `runs/exp11_independent_fem_holdout/receipt.json` |
| **Table 1 / Baselines & Fair WCD** | `random_uniform`, `bayesian_eig_bald`, `wcd_outer_t`, `wcd_reparam_milp`, `ceg_reparam_milp` on $N=4$ & 2D FEM (Policy vs Solver Gain) | `runs/exp08_strong_baselines_comparison/receipt.json` & `runs/exp10_cert_completeness_and_fair_wcd/receipt.json` |
| **Table 2 / Component Ablation** | Tier-0 pruning, $q=g/k$ MILP vs `outer-t`, force-dependent `rho_i(p_t)` vs global/uninflated | `runs/exp09_phase_map_and_ablation/ablation_summary.csv` & `runs/exp07_force_dependent_fem_envelope/receipt.json` |
| **Table 3 / Scaling & Soft-Sat** | $N \in \{8, 16, 32\}$ sparse scaling + `soft_rational` 3.07x width contraction | `runs/exp13_high_dim_and_soft_sat/receipt.json` |
| **Completeness & Theory Alignment** | Stage 1 exact alignment (`0` dev) & P0 MILP completeness audits | `runs/exp02_tier0_exact_alignment/receipt.json` & `runs/exp10_cert_completeness_and_fair_wcd/receipt.json` |

---

## 3. Strict Anti-Hallucination Guardrails (MUST OBEY)

1. **No Physical Hardware Experiments**: This repository contains **zero physical hardware experiments**. All evaluations are exact-rational mathematical certifications (`exp01`–`exp05`, `exp08`–`exp10`, `exp12`–`exp13`) and independent 2D plane-stress `scikit-fem` continuum simulations (`exp06`–`exp08`, `exp10`–`exp11`). Never claim physical robot or hardware sensor trials.
2. **Three-Level Epistemic Separation**:
   - **Level 1 (Nominal Mathematical Certification)**: Exact `Fraction` guarantees hold *within* the nominal piecewise-linear/rational model assuming the mismatch bound $\rho_i(p_t)$ is satisfied.
   - **Level 2 (Independent Hold-Out Empirical Coverage)**: On 60 unseen 2D FEM inclusions (`exp11`), empirical coverage is **60/60 (100.0%)** with one-sided **95% Clopper-Pearson lower confidence bound = 95.13%** (0/60 empty, 21/60 `SEPARATED`). Do not misrepresent finite-sample statistical coverage as an unconditional PDE theorem.
   - **Level 3 (OOD Failure Boundary)**: On 20 extreme OOD FEM specimens (`exp11`), coverage drops to **8/20 (40.0%, 95% LCB = 21.71%)** with **7/20 empty-set abstentions**. Always report this boundary honestly.
3. **High-Dimensional Scaling Condition (`exp13`)**: The sub-50ms scaling at $N = 8, 16, 32$ (`0.024s`, `0.022s`, `0.046s`, 15 calls) relies on **local banded coupling ($w=1$) + localized probing**, where unloaded distant channels deterministically prune to `Z` mode. Dense simultaneous saturation across all $N$ channels without subgraph decomposition causes exponential mode growth.
4. **Zero-Tolerance Numerical Claims**: All reported numbers must match `handoff/03_EXPERIMENTS_EVIDENCE.md` and `runs/*/receipt.json` verbatim.
