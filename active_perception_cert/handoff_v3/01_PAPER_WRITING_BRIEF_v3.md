# Paper Writing Brief — AP-v3.0 (`ap-v3.0`)

## 1. Core Scientific Narrative (v3.0 Upgrade)

**Title Direction**: *Physical Identifiability Limits and Symmetry-Breaking Mechanisms in Embodied Active Tactile Perception*

In embodied tactile/force perception, an agent must certify physical parameters (local compliance/stiffness $x = (k_1, \dots, k_N)$) under **unknown static transducer drift** $(g, b)$, **unknown or bounded saturation threshold** $S \in [S_{\min}, S_{\max}]$, **mechanical coupling** $K(c)$ / Maxwell–Betti reciprocal stiffness $A(x, c) = \operatorname{diag}(x) + L(c)$, and **bounded observation noise + model mismatch**.

Unlike classical Active Fault Detection (AFD), Set-Membership Optimal Experiment Design (OED), and Structural Identifiability:
- **AFD / Multi-Model Discrimination** (*Automatica 2014/2020/2026*): discriminates finitely many pre-specified linear/affine fault hypotheses; AP certifies a **continuous** nonlinear compliance field $x \in [k_{\min}, k_{\max}]^N$ under **bilinear gauge symmetries** $(x, g, S, b) \mapsto (\lambda x, \lambda g, S/\lambda, b)$ (`V3-T1`).
- **Set-Membership OED**: selects inputs to shrink an uncertainty set using heuristic/approximate outer approximations; AP pairs **counterexample-guided exploration (`CEG-v3`)** with **Proof-Carrying B&B DAGs** independently verified in pure standard-library `fractions.Fraction`, plus exact finite-horizon **Minimax DP** (`R_T^UB`, `R_T^LB`, `Gap_T`) (`V3-T5`).
- **Structural Identifiability** (*PLOS Comp Biol 2021*): analyzes generic algebraic rank in the noiseless limit; AP characterizes **finite-sample, bounded-noise, pre-load ($p_{\min} > 0$) and unilateral-contact ($p \ge 0$) identifiability phase transitions** (`V3-T2`, `V3-T3`, `V3-T4`, `V3-T6`).

### Logical Spine (`V3-T1` $\to$ `V3-T6` & `V3-L1`/`V3-L2`)
1. **`V3-T1` (Extended Gauge & Minimum Physical Reference)**: Without a known physical saturation reference $S$ (or when $S_{\max}/S_{\min} \to \infty$), $(x, g, S, b) \mapsto (\lambda x, \lambda g, S/\lambda, b)$ yields an exact `ACTIVE_NO_GO` lower bound (`exp14`).
2. **`V3-T2` & `V3-T4` (Mode Identification & Smooth Soft Saturation)**: Without an oracle saturation-mode prior, certification requires mode-confirmation cost; smooth `soft_rational` curvature breaks scale symmetry via 3-load closed-form ratios (`exp13r`, `exp15`).
3. **`V3-T3` & `V3-T6` (Actuator Coupling Propagation & Reciprocal Force vs Displacement Control)**: Under $p_{\min} > 0$, mechanical coupling $c > 0$ breaks $c=0$ single-actuator underdetermination (`H(c)` $4\times 4$ sensitivity, `exp16`); on reciprocal networks $A(x,c)$, displacement control without total reaction force is `ACTIVE_NO_GO`, whereas force/unilateral-mixed control achieves certification (`exp19`), and true elastic work $E_{\text{mech}}$ exhibits `36/63` rank reversals against $\sum F_t$ (`exp22`).
4. **`V3-T5` (Closed-Loop Minimax DP & `Gap_T`)**: `exact_minimax_dp` and `ceg_v3` (robust separation modulus + counterexample pool) strictly dominate open-loop/heuristic baselines (`exp17`), while `V3-T5.3②` pins single-taxel optimal force trade-offs.
5. **`V3-L1` & `V3-L2` (Correlated Residual Envelopes, 3D Hyperelastic FEM & Real BioTac Replay)**: Rank-1 correlated residual envelopes cut false `AMBIGUOUS_NOW` from `60%` to `0%` (`exp19`); 3D Neo-Hookean FEM (`exp20`) and real `BioTac_slide_20_50` logs (`exp21`) test out-of-model boundaries honestly.

---

## 2. Strict Anti-Hallucination Red Lines (Mandatory for AI & Co-Authors)

1. **Terminology**: Always use **`model-conditional soundness guarantee`** (never claim unconditional "Zero False Safety"). Every `Fraction` certificate is conditional on the assumed noise/mismatch/static-drift model.
2. **No Custom Physical Hardware Trials**: We conducted **zero** custom hardware experiments.
   - `exp20` uses a self-built **3D Q1 hexahedral Neo-Hookean FEM + penalty unilateral contact** solver (`scikit-fem` `MeshHex`), **not** FEBio, FEniCSx, or SOFA.
   - `exp21` uses an offline public subset of `dexrob/BioTac_slide_20_50` (`mat1`–`mat4` trial 10, 12 CSVs, `862,730` bytes). Those CSVs **lack ground-truth Young's modulus [Pa] and hardware saturation $S$**, use a normalized empirical secant stiffness proxy `k_est_norm`, and represent **offline counterfactual replay** (not closed-loop active control on hardware).
3. **Honest Reporting of Failures, Timeouts & Conservative Bounds**:
   - `exp18` (tight budget `timeout=1.5s, max_nodes=256`): `42/90` configurations are honestly `UNRESOLVED`; at `N=32` under relaxed budget (`10.0s, 2048` nodes), the hard case is `AMBIGUOUS_NOW` (not `POSTERIOR_CERTIFIED`).
   - `exp20`: Report exact `n_certified`, `n_false_cert`, `FalseCertRate = n_false_cert / n_certified` (or `N/A (0 certified)` if `n_certified == 0`), exact Clopper-Pearson 95% LCB/UCB, and unrejected misses (`HoldOut_25` and `OOD_10`).
   - `exp21`: Explicitly report `mat4` triggering `MODEL_INCONSISTENT` under raw `(g=1, b=0)` due to viscoelastic/sliding tangential hysteresis.
4. **Proven vs Conjectured Separation**:
   - `[PROVEN]` (`[已证]`): `AP-T-01`–`AP-T-13`, `V3-T1`–`V3-T6`, `V3-L1`–`V3-L2` (exact `Fraction` regressions in `v3_reg_p0`, `exp14`–`exp19`, `exp22`).
   - `[CONJECTURED / EMPIRICAL]` (`[待证猜想]`): Generalization of `CEG-v3` sample complexity bounds to arbitrary dense $N > 32$ 3D hyperelastic continua and unmodeled viscoelastic/plastic materials.
