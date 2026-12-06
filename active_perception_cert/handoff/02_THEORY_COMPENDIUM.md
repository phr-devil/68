# AP-v2.0 Theory Compendium (`02_THEORY_COMPENDIUM.md`)

> **Version**: `v2.0-final` (Consolidated & Errata-Resolved: incorporates `AP-T-01` through `AP-T-13`, `AP-T-08-rev`, `AP-T-10-rev`, `Corollary AP-T-10.1`, `ERRATUM-RANK-OT`, and `ERRATUM-G1-STEP2`).

---

## 1. Global Unified Notation & Four-State Verdict Semantics

### 1.1 Symbols

| Symbol | Domain / Definition |
| :--- | :--- |
| $x = (k_1, \dots, k_N)$ | Unknown regional stiffness state, $k_i \in [k_{\min}, k_{\max}] \subset (0, \infty)$ |
| $s = (s_1, \dots, s_N)$ | Compliance coordinates, $s_i = 1 / k_i \in [1/k_{\max}, 1/k_{\min}]$ |
| $g, b$ | Unknown static shared gain $g \in [g_{\min}, g_{\max}] \subset (0, \infty)$ and bias $b \in [-B, B]$ |
| $t, \beta$ | Inverse-gain & scaled-bias coordinates: $t = 1/g \in [1/g_{\max}, 1/g_{\min}]$, $\beta = b/g = b t \in [-Bt, Bt]$ |
| $q = (q_1, \dots, q_N)$ | Reparameterized compliance-gain variables: $q_i = g / k_i = g s_i \in [g/k_{\max}, g/k_{\min}]$ |
| $K \in \mathbb{R}_{\ge 0}^{N \times N}$ | Known mechanical coupling kernel; for 2-taxel symmetric arrays $K(c) = \begin{pmatrix} 1-c & c \\ c & 1-c \end{pmatrix}$ ($0 \le c < 1/2$); row-sum bound $\bar{\kappa} = \max_i \sum_j K_{ij}$ |
| $u_t = p_t = (p_{t,1}, \dots, p_{t,N})$ | Pressing force action at step $t$, $p_{t,i} \in [p_{\min}, p_{\max}]$ ($p_{\min} \ge 0$); in 2-taxel $(F_t, \alpha_t)$ parameterization, $p_{t,1} = \alpha_t F_t,\; p_{t,2} = (1-\alpha_t) F_t$ |
| $S > 0$ | Known sensor upper saturation threshold (hard clip $\phi_S(z) = \operatorname{clip}(z, 0, S)$ or smooth `soft_rational` $\phi_S(z) = \frac{Sz}{S+z}$) |
| $\delta \ge 0$ | Uniform $\ell_\infty$ sensor measurement noise bound: $\|e_t\|_\infty \le \delta$ |
| $\rho_i(p_t) \ge 0$ | Signal-space model-mismatch envelope (e.g., continuum FEM vs nominal $K$): $\rho_i(p_t) = \gamma_0 + \gamma_{\text{diag}} p_{t,i} + \gamma_{\text{cross}} \sum_{j \ne i} p_{t,j}$ |
| $\eta_t(g)$ | Total observation-space tolerance at gain $g$: $\eta_{t,i}(g) = \delta + g \rho_i(p_t)$ |
| $\tau > 0$ | Half task-separation threshold: dangerous collision occurs iff $\|k_1 - k_1'\| > 2\tau$ (or $d_{\text{task}}(x, x') > 2\tau$); exact equality $== 2\tau$ is safe |
| $\pi$ | Active exploration policy mapping observation history $H_{t-1}$ to next action $u_t$ |

### 1.2 Four-State Verdict Semantics

| Verdict | Mathematical Meaning |
| :--- | :--- |
| `SEPARATED` | Exact `Fraction` dual proof certifies that every indistinguishable pair in the feasible set satisfies $d_{\text{task}}(x, x') \le 2\tau$. |
| `COLLISION` | An exact `Fraction` witness pair $(x, g, b), (x', g', b')$ is verified indistinguishable across all observations/actions with $d_{\text{task}}(x, x') > 2\tau$. |
| `INCONSISTENT` | Exact `Fraction` Farkas/interval proof certifies the feasible parameter set consistent with the model, noise, and mismatch bounds is empty. |
| `NOT_APPLICABLE` | Analytic Tier-0 baseline preconditions are not met or bounds are non-decisive (e.g., `GAIN_BOUNDED_BY_DUAL_ANCHOR`); defers cleanly to exact LP/MILP certification without false safety. |

---

## 2. Unified Physical Observation Model & Three-Tier Policy Hierarchy

For hidden world $w = (x, g, b) \in [k_{\min}, k_{\max}]^N \times [g_{\min}, g_{\max}] \times [-B, B]$ and action $u_t = p_t \in [p_{\min}, p_{\max}]^N$:

$$d_i(x, u_t) = \frac{p_{t,i}}{k_i} = p_{t,i} s_i, \qquad q^{\text{pre}}_t(x, u_t) = K d(x, u_t),$$
$$y_t = g \cdot \phi_S\big(q^{\text{pre}}_t(x, u_t)\big) + b \mathbf{1} + e_t + r_t, \qquad |e_{t,i}| \le \delta,\; |r_{t,i}| \le g \rho_i(p_t).$$

Policies are ordered by information structure $\Pi_{\text{fix}} \subset \Pi_{\text{OL}} \subset \Pi_{\text{CL}}$:
- **Static / Fixed ($\Pi_{\text{fix}}$)**: Single pre-specified action $u_0$.
- **Open-Loop ($\Pi_{\text{OL}}$)**: Fixed sequence $(u_1, \dots, u_T)$ independent of measurements.
- **Closed-Loop Adaptive ($\Pi_{\text{CL}}$)**: Sequential policy $u_t = \pi(H_{t-1})$ conditioning on observed history $H_{t-1} = \{(u_m, y_m)\}_{m=1}^{t-1}$.

---

## 3. Complete v2.0 Theorem Compendium (`AP-T-01` – `AP-T-13`)

### Stage 1: Known-Calibration 2-Taxel Hard-Saturation Analysis (`AP-T-01`, `AP-T-02`)

- **`AP-T-01` (Static Full-Saturation Deadlock & Plateau Projection)**: Under symmetric press $u_0 = (F_0, 1/2)$ with $d_{\text{task}} = |k_1 - k_1'|$, full-channel saturation traps a dangerous ambiguity ($k_{\text{sat}} > k_{\min} + 2\tau$) whenever $F_0 > F_0^{\text{crit}}$, where:
  $$F_0^{\text{crit}} = \frac{2S}{\frac{1-c}{k_{\min} + 2\tau} + \frac{c}{k_{\min}}}, \qquad s_{1,\text{sat}}^{\min} = \max\!\left(\frac{1}{k_{\max}},\, \frac{2S/F_0 - c/k_{\min}}{1-c}\right), \quad k_{\text{sat}} = \frac{1}{s_{1,\text{sat}}^{\min}}.$$
- **`AP-T-02` (Main-Channel Break-In Window & Active No-Go)**: On the plateau $\mathcal{S}_{\text{sat}}(u_0)$, a single main-channel action $u_1 = (F_1, 1)$ certifies `SEPARATED` iff $F_1 \in [F_1^{\text{low}}, F_1^{\text{high}}] \cap [F_{\min}, F_{\max}]$ with:
  $$F_1^{\text{low}} = \frac{\delta k_{\text{sat}}(k_{\text{sat}} - 2\tau)}{(1-c)\tau}, \qquad F_1^{\text{high}} = \frac{(S - 2\delta)(k_{\min} + 2\tau)}{1-c}.$$
  Conversely, if $F_{\min} > F_2^{\text{sat}} := \frac{(S - 2\delta)(k_{\min} + 2\tau)}{c}$ ($c > 0$) and $[F_1^{\text{low}}, F_1^{\text{high}}] \cap [F_{\min}, F_{\max}] = \emptyset$, no admissible action breaks the deadlock (`ACTIVE_NO_GO`).

### Stage 2: Unknown Static Drift & Scale-Invariance Breaking (`AP-T-03` – `AP-T-07`)

- **`AP-T-03` (Linear-Regime Scale-Invariance Blind Spot)**: Let $P_{\text{sat}}^{\min} = \frac{S k_{\min}}{\bar{\kappa}}$. If $p_{\max} < P_{\text{sat}}^{\min}$, then $q^{\text{pre}}_t \le S$ for all worlds and actions; the scaling map $(x, g, b) \mapsto (\lambda x, \lambda g, b)$ preserves all observations identically whenever $\lambda \in [k_{\min}/k_i, k_{\max}/k_i] \cap [g_{\min}/g, g_{\max}/g]$, inducing an unbreakable `ACTIVE_NO_GO` whenever $k_{\min} \frac{g_{\max}}{g_{\min}} > k_{\min} + 2\tau$ (or any witness pair with $\lambda k_1 - k_1 > 2\tau$).
- **`AP-T-04` (Dual-Anchor Gain Enclosure)**: A zero-force anchor $y_{\text{zero}}$ ($v=0$) and a full-saturation anchor $y_{\text{sat}}$ ($v=S$) enclose $g \in [\max(g_{\min}, \frac{\Delta y - 2\delta}{S}),\, \min(g_{\max}, \frac{\Delta y + 2\delta}{S})]$ ($\Delta y = y_{\text{sat}} - y_{\text{zero}}$). This yields `NOT_APPLICABLE` (`GAIN_BOUNDED_BY_DUAL_ANCHOR`)—never `SEPARATED` directly—and requires subsequent linear-regime probing for stiffness certification.
- **`AP-T-05` (Coupled-Attenuator Single-Press Self-Calibration, $F_{\min} > 0$)**: When $p_{\min} \ge 0$ and $B > \frac{S}{2}(g_{\max} - g_{\min})$, driving channel 1 into saturation ($v_1 = S$) while coupled channel 2 remains linear ($v_2 = c p_{1}/k_1 < S$) yields an intra-step differential $y_1 - y_2 = g(S - c p_1 s_1) + (e_1 - e_2)$ independent of $b$, breaking $(g, b)$ without a zero-force anchor in $T \le 2$ steps.
- **`AP-T-06` (`LESSON-AP-02` Outer-$t$ Exact $\beta$-Coupling)**: Independent per-step elimination of $\beta = b/g$ via division by $(y_a - y_b)$ is ill-posed near $y_a \approx y_b$ and loses the pointwise coupling $\beta \in [-Bt, Bt]$. Exact outer 1D splitting over $t = 1/g$ with joint $\beta \in [-Bt, Bt]$ intersection preserves soundness across all saturation modes.
- **`AP-T-07` ($q_i = g/k_i$ Exact Piecewise-Linear Reparameterization)**: Substituting $q_i = g/k_i > 0$ transforms $y_t = g \operatorname{clip}(K(p_t/k), 0, S) + b\mathbf{1} + e_t$ into $y_t = \operatorname{clip}(K(p_t \odot q), 0, gS) + b\mathbf{1} + e_t$ with purely linear box bounds $g/k_{\max} \le q_i \le g/k_{\min}$, eliminating outer-$t$ grids.

### Stage 3–6: Observability Rank, Exact Verification & Continuum Robustness (`AP-T-08-rev` – `AP-T-11`)

- **`AP-T-08-rev` & `ERRATUM-RANK-OT` (Active Observability Matrix $\mathcal{O}_T$ Full-Rank Condition)**: Even when $K$ is rank-deficient, a $T$-step sequence of active linear-regime actions certifies full-field identifiability iff the stacked Jacobian/observation matrix $\mathcal{O}_T$ has full column rank over the active (non-saturated) channels (`ERRATUM-G1-STEP2`: 2-step excitation suffices when active channels span $\mathbb{R}^N$).
- **`AP-T-09` (Zero-False-Safety Dual-Certificate Completeness)**: Any `SEPARATED` verdict from the MILP/LP proposer is valid iff every unpruned saturation mode in `enumerate_drift_sat_modes` satisfies a pure-`Fraction` Neumaier-Shcherbina dual upper bound $k_{1,U} - k_{1,L} \le 2\tau$ (or Farkas infeasibility $U(\lambda) < 0$).
- **`AP-T-10-rev` & `Corollary AP-T-10.1` (Heterogeneous-Gain Mismatch & Force-Dependent Envelope)**: Under force-dependent continuum mismatch $|r_{t,i}| \le g \rho_i(p_t)$ with $\rho_i(p_t) = \gamma_0 + \gamma_{\text{diag}} p_{t,i} + \gamma_{\text{cross}} \sum_{j \ne i} p_{t,j}$, all constraints remain linear in $(q, g, b)$, and two worlds $(x, g, b), (x', g', b')$ are indistinguishable at step $t$ iff $|y_{t,i}(w) - y_{t,i}(w')| \le \eta_{t,i}(g) + \eta_{t,i}(g') = 2\delta + (g + g') \rho_i(p_t)$.
- **`AP-T-11` (Preload $p_{\min} > 0$ Coupling Necessity)**: Under uniform preload $p_{t,i} \ge p_{\min} > 0$, an uncoupled array ($c = 0$) can suffer exact observational collisions between distinct $(x, g, b)$ and $(x', g', b')$ even with large saturation presses, whereas non-zero coupling ($c^* > 0$) breaks the degeneracy.

### Stage 7: Co-Design Pareto & Smooth Soft Saturation (`AP-T-12`, `AP-T-13`)

- **`AP-T-12` ($(c, S, \pi)$ Co-Design Pareto Trade-Off)**: Under $p_{t,i} \ge p_{\min} > 0$ and bounded noise $\delta > 0$, lowering $S$ reduces the minimum saturation-breaking force $P_{\text{sat}}^{\min} = S k_{\min}/\bar{\kappa}$ (reducing total exploration energy $\sum_t \|p_t\|_1$) at the cost of compressing the linear dynamic range and widening the achievable $k_1$ interval; conversely, moderate non-zero coupling $c^* \in (0, 1/2)$ breaks preload degeneracies (`AP-T-11`) and tightens $k_1$ width, forming a non-dominated Pareto front in $(\sum F_t,\, \text{width}(k_1))$.
- **`AP-T-13` (Smooth `soft_rational` Curvature & Weak-Heterogeneity Bound)**: For $\phi_S(z) = \frac{Sz}{S+z}$, strict concavity ($\phi_S''(z) = \frac{-2S^2}{(S+z)^3} < 0$) breaks $(k, g) \mapsto (\lambda k, \lambda g)$ scaling symmetry under variable-load pressing ($p_{\text{hi}}, p_{\text{lo}}$) without a hard-clipping corner; exact rational tangent+secant outer envelopes preserve pure-`Fraction` soundness. Under weak per-channel drift heterogeneity $|g_i - g| \le \Delta_g,\; |b_i - b| \le \Delta_b$, intra-step differential elimination incurs at most an additive tolerance increment $\Delta_g S + 2\Delta_b$ per channel pair.

---

## 4. Curated Exact-Rational Benchmark Examples

1. **Case A (Breakable Static Deadlock, `exp02`)**: $k \in [1, 5]^2, c = 1/5, S = 1, \delta = 1/20, 2\tau = 1, F \in [1, 5], u_0 = (5, 1/2) \implies F_0^{\text{crit}} = 10/3,\; k_{\text{sat}} = 4,\; u_1^* = (3/2, 1)$ certifies `SEPARATED` with `exact_max_dual_bound = 1`.
2. **Case B (Active No-Go, `exp02`)**: Same physics with $F \in [10, 12], u_0 = (10, 1/2) \implies F_2^{\text{sat}} = 9 < 10$; witness $(1,1)$ vs $(21/10, 1)$ is unbreakable across $[10,12]\times[0,1]$.
3. **Case H1 (Preload $p_{\min} = 1/5$ Counterexample, `exp12`)**: $k \in [2/5, 4]^2, g \in [1, 2], B = 1, S = 1, p_0 = (4, 1/5), p_1 = (1, 1/5)$. At $c = 0$, $w_A = (2, 2/5, 3/2, 0)$ and $w_B = (4, 4/5, 1, 1/2)$ produce identical $(3/2, 3/4)$ and $(3/4, 3/4)$ (`COLLISION`, gap $=2$); at $c^* = 1/5$, $y_A(p_0) = (3/2, 6/5) \ne (27/20, 9/10) = y_B(p_0)$ (`SEPARATED`, $k_1 \in [2, 2]$).
4. **Case H2 ($K$ Rank-Deficient, $\mathcal{O}_2$ Full-Rank)**: When $c = 1/2$ makes $K$ rank-1, sequential distinct-channel loading $(p_1, 0)$ and $(0, p_2)$ yields a full-rank stacked observation operator $\mathcal{O}_2$.
5. **Case G1 ($N=4$ Full-Field Identification, `exp05`/`exp08`/`exp10`)**: Tridiagonal $w=1$ array ($c=1/5$), $k \in [1,6]^4, g \in [1,3], B=2, \delta=1/50$ achieves `100%` `SEPARATED` (`mean_w = 0.1741` in `1.00` step via `ceg_reparam_milp`).

---

## 5. Explicit Scope & Negative-Result Boundaries (Limitations)

1. **Super-Critical Model Mismatch (OOD)**: If unmodeled continuum/nonlinear effects exceed $\rho_i(p_t)$ (as in `exp11` 20 extreme OOD specimens: 40% coverage, 7/20 empty sets), the nominal feasible set can become empty or mis-centered.
2. **Non-Static / Time-Varying Drift**: All Stage 2–7 guarantees assume $(g, b)$ are constant across the $T$-step exploration episode; step-jump or rapid thermal drift requires resetting the history window.
3. **Strong Channel-Specific Drift Heterogeneity**: Large $\Delta_g, \Delta_b$ between channels invalidates shared-$(g, b)$ cancellation and degrades differential bounds by $\Delta_g S + 2\Delta_b$.
4. **High-Dimensional Dense Saturation**: While $N=32$ sparse banded arrays with localized probing solve in `0.046s` (`exp13`), simultaneously driving all $N$ channels into ambiguous saturation without subgraph decomposition incurs exponential mode growth.
