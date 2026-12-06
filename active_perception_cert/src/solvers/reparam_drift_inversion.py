"""Stage 2.6 Reparameterized Piecewise-Linear MILP Solver (q_i = g / k_i).

Mathematical reparameterization:
    Let q_i = g / k_i > 0. Because g > 0, the bilinear drift observation model
        y_t = g * clip(K @ (p_t / k), 0, S) + b*1 + e_t
    transforms EXACTLY into the piecewise-linear model in (q_1..q_N, g, b):
        y_t = clip(K @ (p_t * q), 0, g*S) + b*1 + e_t
    with purely linear stiffness box inequalities:
        g / k_max <= q_i <= g / k_min.

Solver & Verification Pipeline (Zero False Safety):
1. Builds a single joint MILP (``scipy.optimize.milp``) with binary variables ONLY
   for genuinely ambiguous (step, channel) saturation slots (zero outer t-grid).
2. Runs Dinkelbach fractional MILP iterations (typically 2-4 MILP calls) to find
   global extremal bounds [k1_min, k1_max] and extremal primal feasible worlds.
3. Generates exact Neumaier-Shcherbina rational dual proofs per saturation mode
   and submits them to the pure-stdlib verifier ``verify_reparam_drift_k1_enclosure``.
4. If width > 2*tau, independently verifies the extremal dual-world collision
   witness on the original nonlinear model via ``verify_drift_collision_witness``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from src.models import (
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.verify import (
    CertStatus,
    DriftCollisionWitness,
    ReparamModeProof,
    VerificationReport,
    build_reparam_drift_mode_system_exact,
    enumerate_drift_sat_modes,
    evaluate_neumaier_dual_bound_exact,
    verify_drift_collision_witness,
    verify_reparam_drift_k1_enclosure,
)

from .seq_drift_inversion import _world_satisfies_history_exact
from .set_inversion import (
    LPStats,
    _extract_nonneg_dual,
    _solve_phase1_feasibility,
    _system_to_numpy,
)


@dataclass
class ReparamSolverStats:
    """Counters tracking both MILP and LP invocations."""

    milp_calls: int = 0
    lp_calls: int = 0

    @property
    def total_calls(self) -> int:
        return self.milp_calls + self.lp_calls


@dataclass(frozen=True)
class ReparamDriftInversionResult:
    """Verified outcome of q_i = g / k_i reparameterized MILP drift inversion."""

    report: VerificationReport
    k1_interval: tuple[Fraction, Fraction] | None
    collision_witness: DriftCollisionWitness | None
    milp_calls: int
    lp_calls: int
    num_binary_vars: int
    num_sat_modes: int

    @property
    def status(self) -> CertStatus:
        return self.report.status

    @property
    def total_solver_calls(self) -> int:
        return self.milp_calls + self.lp_calls

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "report": self.report.to_dict(),
            "k1_interval": (
                [str(self.k1_interval[0]), str(self.k1_interval[1])]
                if self.k1_interval is not None
                else None
            ),
            "k1_interval_float": (
                [float(self.k1_interval[0]), float(self.k1_interval[1])]
                if self.k1_interval is not None
                else None
            ),
            "k1_width": (
                str(self.k1_interval[1] - self.k1_interval[0])
                if self.k1_interval is not None
                else None
            ),
            "k1_width_float": (
                float(self.k1_interval[1] - self.k1_interval[0])
                if self.k1_interval is not None
                else None
            ),
            "collision_witness": (
                self.collision_witness.to_dict()
                if self.collision_witness is not None
                else None
            ),
            "milp_calls": self.milp_calls,
            "lp_calls": self.lp_calls,
            "total_solver_calls": self.total_solver_calls,
            "num_binary_vars": self.num_binary_vars,
            "num_sat_modes": self.num_sat_modes,
        }


def _build_joint_milp_constraints(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
) -> tuple[np.ndarray, np.ndarray, Bounds, np.ndarray, int]:
    """Build joint MILP A_ub x <= b_ub in variables:
        [q_1..q_N, g, b, (w_k, z_k for each ambiguous slot k)].

    Returns (A_ub, b_ub, bounds, integrality, num_binary_vars).
    """
    n = model.dim
    s_min_c = float(model.s_min_compliance)
    s_max_c = float(model.s_max_compliance)
    g_min = float(model.g_min)
    g_max = float(model.g_max)
    b_max = float(model.bias_bound)
    s_sat = float(model.s_max)
    delta = float(model.delta_noise)

    # First pass: classify each (obs, ch) slot in exact Fraction (avoids float boundary false binaries)
    slot_specs: list[tuple[str, DriftObservation, int, list[float], float]] = []
    ambig_count = 0
    for obs in history:
        for ch in range(n):
            a_row_frac = [model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n)]
            q_min_f = sum((v * model.s_min_compliance for v in a_row_frac), Fraction(0))
            q_max_f = sum((v * model.s_max_compliance for v in a_row_frac), Fraction(0))
            a_row = [float(v) for v in a_row_frac]
            q_max_scaled = float(q_max_f)
            if q_max_f == Fraction(0):
                slot_specs.append(("Z", obs, ch, a_row, 0.0))
            elif q_min_f >= model.s_max:
                slot_specs.append(("S", obs, ch, a_row, q_max_scaled))
            elif q_max_f <= model.s_max:
                slot_specs.append(("L", obs, ch, a_row, q_max_scaled))
            else:
                slot_specs.append(("A", obs, ch, a_row, q_max_scaled))
                ambig_count += 1

    base_dim = n + 2  # q_1..q_N, g, b
    total_dim = base_dim + 2 * ambig_count  # each ambiguous slot adds (w_k, z_k)

    lb = [g_min * s_min_c] * n + [g_min, -b_max]
    ub = [g_max * s_max_c] * n + [g_max, b_max]
    integrality = [0] * base_dim

    for _ in range(ambig_count):
        lb.extend([0.0, 0.0])
        ub.extend([g_max * s_sat, 1.0])
        integrality.extend([0, 1])

    rows: list[list[float]] = []
    rhs: list[float] = []

    def add_row(coeffs: dict[int, float], bound: float) -> None:
        r = [0.0] * total_dim
        for idx, val in coeffs.items():
            r[idx] = val
        rows.append(r)
        rhs.append(bound)

    # Stiffness box: g / k_max <= q_i <= g / k_min
    for i in range(n):
        add_row({i: 1.0, n: -s_max_c}, 0.0)
        add_row({i: -1.0, n: s_min_c}, 0.0)

    ambig_idx = 0
    for kind, obs, ch, a_row, q_max_scaled in slot_specs:
        y_lo = float(obs.y[ch]) - delta
        y_hi = float(obs.y[ch]) + delta
        rho_c = float(obs.rho_for_channel(ch))
        if kind == "Z":
            add_row({n: -rho_c, n + 1: 1.0}, y_hi)
            add_row({n: -rho_c, n + 1: -1.0}, -y_lo)
        elif kind == "S":
            c_ge = {j: -a_row[j] for j in range(n)}
            c_ge[n] = s_sat
            add_row(c_ge, 0.0)
            add_row({n: s_sat - rho_c, n + 1: 1.0}, y_hi)
            add_row({n: -s_sat - rho_c, n + 1: -1.0}, -y_lo)
        elif kind == "L":
            c_le = {j: a_row[j] for j in range(n)}
            c_le[n] = -s_sat
            add_row(c_le, 0.0)
            c_hi = {j: a_row[j] for j in range(n)}
            c_hi[n] = -rho_c
            c_hi[n + 1] = 1.0
            add_row(c_hi, y_hi)
            c_lo = {j: -a_row[j] for j in range(n)}
            c_lo[n] = -rho_c
            c_lo[n + 1] = -1.0
            add_row(c_lo, -y_lo)
        else:
            w_idx = base_dim + 2 * ambig_idx
            z_idx = w_idx + 1
            ambig_idx += 1
            m_hi = max(1.0, g_max * max(q_max_scaled - s_sat, 0.0) + 1.0)
            m_lo = max(1.0, g_max * s_sat + 1.0)

            # v_tilde - g*S <= M_hi * z  (z=0 => linear)
            c1 = {j: a_row[j] for j in range(n)}
            c1[n] = -s_sat
            c1[z_idx] = -m_hi
            add_row(c1, 0.0)

            # g*S - v_tilde <= M_lo * (1 - z)  (z=1 => saturated)
            c2 = {j: -a_row[j] for j in range(n)}
            c2[n] = s_sat
            c2[z_idx] = m_lo
            add_row(c2, m_lo)

            # w <= v_tilde  and  w <= g*S
            c3 = {j: -a_row[j] for j in range(n)}
            c3[w_idx] = 1.0
            add_row(c3, 0.0)
            add_row({w_idx: 1.0, n: -s_sat}, 0.0)

            # w >= v_tilde - M_hi * z
            c4 = {j: a_row[j] for j in range(n)}
            c4[w_idx] = -1.0
            c4[z_idx] = -m_hi
            add_row(c4, 0.0)

            # w >= g*S - M_lo * (1 - z)
            add_row({n: s_sat, w_idx: -1.0, z_idx: m_lo}, m_lo)

            # y_lo - g*rho <= w + b <= y_hi + g*rho
            add_row({w_idx: 1.0, n: -rho_c, n + 1: 1.0}, y_hi)
            add_row({w_idx: -1.0, n: -rho_c, n + 1: -1.0}, -y_lo)

    a_mat = np.array(rows, dtype=np.float64)
    b_vec = np.array(rhs, dtype=np.float64)
    return (a_mat, b_vec, Bounds(lb=np.array(lb), ub=np.array(ub)), np.array(integrality), ambig_count)


def _qgb_to_world(x_vec: np.ndarray, model: DriftArrayModel) -> DriftWorldState | None:
    n = model.dim
    g_val = min(max(Fraction(float(x_vec[n])), model.g_min), model.g_max)
    b_val = min(max(Fraction(float(x_vec[n + 1])), -model.bias_bound), model.bias_bound)
    ks: list[Fraction] = []
    for j in range(n):
        q_val = Fraction(float(x_vec[j]))
        if q_val <= 0:
            return None
        k_val = min(max(g_val / q_val, model.k_min), model.k_max)
        ks.append(k_val)
    return DriftWorldState(stiffnesses=tuple(ks), gain=g_val, bias=b_val)


def _dinkelbach_k1_extremum(
    model: DriftArrayModel,
    a_mat: np.ndarray,
    b_vec: np.ndarray,
    bounds: Bounds,
    integrality: np.ndarray,
    maximize: bool,
    stats: ReparamSolverStats,
    max_iters: int = 8,
) -> tuple[bool, float | None, np.ndarray | None]:
    """Find global max or min of k_1 = g / q_1 via Dinkelbach fractional MILP.

    - maximize=True:  iteratively maximize (g - gamma * q_1)  <=> min (gamma * q_1 - g)
    - maximize=False: iteratively maximize (gamma * q_1 - g)  <=> min (g - gamma * q_1)
    """
    n = model.dim
    total_dim = a_mat.shape[1]
    has_binaries = bool(np.any(integrality > 0))
    constraint = LinearConstraint(a_mat, -np.inf, b_vec) if has_binaries else None
    lp_bounds = list(zip(bounds.lb.tolist(), bounds.ub.tolist())) if not has_binaries else None

    gamma = float(model.k_min if maximize else model.k_max)
    best_x: np.ndarray | None = None

    for _ in range(max_iters):
        c = np.zeros(total_dim, dtype=np.float64)
        if maximize:
            c[0] = gamma
            c[n] = -1.0
        else:
            c[0] = -gamma
            c[n] = 1.0

        if has_binaries:
            stats.milp_calls += 1
            res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraint)
        else:
            stats.lp_calls += 1
            res = linprog(c, A_ub=a_mat, b_ub=b_vec, bounds=lp_bounds, method="highs")
        if not res.success or res.x is None:
            return (False, None, None)

        best_x = res.x
        q1_val = float(res.x[0])
        g_val = float(res.x[n])
        if q1_val <= 0.0:
            break
        new_gamma = g_val / q1_val
        obj_val = -float(res.fun)  # maximized value
        if obj_val <= 1e-11:
            return (True, new_gamma, best_x)
        if abs(new_gamma - gamma) <= 1e-12:
            return (True, new_gamma, best_x)
        gamma = new_gamma

    return (True, gamma, best_x)


def _certify_k1_bounds_on_modes(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    k1_lo_prop: float,
    k1_hi_prop: float,
    stats: ReparamSolverStats,
) -> tuple[VerificationReport, tuple[Fraction, Fraction] | None, list[DriftWorldState]]:
    """Build exact Neumaier-Shcherbina dual proofs on all saturation modes and verify."""
    req_modes = enumerate_drift_sat_modes(model, history)
    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    lp_counter = LPStats()

    # Pre-solve mode feasibility once so infeasible modes are pruned cleanly
    mode_systems = {
        m: build_reparam_drift_mode_system_exact(model, history, m)
        for m in req_modes
    }
    infeas_proofs: dict[tuple[str, ...], object] = {}
    feasible_modes: list[tuple[tuple[str, ...], np.ndarray | None]] = []

    for m in req_modes:
        sys_m = mode_systems[m]
        is_feas, inf_proof, x_feas = _solve_phase1_feasibility(sys_m, lp_counter)
        if not is_feas and inf_proof is not None:
            infeas_proofs[m] = inf_proof
        else:
            feasible_modes.append((m, x_feas))

    stats.lp_calls += lp_counter.lp_calls

    if not feasible_modes:
        proofs = [
            ReparamModeProof(sat_modes=m, infeasibility_proof=infeas_proofs[m])
            for m in req_modes
        ]
        rep, k_int = verify_reparam_drift_k1_enclosure(
            model, history, model.k_min, model.k_max, proofs
        )
        return (rep, k_int, [])

    # Try exact rational snap first, then tiny outward pads to absorb float LP residual
    base_lo = max(model.k_min, Fraction(k1_lo_prop).limit_denominator(10**6))
    base_hi = min(model.k_max, Fraction(k1_hi_prop).limit_denominator(10**6))
    if base_lo > base_hi:
        base_lo = min(base_lo, base_hi)
        base_hi = max(base_lo, base_hi)

    collected_worlds: list[DriftWorldState] = []
    pad_schedule = (Fraction(0), Fraction(1, 10**6), Fraction(1, 10**4), Fraction(1, 10**3))

    last_rep: VerificationReport | None = None
    for pad in pad_schedule:
        cand_lo = max(model.k_min, base_lo - pad)
        cand_hi = min(model.k_max, base_hi + pad)

        obj_lo_f = (cand_lo,) + (zero,) * (n - 1) + (-one, zero)
        obj_hi_f = (-cand_hi,) + (zero,) * (n - 1) + (one, zero)
        c_lo_min = np.array([-float(v) for v in obj_lo_f], dtype=np.float64)
        c_hi_min = np.array([-float(v) for v in obj_hi_f], dtype=np.float64)

        proofs: list[ReparamModeProof] = [
            ReparamModeProof(sat_modes=m, infeasibility_proof=infeas_proofs[m])
            for m in infeas_proofs
        ]

        all_bounds_ok = True
        for m, x_feas in feasible_modes:
            sys_m = mode_systems[m]
            a_ub, b_ub, bounds = _system_to_numpy(sys_m)
            m_rows = len(sys_m.rows)

            stats.lp_calls += 1
            res_lo = linprog(c_lo_min, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            p_lo = (
                _extract_nonneg_dual(res_lo, m_rows, system=sys_m, objective=obj_lo_f)
                if res_lo.success
                else None
            )

            stats.lp_calls += 1
            res_hi = linprog(c_hi_min, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            p_hi = (
                _extract_nonneg_dual(res_hi, m_rows, system=sys_m, objective=obj_hi_f)
                if res_hi.success
                else None
            )

            if pad == Fraction(0):
                for res_c in (res_lo, res_hi):
                    if res_c.success and res_c.x is not None:
                        for eps_pull in (0.0, 1e-12, 1e-9, 1e-6, 1e-4):
                            x_try = (
                                res_c.x
                                if x_feas is None or eps_pull == 0.0
                                else (1.0 - eps_pull) * res_c.x + eps_pull * x_feas
                            )
                            w = _qgb_to_world(x_try, model)
                            if w is not None and _world_satisfies_history_exact(model, history, w):
                                collected_worlds.append(w)
                                break

            if p_lo is None or p_hi is None:
                all_bounds_ok = False
                break

            ok_l, bnd_l, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_lo_f, p_lo)
            ok_u, bnd_u, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_hi_f, p_hi)
            if not ok_l or bnd_l is None or bnd_l > 0 or not ok_u or bnd_u is None or bnd_u > 0:
                all_bounds_ok = False
                break

            proofs.append(
                ReparamModeProof(sat_modes=m, k1_lower_proof=p_lo, k1_upper_proof=p_hi)
            )

        if all_bounds_ok:
            rep, k_int = verify_reparam_drift_k1_enclosure(
                model, history, cand_lo, cand_hi, proofs
            )
            if k_int is not None:
                return (rep, k_int, collected_worlds)
            last_rep = rep

    return (
        last_rep
        if last_rep is not None
        else VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason="Reparam dual enclosure verification did not converge within pad schedule",
        ),
        None,
        collected_worlds,
    )


def reparam_drift_set_inversion(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    stats: ReparamSolverStats | None = None,
) -> ReparamDriftInversionResult:
    """Solve Stage 2 drift set inversion via q_i = g / k_i MILP + exact Fraction verification."""
    local_stats = stats if stats is not None else ReparamSolverStats()
    milp_start = local_stats.milp_calls
    lp_start = local_stats.lp_calls

    req_modes = enumerate_drift_sat_modes(model, history)
    a_mat, b_vec, bounds, integrality, num_bin = _build_joint_milp_constraints(model, history)

    ok_min, k1_min_f, x_min = _dinkelbach_k1_extremum(
        model, a_mat, b_vec, bounds, integrality, maximize=False, stats=local_stats
    )
    ok_max, k1_max_f, x_max = _dinkelbach_k1_extremum(
        model, a_mat, b_vec, bounds, integrality, maximize=True, stats=local_stats
    )

    if not ok_min or not ok_max or k1_min_f is None or k1_max_f is None:
        # Potentially infeasible: verify infeasibility across all modes via exact Fraction
        rep, k_int, _ = _certify_k1_bounds_on_modes(
            model, history, float(model.k_min), float(model.k_max), local_stats
        )
        return ReparamDriftInversionResult(
            report=rep,
            k1_interval=k_int,
            collision_witness=None,
            milp_calls=local_stats.milp_calls - milp_start,
            lp_calls=local_stats.lp_calls - lp_start,
            num_binary_vars=num_bin,
            num_sat_modes=len(req_modes),
        )

    rep, k_int, mode_worlds = _certify_k1_bounds_on_modes(
        model, history, k1_min_f, k1_max_f, local_stats
    )

    if rep.status == CertStatus.SEPARATED:
        return ReparamDriftInversionResult(
            report=rep,
            k1_interval=k_int,
            collision_witness=None,
            milp_calls=local_stats.milp_calls - milp_start,
            lp_calls=local_stats.lp_calls - lp_start,
            num_binary_vars=num_bin,
            num_sat_modes=len(req_modes),
        )

    # Otherwise check extremal primal worlds for an exact Fraction-verified COLLISION
    cand_worlds: list[DriftWorldState] = list(mode_worlds)
    for x_c in (x_min, x_max):
        if x_c is not None:
            w = _qgb_to_world(x_c, model)
            if w is not None and _world_satisfies_history_exact(model, history, w):
                cand_worlds.append(w)

    if len(cand_worlds) >= 2:
        sorted_w = sorted(cand_worlds, key=lambda w: w.stiffnesses[0])
        witness = DriftCollisionWitness(world_a=sorted_w[0], world_b=sorted_w[-1])
        w_rep = verify_drift_collision_witness(model, history, (), witness)
        if w_rep.status == CertStatus.COLLISION:
            return ReparamDriftInversionResult(
                report=w_rep,
                k1_interval=k_int,
                collision_witness=witness,
                milp_calls=local_stats.milp_calls - milp_start,
                lp_calls=local_stats.lp_calls - lp_start,
                num_binary_vars=num_bin,
                num_sat_modes=len(req_modes),
            )

    return ReparamDriftInversionResult(
        report=rep,
        k1_interval=k_int,
        collision_witness=None,
        milp_calls=local_stats.milp_calls - milp_start,
        lp_calls=local_stats.lp_calls - lp_start,
        num_binary_vars=num_bin,
        num_sat_modes=len(req_modes),
    )
