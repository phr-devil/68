"""AP-v3.0 Unknown/Interval Saturation Threshold Linear MILP & Solver (a = gS).

Uses ``scipy.optimize.milp`` / ``linprog`` with explicit timeout protection.
Every final verdict is adjudicated by ``v3_verifier.py`` in pure ``Fraction``;
timeouts or failed dual certificates honestly return ``V3CertStatus.UNRESOLVED``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from src.models import DriftObservation
from src.solvers.set_inversion import (
    LPStats,
    _extract_nonneg_dual,
    _solve_phase1_feasibility,
    _system_to_numpy,
)
from src.verify.certificates import evaluate_neumaier_dual_bound_exact

from .semantics import V3CertStatus, classify_saturation_mode_no_oracle
from .v3_verifier import (
    UnknownSModeProof,
    UnknownSModelSpec,
    UnknownSWorldState,
    V3VerificationReport,
    build_unknown_s_mode_system_exact,
    enumerate_unknown_s_sat_modes,
    verify_unknown_s_collision_witness,
    verify_unknown_s_k1_enclosure,
)


@dataclass
class V3SolverStats:
    milp_calls: int = 0
    lp_calls: int = 0
    timeouts: int = 0

    @property
    def total_calls(self) -> int:
        return self.milp_calls + self.lp_calls


@dataclass(frozen=True)
class UnknownSInversionResult:
    report: V3VerificationReport
    collision_pair: tuple[UnknownSWorldState, UnknownSWorldState] | None
    milp_calls: int
    lp_calls: int
    timed_out: bool
    elapsed_seconds: float

    @property
    def status(self) -> V3CertStatus:
        return self.report.status

    @property
    def k1_interval(self) -> tuple[Fraction, Fraction] | None:
        return self.report.k1_interval

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "report": self.report.to_dict(),
            "milp_calls": self.milp_calls,
            "lp_calls": self.lp_calls,
            "timed_out": self.timed_out,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
        }


def _build_unknown_s_milp(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
) -> tuple[np.ndarray, np.ndarray, Bounds, np.ndarray, int]:
    """Variables: [q_1..q_N, g, a=gS, b, (w_k, z_k for each POSSIBLE_SAT slot)]."""
    n = model.dim
    s_min_c = float(model.s_min_compliance)
    s_max_c = float(model.s_max_compliance)
    g_min, g_max = float(model.g_min), float(model.g_max)
    s_sat_min, s_sat_max = float(model.s_min), float(model.s_max)
    b_max = float(model.bias_bound)
    delta = float(model.delta_noise)

    slot_specs: list[tuple[str, DriftObservation, int, list[float], float]] = []
    ambig_count = 0
    for obs in history:
        for ch in range(n):
            a_row_f = [model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n)]
            q_min_f = sum((v * model.s_min_compliance for v in a_row_f), Fraction(0))
            q_max_f = sum((v * model.s_max_compliance for v in a_row_f), Fraction(0))
            _, modes = classify_saturation_mode_no_oracle(q_min_f, q_max_f, model.s_min, model.s_max)
            a_row = [float(v) for v in a_row_f]
            tag = modes[0] if len(modes) == 1 else "A"
            slot_specs.append((tag, obs, ch, a_row, float(q_max_f)))
            if tag == "A":
                ambig_count += 1

    base_dim = n + 3  # q_1..q_N, g, a, b
    total_dim = base_dim + 2 * ambig_count
    lb = [g_min * s_min_c] * n + [g_min, g_min * s_sat_min, -b_max]
    ub = [g_max * s_max_c] * n + [g_max, g_max * s_sat_max, b_max]
    integrality = [0] * base_dim
    for _ in range(ambig_count):
        lb.extend([0.0, 0.0])
        ub.extend([g_max * s_sat_max, 1.0])
        integrality.extend([0, 1])

    rows: list[list[float]] = []
    rhs: list[float] = []

    def add_row(coeffs: dict[int, float], bound: float) -> None:
        r = [0.0] * total_dim
        for idx, val in coeffs.items():
            r[idx] = val
        rows.append(r)
        rhs.append(bound)

    for i in range(n):
        add_row({i: 1.0, n: -s_max_c}, 0.0)
        add_row({i: -1.0, n: s_min_c}, 0.0)

    # S_min * g <= a <= S_max * g
    add_row({n: -s_sat_max, n + 1: 1.0}, 0.0)
    add_row({n: s_sat_min, n + 1: -1.0}, 0.0)

    ambig_idx = 0
    for kind, obs, ch, a_row, q_max_scaled in slot_specs:
        y_lo = float(obs.y[ch]) - delta
        y_hi = float(obs.y[ch]) + delta
        rho_c = float(obs.rho_for_channel(ch))
        if kind == "Z":
            add_row({n: -rho_c, n + 2: 1.0}, y_hi)
            add_row({n: -rho_c, n + 2: -1.0}, -y_lo)
        elif kind == "S":
            c_ge = {j: -a_row[j] for j in range(n)}
            c_ge[n + 1] = 1.0
            add_row(c_ge, 0.0)
            add_row({n: -rho_c, n + 1: 1.0, n + 2: 1.0}, y_hi)
            add_row({n: -rho_c, n + 1: -1.0, n + 2: -1.0}, -y_lo)
        elif kind == "L":
            c_le = {j: a_row[j] for j in range(n)}
            c_le[n + 1] = -1.0
            add_row(c_le, 0.0)
            c_hi = {j: a_row[j] for j in range(n)}
            c_hi[n] = -rho_c
            c_hi[n + 2] = 1.0
            add_row(c_hi, y_hi)
            c_lo = {j: -a_row[j] for j in range(n)}
            c_lo[n] = -rho_c
            c_lo[n + 2] = -1.0
            add_row(c_lo, -y_lo)
        else:
            w_idx = base_dim + 2 * ambig_idx
            z_idx = w_idx + 1
            ambig_idx += 1
            m_hi = max(1.0, g_max * max(q_max_scaled - s_sat_min, 0.0) + 1.0)
            m_lo = max(1.0, g_max * s_sat_max + 1.0)

            c1 = {j: a_row[j] for j in range(n)}
            c1[n + 1] = -1.0
            c1[z_idx] = -m_hi
            add_row(c1, 0.0)

            c2 = {j: -a_row[j] for j in range(n)}
            c2[n + 1] = 1.0
            c2[z_idx] = m_lo
            add_row(c2, m_lo)

            c3 = {j: -a_row[j] for j in range(n)}
            c3[w_idx] = 1.0
            add_row(c3, 0.0)
            add_row({w_idx: 1.0, n + 1: -1.0}, 0.0)

            c4 = {j: a_row[j] for j in range(n)}
            c4[w_idx] = -1.0
            c4[z_idx] = -m_hi
            add_row(c4, 0.0)

            add_row({n + 1: 1.0, w_idx: -1.0, z_idx: m_lo}, m_lo)
            add_row({w_idx: 1.0, n: -rho_c, n + 2: 1.0}, y_hi)
            add_row({w_idx: -1.0, n: -rho_c, n + 2: -1.0}, -y_lo)

    return (
        np.array(rows, dtype=np.float64),
        np.array(rhs, dtype=np.float64),
        Bounds(lb=np.array(lb), ub=np.array(ub)),
        np.array(integrality),
        ambig_count,
    )


def _qgab_to_world(x_vec: np.ndarray, model: UnknownSModelSpec) -> UnknownSWorldState | None:
    n = model.dim
    g_val = min(max(Fraction(float(x_vec[n])), model.g_min), model.g_max)
    a_val = Fraction(float(x_vec[n + 1]))
    s_val = min(max(a_val / g_val, model.s_min), model.s_max)
    b_val = min(max(Fraction(float(x_vec[n + 2])), -model.bias_bound), model.bias_bound)
    ks: list[Fraction] = []
    for j in range(n):
        q_val = Fraction(float(x_vec[j]))
        if q_val <= 0:
            return None
        ks.append(min(max(g_val / q_val, model.k_min), model.k_max))
    return UnknownSWorldState(stiffnesses=tuple(ks), gain=g_val, s_sat=s_val, bias=b_val)


def _world_satisfies_history(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    w: UnknownSWorldState,
) -> bool:
    if not model.contains_world_exact(w):
        return False
    for obs in history:
        yp = model.forward_exact(w, obs.action)
        for ch in range(model.dim):
            if abs(yp[ch] - obs.y[ch]) > model.delta_noise + w.gain * obs.rho_for_channel(ch):
                return False
    return True


def solve_unknown_s_inversion(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    timeout_seconds: float = 5.0,
    stats: V3SolverStats | None = None,
) -> UnknownSInversionResult:
    """Solve hard-saturation inversion with S in [S_min, S_max] via a = gS MILP + Fraction verifier."""
    t0 = time.perf_counter()
    local_stats = stats if stats is not None else V3SolverStats()
    m_start, l_start = local_stats.milp_calls, local_stats.lp_calls

    a_mat, b_vec, bounds, integrality, _ = _build_unknown_s_milp(model, history)
    n = model.dim
    total_dim = a_mat.shape[1]
    has_bin = bool(np.any(integrality > 0))
    constraint = LinearConstraint(a_mat, -np.inf, b_vec) if has_bin else None
    lp_bounds = list(zip(bounds.lb.tolist(), bounds.ub.tolist())) if not has_bin else None

    def _dinkelbach(maximize: bool) -> tuple[bool, float | None, np.ndarray | None, bool]:
        gamma = float(model.k_min if maximize else model.k_max)
        best_x: np.ndarray | None = None
        for _ in range(8):
            rem = timeout_seconds - (time.perf_counter() - t0)
            if rem <= 0.0:
                return (False, None, None, True)
            c = np.zeros(total_dim, dtype=np.float64)
            c[0] = gamma if maximize else -gamma
            c[n] = -1.0 if maximize else 1.0
            if has_bin:
                local_stats.milp_calls += 1
                res = milp(
                    c=c,
                    integrality=integrality,
                    bounds=bounds,
                    constraints=constraint,
                    options={"time_limit": max(0.05, rem)},
                )
            else:
                local_stats.lp_calls += 1
                res = linprog(c, A_ub=a_mat, b_ub=b_vec, bounds=lp_bounds, method="highs")
            if not res.success or res.x is None:
                timed_out = (time.perf_counter() - t0) >= timeout_seconds or (getattr(res, "status", 0) == 1)
                return (False, None, None, timed_out)
            best_x = res.x
            q1, g_v = float(res.x[0]), float(res.x[n])
            if q1 <= 0.0:
                break
            new_gamma = g_v / q1
            if -float(res.fun) <= 1e-11 or abs(new_gamma - gamma) <= 1e-12:
                return (True, new_gamma, best_x, False)
            gamma = new_gamma
        return (True, gamma, best_x, False)

    ok_min, k1_min_f, x_min, to1 = _dinkelbach(False)
    ok_max, k1_max_f, x_max, to2 = _dinkelbach(True)
    if to1 or to2:
        local_stats.timeouts += 1
        return UnknownSInversionResult(
            report=V3VerificationReport(V3CertStatus.UNRESOLVED, "Solver timeout reached"),
            collision_pair=None,
            milp_calls=local_stats.milp_calls - m_start,
            lp_calls=local_stats.lp_calls - l_start,
            timed_out=True,
            elapsed_seconds=time.perf_counter() - t0,
        )

    req_modes = enumerate_unknown_s_sat_modes(model, history)
    lp_cnt = LPStats()
    mode_systems = {m: build_unknown_s_mode_system_exact(model, history, m) for m in req_modes}
    infeas_proofs: dict[tuple[str, ...], object] = {}
    feasible_modes: list[tuple[tuple[str, ...], np.ndarray | None]] = []

    for m in req_modes:
        if (time.perf_counter() - t0) > timeout_seconds:
            local_stats.timeouts += 1
            return UnknownSInversionResult(
                report=V3VerificationReport(V3CertStatus.UNRESOLVED, "Timeout during mode feasibility"),
                collision_pair=None,
                milp_calls=local_stats.milp_calls - m_start,
                lp_calls=local_stats.lp_calls - l_start + lp_cnt.lp_calls,
                timed_out=True,
                elapsed_seconds=time.perf_counter() - t0,
            )
        is_f, inf_p, x_f = _solve_phase1_feasibility(mode_systems[m], lp_cnt)
        if not is_f and inf_p is not None:
            infeas_proofs[m] = inf_p
        else:
            feasible_modes.append((m, x_f))

    local_stats.lp_calls += lp_cnt.lp_calls

    if not feasible_modes:
        proofs = [UnknownSModeProof(sat_modes=m, infeasibility_proof=infeas_proofs[m]) for m in req_modes]
        rep = verify_unknown_s_k1_enclosure(model, history, model.k_min, model.k_max, proofs)
        return UnknownSInversionResult(
            report=rep,
            collision_pair=None,
            milp_calls=local_stats.milp_calls - m_start,
            lp_calls=local_stats.lp_calls - l_start,
            timed_out=False,
            elapsed_seconds=time.perf_counter() - t0,
        )

    if not ok_min or not ok_max or k1_min_f is None or k1_max_f is None:
        return UnknownSInversionResult(
            report=V3VerificationReport(V3CertStatus.UNRESOLVED, "MILP failed on feasible modes"),
            collision_pair=None,
            milp_calls=local_stats.milp_calls - m_start,
            lp_calls=local_stats.lp_calls - l_start,
            timed_out=False,
            elapsed_seconds=time.perf_counter() - t0,
        )

    zero, one = Fraction(0), Fraction(1)
    base_lo = max(model.k_min, Fraction(k1_min_f).limit_denominator(10**6))
    base_hi = min(model.k_max, Fraction(k1_max_f).limit_denominator(10**6))
    if base_lo > base_hi:
        base_lo, base_hi = min(base_lo, base_hi), max(base_lo, base_hi)

    collected_worlds: list[UnknownSWorldState] = []
    for xc in (x_min, x_max):
        if xc is not None:
            w = _qgab_to_world(xc, model)
            if w is not None and _world_satisfies_history(model, history, w):
                collected_worlds.append(w)

    for pad in (Fraction(0), Fraction(1, 10**6), Fraction(1, 10**4), Fraction(1, 10**3)):
        cand_lo = max(model.k_min, base_lo - pad)
        cand_hi = min(model.k_max, base_hi + pad)
        obj_lo_f = (cand_lo,) + (zero,) * (n - 1) + (-one, zero, zero)
        obj_hi_f = (-cand_hi,) + (zero,) * (n - 1) + (one, zero, zero)
        c_lo_min = np.array([-float(v) for v in obj_lo_f], dtype=np.float64)
        c_hi_min = np.array([-float(v) for v in obj_hi_f], dtype=np.float64)

        proofs = [UnknownSModeProof(sat_modes=m, infeasibility_proof=infeas_proofs[m]) for m in infeas_proofs]
        ok_all = True
        for m, x_f in feasible_modes:
            sys_m = mode_systems[m]
            a_u, b_u, bnds = _system_to_numpy(sys_m)
            mr = len(sys_m.rows)
            local_stats.lp_calls += 2
            rl = linprog(c_lo_min, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
            rh = linprog(c_hi_min, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
            if pad == Fraction(0):
                for rc in (rl, rh):
                    if rc.success and rc.x is not None:
                        for ep in (0.0, 1e-9, 1e-6, 1e-4):
                            xt = rc.x if (x_f is None or ep == 0.0) else (1.0 - ep) * rc.x + ep * x_f
                            w = _qgab_to_world(xt, model)
                            if w is not None and _world_satisfies_history(model, history, w):
                                collected_worlds.append(w)
                                break
            if not (rl.success and rh.success):
                ok_all = False
                break
            pl = _extract_nonneg_dual(rl, mr, system=sys_m, objective=obj_lo_f)
            ph = _extract_nonneg_dual(rh, mr, system=sys_m, objective=obj_hi_f)
            ok_l, bl, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_lo_f, pl)
            ok_u, bu, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_hi_f, ph)
            if not ok_l or bl is None or bl > 0 or not ok_u or bu is None or bu > 0:
                ok_all = False
                break
            proofs.append(UnknownSModeProof(sat_modes=m, k1_lower_proof=pl, k1_upper_proof=ph))

        if ok_all:
            rep = verify_unknown_s_k1_enclosure(model, history, cand_lo, cand_hi, proofs)
            if rep.status == V3CertStatus.POSTERIOR_CERTIFIED:
                return UnknownSInversionResult(
                    report=rep,
                    collision_pair=None,
                    milp_calls=local_stats.milp_calls - m_start,
                    lp_calls=local_stats.lp_calls - l_start,
                    timed_out=False,
                    elapsed_seconds=time.perf_counter() - t0,
                )
            if rep.status == V3CertStatus.AMBIGUOUS_NOW and len(collected_worlds) >= 2:
                sw = sorted(collected_worlds, key=lambda w: w.stiffnesses[0])
                w_rep = verify_unknown_s_collision_witness(model, history, (), sw[0], sw[-1])
                if w_rep.status == V3CertStatus.AMBIGUOUS_NOW:
                    return UnknownSInversionResult(
                        report=V3VerificationReport(
                            status=V3CertStatus.AMBIGUOUS_NOW,
                            reason=w_rep.reason,
                            k1_interval=rep.k1_interval,
                            exact_task_gap=w_rep.exact_task_gap,
                            branches_checked=rep.branches_checked,
                            branches_infeasible=rep.branches_infeasible,
                            details=w_rep.details,
                        ),
                        collision_pair=(sw[0], sw[-1]),
                        milp_calls=local_stats.milp_calls - m_start,
                        lp_calls=local_stats.lp_calls - l_start,
                        timed_out=False,
                        elapsed_seconds=time.perf_counter() - t0,
                    )
            return UnknownSInversionResult(
                report=rep,
                collision_pair=None,
                milp_calls=local_stats.milp_calls - m_start,
                lp_calls=local_stats.lp_calls - l_start,
                timed_out=False,
                elapsed_seconds=time.perf_counter() - t0,
            )

    return UnknownSInversionResult(
        report=V3VerificationReport(V3CertStatus.UNRESOLVED, "Exact Fraction dual verification did not close"),
        collision_pair=None,
        milp_calls=local_stats.milp_calls - m_start,
        lp_calls=local_stats.lp_calls - l_start,
        timed_out=False,
        elapsed_seconds=time.perf_counter() - t0,
    )
