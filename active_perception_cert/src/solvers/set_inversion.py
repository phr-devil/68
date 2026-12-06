"""Multi-step observation intersection (set inversion) & pairwise collision LP proposer.

Uses SciPy/HiGHS strictly to *propose* candidate collision witnesses and dual
multipliers. Every final verdict is adjudicated by ``src.verify.certificates``
in exact ``fractions.Fraction`` arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from src.models import (
    Action2Taxel,
    Observation2Taxel,
    State2Taxel,
    Taxel2PressModel,
)
from src.verify import (
    BranchDualProof,
    CertStatus,
    CollisionWitness,
    DualBoundProof,
    ExactLinearSystem,
    SeparationCertificate,
    VerificationReport,
    build_history_system_exact,
    build_pairwise_branch_system_exact,
    enumerate_branch_keys,
    evaluate_neumaier_dual_bound_exact,
    verify_collision_witness,
    verify_separation_certificate,
)
from src.verify.certificates import required_task_objectives


@dataclass
class LPStats:
    """Mutable counter tracking total LP invocations."""

    lp_calls: int = 0


@dataclass(frozen=True)
class SetInversionResult:
    """Verified outcome of certifying a history + planned action sequence."""

    report: VerificationReport
    worst_witness: CollisionWitness | None
    lp_calls: int

    @property
    def status(self) -> CertStatus:
        return self.report.status


def _system_to_numpy(
    system: ExactLinearSystem,
) -> tuple[np.ndarray | None, np.ndarray | None, list[tuple[float, float]]]:
    bounds = [(float(lo), float(hi)) for lo, hi in zip(system.lower, system.upper)]
    if not system.rows:
        return (None, None, bounds)
    a_ub = np.array([[float(v) for v in row] for row in system.rows], dtype=np.float64)
    b_ub = np.array([float(v) for v in system.rhs], dtype=np.float64)
    return (a_ub, b_ub, bounds)


def _extract_nonneg_dual(
    res: object,
    num_rows: int,
    system: ExactLinearSystem | None = None,
    objective: Sequence[Fraction] | None = None,
) -> DualBoundProof:
    """Extract non-negative rational dual multipliers from a HiGHS minimization result.

    When ``system`` and ``objective`` are provided, compares exact IEEE-754
    rationalization against bounded-denominator rationalizations and keeps the
    one with the tightest exact Neumaier-Shcherbina upper bound (always sound,
    since any lambda >= 0 is a valid dual certificate).
    """
    if num_rows == 0:
        return DualBoundProof(lambdas=())
    ineqlin = getattr(res, "ineqlin", None)
    marginals = getattr(ineqlin, "marginals", None) if ineqlin is not None else None
    if marginals is None or len(marginals) != num_rows:
        return DualBoundProof(lambdas=tuple(Fraction(0) for _ in range(num_rows)))
    # In scipy.optimize.linprog minimization, A_ub x <= b_ub marginals are <= 0.
    raw_floats = [float(max(0.0, -float(m))) for m in marginals]
    raw_proof = DualBoundProof(lambdas=tuple(Fraction(v) for v in raw_floats))

    if system is None or objective is None:
        return raw_proof

    candidates = [
        raw_proof,
        DualBoundProof(lambdas=tuple(Fraction(v).limit_denominator(10**6) for v in raw_floats)),
        DualBoundProof(lambdas=tuple(Fraction(v).limit_denominator(10**4) for v in raw_floats)),
    ]
    best_proof = raw_proof
    best_bound: Fraction | None = None
    for cand in candidates:
        ok, bnd, _ = evaluate_neumaier_dual_bound_exact(system, objective, cand)
        if ok and bnd is not None and (best_bound is None or bnd < best_bound):
            best_bound = bnd
            best_proof = cand
    return best_proof


def _solve_phase1_feasibility(
    system: ExactLinearSystem,
    stats: LPStats,
) -> tuple[bool, DualBoundProof | None, np.ndarray | None]:
    """Solve Phase-1 LP: min t s.t. A x - t*1 <= b, x_L <= x <= x_U, t >= 0.

    Returns:
        (is_feasible_proposal, infeasibility_dual_proof, feasible_x_proposal)
    """
    n = len(system.lower)
    m = len(system.rows)
    if m == 0:
        x_mid = np.array(
            [0.5 * (float(lo) + float(hi)) for lo, hi in zip(system.lower, system.upper)],
            dtype=np.float64,
        )
        return (True, None, x_mid)

    a_ub, b_ub, bounds = _system_to_numpy(system)
    assert a_ub is not None and b_ub is not None
    # Variables: [x_0, ..., x_{n-1}, t]
    c_p1 = np.zeros(n + 1, dtype=np.float64)
    c_p1[-1] = 1.0
    a_p1 = np.hstack([a_ub, -np.ones((m, 1), dtype=np.float64)])
    bounds_p1 = bounds + [(0.0, None)]

    stats.lp_calls += 1
    res = linprog(c_p1, A_ub=a_p1, b_ub=b_ub, bounds=bounds_p1, method="highs")
    if not res.success or res.x is None:
        return (False, None, None)

    t_opt = float(res.x[-1])
    if t_opt > 0.0:
        zero_obj = tuple(Fraction(0) for _ in range(n))
        proof = _extract_nonneg_dual(res, m, system=system, objective=zero_obj)
        ok, bound, _ = evaluate_neumaier_dual_bound_exact(system, zero_obj, proof)
        if ok and bound is not None and bound < 0:
            return (False, proof, None)

    return (True, None, res.x[:n])


def _propose_compliance_lower_bounds(
    hist_sys: ExactLinearSystem,
    stats: LPStats,
) -> tuple[Fraction, Fraction, DualBoundProof | None, DualBoundProof | None]:
    """Use HiGHS to propose certified lower-bound tightenings on s1, s2 over F(H)."""
    s1_l, s2_l = hist_sys.lower
    if hist_sys.trivially_infeasible or not hist_sys.rows:
        return (s1_l, s2_l, None, None)

    a_ub, b_ub, bounds = _system_to_numpy(hist_sys)
    m = len(hist_sys.rows)

    proofs: list[DualBoundProof | None] = [None, None]
    tight_lowers = [s1_l, s2_l]

    for idx in range(2):
        # Maximize (-s_idx) <=> minimize (+s_idx)
        c_min = np.zeros(2, dtype=np.float64)
        c_min[idx] = 1.0
        stats.lp_calls += 1
        res = linprog(c_min, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            continue
        obj = (Fraction(-1), Fraction(0)) if idx == 0 else (Fraction(0), Fraction(-1))
        proof = _extract_nonneg_dual(res, m, system=hist_sys, objective=obj)
        ok, bound, _ = evaluate_neumaier_dual_bound_exact(hist_sys, obj, proof)
        if ok and bound is not None:
            certified_lo = -bound
            if certified_lo > tight_lowers[idx]:
                tight_lowers[idx] = certified_lo
                proofs[idx] = proof

    return (tight_lowers[0], tight_lowers[1], proofs[0], proofs[1])


def _propose_branch_compliance_lower_bounds(
    sys_b: ExactLinearSystem,
    metric: str,
    stats: LPStats,
) -> tuple[Fraction, Fraction, dict[str, DualBoundProof]]:
    """Propose certified branch-local lower bounds on s1_a, s1_b (and s2_a, s2_b if needed)."""
    b_s1_a, b_s2_a, b_s1_b, b_s2_b = sys_b.lower
    if not sys_b.rows or metric == "compliance_linf":
        return (min(b_s1_a, b_s1_b), min(b_s2_a, b_s2_b), {})

    a_ub, b_ub, bounds = _system_to_numpy(sys_b)
    m = len(sys_b.rows)
    keys_to_check: list[tuple[str, int, tuple[Fraction, Fraction, Fraction, Fraction]]] = [
        ("s1_a", 0, (Fraction(-1), Fraction(0), Fraction(0), Fraction(0))),
        ("s1_b", 2, (Fraction(0), Fraction(0), Fraction(-1), Fraction(0))),
    ]
    if metric != "k1_abs":
        keys_to_check.extend(
            [
                ("s2_a", 1, (Fraction(0), Fraction(-1), Fraction(0), Fraction(0))),
                ("s2_b", 3, (Fraction(0), Fraction(0), Fraction(0), Fraction(-1))),
            ]
        )

    proofs: dict[str, DualBoundProof] = {}
    vals = {"s1_a": b_s1_a, "s2_a": b_s2_a, "s1_b": b_s1_b, "s2_b": b_s2_b}

    for key, var_idx, obj in keys_to_check:
        c_min = np.zeros(4, dtype=np.float64)
        c_min[var_idx] = 1.0
        stats.lp_calls += 1
        res = linprog(c_min, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            continue
        proof = _extract_nonneg_dual(res, m, system=sys_b, objective=obj)
        ok, bound, _ = evaluate_neumaier_dual_bound_exact(sys_b, obj, proof)
        if ok and bound is not None:
            cert_lo = -bound
            if cert_lo > vals[key]:
                vals[key] = cert_lo
                proofs[key] = proof

    return (min(vals["s1_a"], vals["s1_b"]), min(vals["s2_a"], vals["s2_b"]), proofs)


def _x4_to_witness(x4: np.ndarray, system: ExactLinearSystem) -> CollisionWitness | None:
    """Convert a 4D compliance proposal (s1_a, s2_a, s1_b, s2_b) into an exact CollisionWitness."""
    vals: list[Fraction] = []
    for j in range(4):
        v = Fraction(float(x4[j]))
        # Clamp strictly into exact box [lower[j], upper[j]]
        if v < system.lower[j]:
            v = system.lower[j]
        elif v > system.upper[j]:
            v = system.upper[j]
        if v <= 0:
            return None
        vals.append(v)
    state_a = State2Taxel.from_compliance(vals[0], vals[1])
    state_b = State2Taxel.from_compliance(vals[2], vals[3])
    return CollisionWitness(state_a=state_a, state_b=state_b)


def _refine_witness_interior(
    x4: np.ndarray,
    x_center: np.ndarray | None,
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    planned_actions: Sequence[Action2Taxel],
    system: ExactLinearSystem,
) -> tuple[CollisionWitness, VerificationReport] | None:
    """Try exact witness verification on x4, and if float boundary rounding causes
    a tiny infeasibility, pull slightly toward a feasible interior point x_center.
    """
    candidates: list[np.ndarray] = [x4]
    if x_center is not None:
        for eps_pull in (1e-12, 1e-9, 1e-6, 1e-4, 1e-3):
            candidates.append((1.0 - eps_pull) * x4 + eps_pull * x_center)

    for cand in candidates:
        witness = _x4_to_witness(cand, system)
        if witness is None:
            continue
        rep = verify_collision_witness(model, history, planned_actions, witness)
        if rep.status == CertStatus.COLLISION:
            return (witness, rep)
    return None


def certify_set_inversion(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    planned_actions: Sequence[Action2Taxel] = (),
    stats: LPStats | None = None,
) -> SetInversionResult:
    """Certify whether ``(history, planned_actions)`` admits an unsafe collision pair.

    Pipeline (Zero False Safety):
    1. Propose compliance lower-bound tightenings on F(H) using HiGHS.
    2. For each exact saturation branch in ``enumerate_branch_keys``:
       - Check feasibility via Phase-1 LP; if infeasible with certified Farkas
         dual, record ``BranchDualProof(infeasibility_proof=...)``.
       - Otherwise solve all required task-gap LPs:
         * Check primal candidates as collision witnesses via ``verify_collision_witness``.
         * Record dual multipliers for ``SeparationCertificate``.
    3. If any verified collision witness is found, return the worst-gap verified
       ``COLLISION`` (so CEG-Explorer gets the worst-case counterexample).
    4. Otherwise submit the full ``SeparationCertificate`` to the independent
       pure-stdlib verifier ``verify_separation_certificate``.
    """
    local_stats = stats if stats is not None else LPStats()
    start_calls = local_stats.lp_calls

    hist_sys = build_history_system_exact(model, history)
    if hist_sys.trivially_infeasible:
        rep = verify_separation_certificate(
            model,
            history,
            planned_actions,
            SeparationCertificate(branch_proofs=()),
        )
        return SetInversionResult(
            report=rep,
            worst_witness=None,
            lp_calls=local_stats.lp_calls - start_calls,
        )

    s1_l, s2_l, s1_proof, s2_proof = _propose_compliance_lower_bounds(hist_sys, local_stats)
    branches = enumerate_branch_keys(model, planned_actions)

    best_collision: tuple[CollisionWitness, VerificationReport] | None = None
    branch_proofs: list[BranchDualProof] = []
    all_branches_dual_ready = True

    for bk in branches:
        sys_b = build_pairwise_branch_system_exact(
            model,
            history,
            planned_actions,
            bk,
            s_lower_override=(s1_l, s2_l),
        )
        if sys_b.trivially_infeasible:
            branch_proofs.append(BranchDualProof(branch_key=bk))
            continue

        is_feas, infeas_proof, x_feas = _solve_phase1_feasibility(sys_b, local_stats)
        if not is_feas and infeas_proof is not None:
            branch_proofs.append(
                BranchDualProof(branch_key=bk, infeasibility_proof=infeas_proof)
            )
            continue

        b_s1_l, b_s2_l, b_lower_proofs = _propose_branch_compliance_lower_bounds(
            sys_b, model.task.metric, local_stats
        )
        req_objs = required_task_objectives(model, b_s1_l, b_s2_l)

        a_ub, b_ub, bounds = _system_to_numpy(sys_b)
        m = len(sys_b.rows)
        obj_proofs: dict[str, DualBoundProof] = {}

        for obj_name, (c_frac, tau) in req_objs.items():
            # Maximize c^T x <=> minimize (-c)^T x
            c_min = np.array([-float(v) for v in c_frac], dtype=np.float64)
            local_stats.lp_calls += 1
            res = linprog(c_min, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

            if res.success and res.x is not None:
                # 1) Check primal solution as potential verified collision witness
                verified = _refine_witness_interior(
                    res.x, x_feas, model, history, planned_actions, sys_b
                )
                if verified is not None:
                    w, w_rep = verified
                    if best_collision is None or (
                        w_rep.exact_task_gap is not None
                        and best_collision[1].exact_task_gap is not None
                        and w_rep.exact_task_gap > best_collision[1].exact_task_gap
                    ):
                        best_collision = (w, w_rep)

                # 2) Extract rationalized dual bound proof for separation certificate
                d_proof = _extract_nonneg_dual(res, m, system=sys_b, objective=c_frac)
                obj_proofs[obj_name] = d_proof
            else:
                all_branches_dual_ready = False

        branch_proofs.append(
            BranchDualProof(
                branch_key=bk,
                objective_proofs=obj_proofs,
                branch_lower_proofs=b_lower_proofs,
            )
        )

    # If a verified collision witness exists, return the worst-gap verified collision.
    if best_collision is not None:
        return SetInversionResult(
            report=best_collision[1],
            worst_witness=best_collision[0],
            lp_calls=local_stats.lp_calls - start_calls,
        )

    # Otherwise attempt independent exact Fraction verification of separation.
    if all_branches_dual_ready:
        cert = SeparationCertificate(
            branch_proofs=tuple(branch_proofs),
            s1_lower_proof=s1_proof,
            s2_lower_proof=s2_proof,
        )
        rep = verify_separation_certificate(model, history, planned_actions, cert)
        return SetInversionResult(
            report=rep,
            worst_witness=None,
            lp_calls=local_stats.lp_calls - start_calls,
        )

    return SetInversionResult(
        report=VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason="Solver did not produce a verified collision witness or complete dual certificate",
            branches_checked=len(branches),
        ),
        worst_witness=None,
        lp_calls=local_stats.lp_calls - start_calls,
    )
