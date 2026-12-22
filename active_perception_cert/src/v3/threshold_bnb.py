"""AP-v3.0 Threshold-Driven Certification & Proof-Carrying B&B DAG Solver.

1. Directly checks linear feasibility of |k_j - k_hat_j| <= tau without
   relying on high-precision Dinkelbach endpoints.
2. Replaces full leaf enumeration with Proof-Carrying B&B DAG: prunes subtrees
   at internal nodes via relaxed-system Farkas infeasibility or relaxed-system
   threshold dual proofs, then submits the entire DAG to pure-stdlib
   ``verify_bnb_dag_certificate``.
3. Supports full-field L_inf diameter D_inf(B) = max_j (sup k_j - inf k_j)
   multi-target shared branch tree certification.
4. Probes optional exact/MILP backends (pyscipopt, scip, soplex, gmpy2, python-flint).
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from src.models import DriftObservation
from src.solvers.set_inversion import (
    LPStats,
    _extract_nonneg_dual,
    _solve_phase1_feasibility,
    _system_to_numpy,
)
from src.verify.certificates import DualBoundProof, evaluate_neumaier_dual_bound_exact

from .semantics import V3CertStatus, classify_saturation_mode_no_oracle
from .v3_verifier import (
    BnBDAGNode,
    UnknownSModelSpec,
    V3VerificationReport,
    build_relaxed_unknown_s_system_exact,
    verify_bnb_dag_certificate,
)


def probe_optional_backends() -> dict[str, bool]:
    """Probe availability of optional exact/MILP backends without installing."""
    return {
        mod: (importlib.util.find_spec(mod) is not None)
        for mod in ("pyscipopt", "scip", "soplex", "gmpy2", "flint")
    }


@dataclass(frozen=True)
class ThresholdBnBResult:
    report: V3VerificationReport
    nodes_expanded: int
    leaves_total: int
    leaves_infeasible: int
    theoretical_leaf_count: int
    lp_calls: int
    verifier_seconds: float
    solve_seconds: float
    timed_out: bool
    k_intervals: tuple[tuple[Fraction, Fraction], ...] | None = None

    @property
    def status(self) -> V3CertStatus:
        return self.report.status

    @property
    def fullfield_diameter_float(self) -> float | None:
        if not self.k_intervals:
            return None
        return max(float(hi - lo) for lo, hi in self.k_intervals)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "nodes_expanded": self.nodes_expanded,
            "leaves_total": self.leaves_total,
            "leaves_infeasible": self.leaves_infeasible,
            "theoretical_leaf_count": self.theoretical_leaf_count,
            "lp_calls": self.lp_calls,
            "solve_seconds": round(self.solve_seconds, 6),
            "verifier_seconds": round(self.verifier_seconds, 6),
            "timed_out": self.timed_out,
            "fullfield_diameter_float": (
                round(self.fullfield_diameter_float, 6)
                if self.fullfield_diameter_float is not None
                else None
            ),
        }


def _propose_k_centers_from_relaxed(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    root_assign: tuple[str, ...],
    lp_stats: LPStats,
) -> tuple[list[Fraction], list[tuple[Fraction, Fraction]]]:
    """Quickly propose target centers k_hat_j via midpoint of relaxed LP box."""
    sys_r = build_relaxed_unknown_s_system_exact(model, history, root_assign)
    a_u, b_u, bnds = _system_to_numpy(sys_r)
    n = model.dim
    c_g = np.zeros(n + 3, dtype=np.float64)
    c_g[n] = 1.0
    lp_stats.lp_calls += 1
    rg = linprog(c_g, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
    g_est = float(rg.x[n]) if (rg.success and rg.x is not None) else 0.5 * float(model.g_min + model.g_max)

    centers: list[Fraction] = []
    approx_ints: list[tuple[Fraction, Fraction]] = []
    for j in range(n):
        c_q = np.zeros(n + 3, dtype=np.float64)
        c_q[j] = 1.0
        lp_stats.lp_calls += 2
        r_lo = linprog(c_q, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
        r_hi = linprog(-c_q, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
        if r_lo.success and r_hi.success and r_lo.x is not None and r_hi.x is not None:
            k_a = float(r_lo.x[n]) / max(float(r_lo.x[j]), 1e-12)
            k_b = float(r_hi.x[n]) / max(float(r_hi.x[j]), 1e-12)
            lo_f = max(float(model.k_min), min(k_a, k_b))
            hi_f = min(float(model.k_max), max(k_a, k_b))
            mid = Fraction(0.5 * (lo_f + hi_f)).limit_denominator(10**4)
            centers.append(mid)
            approx_ints.append((Fraction(lo_f).limit_denominator(10**4), Fraction(hi_f).limit_denominator(10**4)))
        else:
            centers.append(Fraction(1, 2) * (model.k_min + model.k_max))
            approx_ints.append((model.k_min, model.k_max))
    return (centers, approx_ints)


def solve_threshold_bnb(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    target_indices: Sequence[int] = (0,),
    k_hats: Sequence[Fraction] | None = None,
    tau: Fraction | None = None,
    timeout_seconds: float = 5.0,
    max_nodes: int = 2000,
) -> ThresholdBnBResult:
    """Solve single-target or full-field L_inf certification via Proof-Carrying B&B DAG.

    Never returns POSTERIOR_CERTIFIED without full pure-Fraction DAG verification.
    """
    t0 = time.perf_counter()
    lp_stats = LPStats()
    n = model.dim
    tau_f = tau if tau is not None else model.two_tau / Fraction(2)

    root_list: list[str] = []
    ambig_slots: list[int] = []
    for obs in history:
        for ch in range(n):
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n))
            q_min = sum((v * model.s_min_compliance for v in a_row), Fraction(0))
            q_max = sum((v * model.s_max_compliance for v in a_row), Fraction(0))
            _, modes = classify_saturation_mode_no_oracle(q_min, q_max, model.s_min, model.s_max)
            slot_idx = len(root_list)
            if len(modes) == 1:
                root_list.append(modes[0])
            else:
                root_list.append("?")
                ambig_slots.append(slot_idx)

    root_assign = tuple(root_list)
    theo_leaves = 1 << len(ambig_slots)

    if k_hats is None:
        k_hats_list, approx_ints = _propose_k_centers_from_relaxed(model, history, root_assign, lp_stats)
    else:
        k_hats_list = list(k_hats)
        approx_ints = [(model.k_min, model.k_max) for _ in range(n)]

    zero = Fraction(0)
    one = Fraction(1)
    zero_vec = (zero,) * (n + 3)

    # Precompute linear threshold objectives for each target j
    obj_l_map: dict[int, tuple[tuple[Fraction, ...], np.ndarray]] = {}
    obj_u_map: dict[int, tuple[tuple[Fraction, ...], np.ndarray]] = {}
    for j in target_indices:
        kh = k_hats_list[j]
        k_lo_req = max(model.k_min, kh - tau_f)
        k_hi_req = min(model.k_max, kh + tau_f)
        ol = tuple(k_lo_req if i == j else (-one if i == n else zero) for i in range(n + 3))
        ou = tuple(-k_hi_req if i == j else (one if i == n else zero) for i in range(n + 3))
        obj_l_map[j] = (ol, np.array([-float(v) for v in ol], dtype=np.float64))
        obj_u_map[j] = (ou, np.array([-float(v) for v in ou], dtype=np.float64))

    nodes: list[BnBDAGNode] = []
    next_id = 0

    def new_id() -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        return nid

    # DFS B&B
    timed_out = False
    failed_threshold = False
    leaves_total = 0
    leaves_infeas = 0

    def explore(assign: tuple[str, ...]) -> int:
        nonlocal timed_out, failed_threshold, leaves_total, leaves_infeas
        nid = new_id()
        if (time.perf_counter() - t0) > timeout_seconds or len(nodes) >= max_nodes:
            timed_out = True
            nodes.append(BnBDAGNode(node_id=nid, assignment=assign))
            return nid

        sys_r = build_relaxed_unknown_s_system_exact(model, history, assign)
        is_feas, inf_p, _ = _solve_phase1_feasibility(sys_r, lp_stats)
        if not is_feas and inf_p is not None:
            ok_inf, b_inf, _ = evaluate_neumaier_dual_bound_exact(sys_r, zero_vec, inf_p)
            if ok_inf and b_inf is not None and b_inf < 0:
                leaves_total += 1
                leaves_infeas += 1
                nodes.append(BnBDAGNode(node_id=nid, assignment=assign, infeasibility_proof=inf_p))
                return nid

        # Check if relaxed system ALREADY satisfies all target thresholds (subtree pruning!)
        a_u, b_u, bnds = _system_to_numpy(sys_r)
        mr = len(sys_r.rows)
        l_proofs: dict[int, DualBoundProof] = {}
        u_proofs: dict[int, DualBoundProof] = {}
        all_thresh_ok = True

        for j in target_indices:
            ol, cl_min = obj_l_map[j]
            ou, cu_min = obj_u_map[j]
            lp_stats.lp_calls += 2
            rl = linprog(cl_min, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
            ru = linprog(cu_min, A_ub=a_u, b_ub=b_u, bounds=bnds, method="highs")
            if not (rl.success and ru.success):
                all_thresh_ok = False
                break
            pl = _extract_nonneg_dual(rl, mr, system=sys_r, objective=ol)
            pu = _extract_nonneg_dual(ru, mr, system=sys_r, objective=ou)
            ok_l, bl, _ = evaluate_neumaier_dual_bound_exact(sys_r, ol, pl)
            ok_u, bu, _ = evaluate_neumaier_dual_bound_exact(sys_r, ou, pu)
            if not ok_l or bl is None or bl > 0 or not ok_u or bu is None or bu > 0:
                all_thresh_ok = False
                break
            l_proofs[j] = pl
            u_proofs[j] = pu

        if all_thresh_ok:
            leaves_total += 1
            nodes.append(
                BnBDAGNode(
                    node_id=nid,
                    assignment=assign,
                    target_lower_proofs=l_proofs,
                    target_upper_proofs=u_proofs,
                )
            )
            return nid

        # Pick most-ambiguous '?' slot (straddling [s_min, s_max] most symmetrically)
        ambig_candidates = [idx for idx, tag in enumerate(assign) if tag == "?"]
        if not ambig_candidates:
            # Leaf reached and threshold failed -> genuine AMBIGUOUS_NOW / UNRESOLVED
            leaves_total += 1
            failed_threshold = True
            nodes.append(BnBDAGNode(node_id=nid, assignment=assign))
            return nid

        def _slot_ambiguity_score(slot_idx: int) -> float:
            obs_i = history[slot_idx // n]
            ch_i = slot_idx % n
            q_lo = sum(float(model.coupling_matrix[ch_i][j] * obs_i.action.forces[j]) * float(model.s_min_compliance) for j in range(n))
            q_hi = sum(float(model.coupling_matrix[ch_i][j] * obs_i.action.forces[j]) * float(model.s_max_compliance) for j in range(n))
            return min(q_hi - float(model.s_min), float(model.s_max) - q_lo)

        branch_slot = max(ambig_candidates, key=_slot_ambiguity_score)

        al = list(assign)
        al[branch_slot] = "L"
        ar = list(assign)
        ar[branch_slot] = "S"
        lc_id = explore(tuple(al))
        rc_id = explore(tuple(ar))
        nodes.append(
            BnBDAGNode(
                node_id=nid,
                assignment=assign,
                branch_slot=branch_slot,
                left_child_id=lc_id,
                right_child_id=rc_id,
            )
        )
        return nid

    explore(root_assign)
    solve_dt = time.perf_counter() - t0

    if timed_out:
        return ThresholdBnBResult(
            report=V3VerificationReport(V3CertStatus.UNRESOLVED, "B&B solver timeout/node-limit reached"),
            nodes_expanded=len(nodes),
            leaves_total=leaves_total,
            leaves_infeasible=leaves_infeas,
            theoretical_leaf_count=theo_leaves,
            lp_calls=lp_stats.lp_calls,
            solve_seconds=solve_dt,
            verifier_seconds=0.0,
            timed_out=True,
            k_intervals=tuple(approx_ints),
        )

    if failed_threshold:
        return ThresholdBnBResult(
            report=V3VerificationReport(
                V3CertStatus.AMBIGUOUS_NOW,
                "B&B leaf violated threshold |k_j - k_hat_j| <= tau",
                branches_checked=len(nodes),
                branches_infeasible=leaves_infeas,
            ),
            nodes_expanded=len(nodes),
            leaves_total=leaves_total,
            leaves_infeasible=leaves_infeas,
            theoretical_leaf_count=theo_leaves,
            lp_calls=lp_stats.lp_calls,
            solve_seconds=solve_dt,
            verifier_seconds=0.0,
            timed_out=False,
            k_intervals=tuple(approx_ints),
        )

    tv0 = time.perf_counter()
    ver_rep = verify_bnb_dag_certificate(model, history, nodes, k_hats_list, tau_f, target_indices=target_indices)
    ver_dt = time.perf_counter() - tv0

    return ThresholdBnBResult(
        report=ver_rep,
        nodes_expanded=len(nodes),
        leaves_total=leaves_total,
        leaves_infeasible=leaves_infeas,
        theoretical_leaf_count=theo_leaves,
        lp_calls=lp_stats.lp_calls,
        solve_seconds=solve_dt,
        verifier_seconds=ver_dt,
        timed_out=False,
        k_intervals=tuple((max(model.k_min, k_hats_list[j] - tau_f), min(model.k_max, k_hats_list[j] + tau_f)) for j in range(n)),
    )
