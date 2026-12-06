"""Counterexample-Guided Explorer (CEG-Explorer) for active separation action planning.

Algorithm:
1. Certify the current feasible set F(H) under existing history.
   - If already SEPARATED, return immediately.
   - If COLLISION, seed the counterexample pool C with the worst-case collision pair.
2. Iteratively:
   - Score a deterministic grid of admissible actions u = (F, alpha) by their
     worst-case pairwise output separation across all counterexamples in C:
         score(u) = min_{(k_a, k_b) in C} ||T(k_a, u) - T(k_b, u)||_inf
   - Pick the top unvisited candidate u* and run full independent exact
     verification ``certify_set_inversion(model, history, planned_actions=(u*,))``.
   - If verified SEPARATED -> return certified separating action u*!
   - If verified COLLISION -> append the new counterexample pair to C and repeat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence

from src.models import (
    Action2Taxel,
    Observation2Taxel,
    Taxel2PressModel,
)
from src.verify import CertStatus, CollisionWitness, VerificationReport

from .set_inversion import LPStats, SetInversionResult, certify_set_inversion


@dataclass(frozen=True)
class CEGIterationTrace:
    """Audit record for a single CEG-Explorer iteration."""

    iteration: int
    proposed_action: Action2Taxel
    counterexample_pool_size: int
    min_pool_separation_float: float
    verdict: CertStatus
    lp_calls_in_iter: int

    def to_dict(self) -> dict[str, object]:
        return {
            "iteration": self.iteration,
            "proposed_action": self.proposed_action.to_dict(),
            "counterexample_pool_size": self.counterexample_pool_size,
            "min_pool_separation_float": round(self.min_pool_separation_float, 6),
            "verdict": self.verdict.value,
            "lp_calls_in_iter": self.lp_calls_in_iter,
        }


@dataclass(frozen=True)
class CEGPlanResult:
    """Outcome of CEG-Explorer active separation planning."""

    static_result: SetInversionResult
    final_result: SetInversionResult
    selected_action: Action2Taxel | None
    iterations: tuple[CEGIterationTrace, ...] = field(default_factory=tuple)
    total_lp_calls: int = 0

    @property
    def status(self) -> CertStatus:
        return self.final_result.status

    def to_dict(self) -> dict[str, object]:
        return {
            "static_status": self.static_result.status.value,
            "static_report": self.static_result.report.to_dict(),
            "final_status": self.final_result.status.value,
            "final_report": self.final_result.report.to_dict(),
            "selected_action": (
                self.selected_action.to_dict() if self.selected_action is not None else None
            ),
            "num_ceg_iterations": len(self.iterations),
            "total_lp_calls": self.total_lp_calls,
            "trace": [it.to_dict() for it in self.iterations],
        }


def _build_rational_action_grid(
    model: Taxel2PressModel,
    num_forces: int = 9,
    num_alphas: int = 9,
) -> list[Action2Taxel]:
    """Build a deterministic exact-rational grid of admissible actions u = (F, alpha)."""
    ab = model.action_bounds
    forces: list[Fraction] = []
    if num_forces <= 1 or ab.f_min == ab.f_max:
        forces = [ab.f_min]
    else:
        for i in range(num_forces):
            forces.append(ab.f_min + (ab.f_max - ab.f_min) * Fraction(i, num_forces - 1))

    alphas: list[Fraction] = []
    if num_alphas <= 1 or ab.alpha_min == ab.alpha_max:
        alphas = [ab.alpha_min]
    else:
        for j in range(num_alphas):
            alphas.append(ab.alpha_min + (ab.alpha_max - ab.alpha_min) * Fraction(j, num_alphas - 1))

    grid: list[Action2Taxel] = []
    for f_val in forces:
        for a_val in alphas:
            grid.append(Action2Taxel(force=f_val, alpha=a_val))
    return grid


def _score_action_on_pool(
    model: Taxel2PressModel,
    action: Action2Taxel,
    pool: Sequence[CollisionWitness],
) -> float:
    """Float proposal score: worst-case l_inf output separation across counterexample pool."""
    if not pool:
        return 0.0
    min_sep = float("inf")
    for w in pool:
        ya = model.forward_float(w.state_a, action)
        yb = model.forward_float(w.state_b, action)
        sep = max(abs(ya[0] - yb[0]), abs(ya[1] - yb[1]))
        if sep < min_sep:
            min_sep = sep
    return min_sep


def plan_separating_action_ceg(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    max_iterations: int = 12,
    num_forces: int = 9,
    num_alphas: int = 9,
    prefer_min_force: bool = False,
    stats: LPStats | None = None,
) -> CEGPlanResult:
    """Find a verified next action u_next that certifies SEPARATED over F(H).

    When ``prefer_min_force=True``, candidates whose float separation exceeds
    ``2 * max(eps)`` across the current counterexample pool are prioritized in
    ascending order of force ``F`` (seeking the minimum-force separating action).

    Never returns ``SEPARATED`` without a full exact ``Fraction`` verification
    from ``src.verify``.
    """
    local_stats = stats if stats is not None else LPStats()
    start_calls = local_stats.lp_calls

    static_res = certify_set_inversion(model, history, planned_actions=(), stats=local_stats)
    if static_res.status == CertStatus.SEPARATED:
        return CEGPlanResult(
            static_result=static_res,
            final_result=static_res,
            selected_action=None,
            iterations=(),
            total_lp_calls=local_stats.lp_calls - start_calls,
        )

    pool: list[CollisionWitness] = []
    if static_res.worst_witness is not None:
        pool.append(static_res.worst_witness)

    candidates = _build_rational_action_grid(model, num_forces=num_forces, num_alphas=num_alphas)
    tried: set[Action2Taxel] = set()
    traces: list[CEGIterationTrace] = []

    best_action: Action2Taxel | None = None
    best_result: SetInversionResult = static_res
    best_gap: Fraction | None = static_res.report.exact_task_gap
    sep_threshold = 2.0 * max(float(e) for e in model.noise.eps)

    for it in range(1, max_iterations + 1):
        remaining = [u for u in candidates if u not in tried]
        if not remaining:
            break

        # Score remaining candidates on current counterexample pool (proposal only)
        if prefer_min_force:
            scored_entries = [
                (_score_action_on_pool(model, u, pool), idx, u)
                for idx, u in enumerate(remaining)
            ]
            # Prefer candidates that separate all pool pairs (> 2*eps), ordered by smallest force F
            separating_pool = [e for e in scored_entries if e[0] > sep_threshold]
            if separating_pool:
                separating_pool.sort(key=lambda item: (item[2].force, -item[0], item[1]))
                best_score, _, chosen = separating_pool[0]
            else:
                scored_entries.sort(key=lambda item: (-item[0], item[2].force, item[1]))
                best_score, _, chosen = scored_entries[0]
        else:
            scored = sorted(
                ((_score_action_on_pool(model, u, pool), idx, u) for idx, u in enumerate(remaining)),
                key=lambda item: (-item[0], item[1]),
            )
            best_score, _, chosen = scored[0]
        tried.add(chosen)

        iter_start = local_stats.lp_calls
        res = certify_set_inversion(
            model,
            history,
            planned_actions=(chosen,),
            stats=local_stats,
        )
        iter_calls = local_stats.lp_calls - iter_start

        traces.append(
            CEGIterationTrace(
                iteration=it,
                proposed_action=chosen,
                counterexample_pool_size=len(pool),
                min_pool_separation_float=best_score,
                verdict=res.status,
                lp_calls_in_iter=iter_calls,
            )
        )

        if res.status == CertStatus.SEPARATED:
            return CEGPlanResult(
                static_result=static_res,
                final_result=res,
                selected_action=chosen,
                iterations=tuple(traces),
                total_lp_calls=local_stats.lp_calls - start_calls,
            )

        if res.status == CertStatus.COLLISION and res.worst_witness is not None:
            pool.append(res.worst_witness)
            gap = res.report.exact_task_gap
            if best_action is None or (
                gap is not None and (best_gap is None or gap < best_gap)
            ):
                best_action = chosen
                best_result = res
                best_gap = gap
        elif best_action is None:
            best_action = chosen
            best_result = res

    return CEGPlanResult(
        static_result=static_res,
        final_result=best_result,
        selected_action=best_action,
        iterations=tuple(traces),
        total_lp_calls=local_stats.lp_calls - start_calls,
    )
