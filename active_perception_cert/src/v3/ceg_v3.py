"""AP-v3.0 CEG-v3 Planner: Robust Separation Modulus + Dynamic Counterexample Pool.

Replaces nominal output difference with robust separation modulus:
    m(w, w'; u) = max_i [ |h_i(w, u) - h_i(w', u)| - eta_i(w, u) - eta_i(w', u) ]
and maintains counterexample pool W_M:
    u* = argmax_u min_{(w, w') in W_M} m(w, w'; u).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Sequence

from src.models import DriftAction, DriftObservation

from .semantics import V3CertStatus
from .unknown_s_inversion import V3SolverStats, solve_unknown_s_inversion
from .v3_verifier import UnknownSModelSpec, UnknownSWorldState

OracleFn = Callable[[DriftAction], DriftObservation]


def robust_separation_modulus(
    model: UnknownSModelSpec,
    w_a: UnknownSWorldState,
    w_b: UnknownSWorldState,
    action: DriftAction,
    rho_ov: tuple[Fraction, ...] | None = None,
) -> float:
    """m(w, w'; u) = max_i [ |h_i(w, u) - h_i(w', u)| - eta_i(w, u) - eta_i(w', u) ]."""
    ya = model.forward_exact(w_a, action)
    yb = model.forward_exact(w_b, action)
    two_delta = float(Fraction(2) * model.delta_noise)
    g_sum = float(w_a.gain + w_b.gain)
    best = -float("inf")
    for ch in range(model.dim):
        rho_c = float(rho_ov[ch]) if rho_ov is not None else 0.0
        val = abs(float(ya[ch]) - float(yb[ch])) - (two_delta + g_sum * rho_c)
        if val > best:
            best = val
    return best


@dataclass(frozen=True)
class CEGv3Result:
    status: V3CertStatus
    steps_taken: int
    k1_interval: tuple[Fraction, Fraction] | None
    k1_width_float: float | None
    covers_true_k1: bool
    solver_calls: int
    elapsed_seconds: float
    pool_size_final: int
    actions_taken: tuple[DriftAction, ...] = field(default_factory=tuple)


def run_ceg_v3(
    model: UnknownSModelSpec,
    oracle: OracleFn,
    candidate_actions: Sequence[DriftAction],
    true_k1: float,
    max_steps: int = 4,
    timeout_seconds: float = 10.0,
    rho_provider: Callable[[DriftAction], tuple[Fraction, ...] | None] | None = None,
) -> CEGv3Result:
    """Closed-loop CEG-v3 planner with robust separation modulus & counterexample pool."""
    t0 = time.perf_counter()
    stats = V3SolverStats()
    history: list[DriftObservation] = []
    actions_taken: list[DriftAction] = []
    visited: set[DriftAction] = set()
    pool: list[tuple[UnknownSWorldState, UnknownSWorldState]] = []

    # Seed pool with prior scale-invariant pair if available
    lam = min(model.k_max / model.k_min, model.g_max / model.g_min)
    if lam > Fraction(1):
        wa0 = UnknownSWorldState((model.k_min,) * model.dim, model.g_min, model.s_min, Fraction(0))
        wb0 = UnknownSWorldState((model.k_min * lam,) * model.dim, model.g_min * lam, model.s_min, Fraction(0))
        if model.contains_world_exact(wb0):
            pool.append((wa0, wb0))

    cur_res = solve_unknown_s_inversion(model, history, timeout_seconds=timeout_seconds, stats=stats)
    if cur_res.collision_pair is not None:
        pool.append(cur_res.collision_pair)

    for _ in range(max_steps):
        if cur_res.status == V3CertStatus.POSTERIOR_CERTIFIED:
            break
        rem = timeout_seconds - (time.perf_counter() - t0)
        if rem <= 0.0:
            return CEGv3Result(
                status=V3CertStatus.UNRESOLVED,
                steps_taken=len(actions_taken),
                k1_interval=cur_res.k1_interval,
                k1_width_float=float(cur_res.k1_interval[1] - cur_res.k1_interval[0]) if cur_res.k1_interval else None,
                covers_true_k1=cur_res.k1_interval is not None and float(cur_res.k1_interval[0]) <= true_k1 <= float(cur_res.k1_interval[1]),
                solver_calls=stats.total_calls,
                elapsed_seconds=time.perf_counter() - t0,
                pool_size_final=len(pool),
                actions_taken=tuple(actions_taken),
            )

        candidates = [u for u in candidate_actions if u not in visited] or list(candidate_actions)
        if not candidates:
            break

        if pool:
            scored = []
            for idx, u in enumerate(candidates):
                rho_ov = rho_provider(u) if rho_provider is not None else None
                min_m = min(robust_separation_modulus(model, wa, wb, u, rho_ov) for wa, wb in pool)
                scored.append((min_m, idx, u))
            scored.sort(key=lambda item: (-item[0], item[1]))
            chosen = scored[0][2]
        else:
            chosen = candidates[0]

        visited.add(chosen)
        obs = oracle(chosen)
        history.append(obs)
        actions_taken.append(chosen)

        cur_res = solve_unknown_s_inversion(model, history, timeout_seconds=max(0.2, rem), stats=stats)
        if cur_res.collision_pair is not None:
            pool.append(cur_res.collision_pair)

    k1_int = cur_res.k1_interval
    w_f = float(k1_int[1] - k1_int[0]) if k1_int is not None else None
    cov = k1_int is not None and float(k1_int[0]) <= true_k1 <= float(k1_int[1])
    return CEGv3Result(
        status=cur_res.status,
        steps_taken=len(actions_taken),
        k1_interval=k1_int,
        k1_width_float=w_f,
        covers_true_k1=cov,
        solver_calls=stats.total_calls,
        elapsed_seconds=time.perf_counter() - t0,
        pool_size_final=len(pool),
        actions_taken=tuple(actions_taken),
    )
