"""Unified strong active-exploration baselines for Stage 4 fair comparison (``exp08``).

All four strategies operate under the EXACT SAME action space U, step budget T_max,
noise/mismatch bounds, and independent pure-stdlib Fraction certification via
``reparam_drift_set_inversion``:

1. ``random_uniform``: Seeded uniform random sampling without replacement from U.
2. ``bayesian_eig_bald``: Particle-filter posterior + closed-form BALD mutual
   information maximization I(w; y | H, u).
3. ``worst_case_diameter``: Greedy minimax lookahead evaluating every candidate
   u in U against extremal feasible worlds via ``reparam_drift_set_inversion``.
4. ``ceg_reparam_milp`` (Ours): Counterexample-guided separation on the worst-case
   dual-world collision witness + ``reparam_drift_set_inversion`` (1 solve/step).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Literal, Sequence

import numpy as np

from src.models import (
    DriftAction,
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.verify import CertStatus, DriftCollisionWitness

from .ceg_drift_explorer import (
    _build_prior_scale_invariant_witness,
    _pair_output_separation_float,
)
from .reparam_drift_inversion import (
    ReparamDriftInversionResult,
    ReparamSolverStats,
    reparam_drift_set_inversion,
)
from .seq_drift_inversion import (
    SequentialDriftInversionResult,
    sequential_drift_set_inversion,
)
from .set_inversion import LPStats

StrategyName = Literal[
    "random_uniform",
    "bayesian_eig_bald",
    "worst_case_diameter",
    "wcd_outer_t",
    "wcd_reparam_milp",
    "ceg_reparam_milp",
]

ObservationOracle = Callable[[DriftAction], DriftObservation]
RhoProvider = Callable[[DriftAction], tuple[Fraction, ...] | None]


@dataclass(frozen=True)
class StrategyTrialResult:
    """Verified outcome of one strategy on one trial under budget T_max."""

    strategy: StrategyName
    final_status: CertStatus
    steps_taken: int
    k1_interval: tuple[Fraction, Fraction] | None
    k1_width_float: float | None
    covers_true_k1: bool
    solver_calls: int
    elapsed_seconds: float
    actions_taken: tuple[DriftAction, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "final_status": self.final_status.value,
            "steps_taken": self.steps_taken,
            "k1_interval": (
                [str(self.k1_interval[0]), str(self.k1_interval[1])]
                if self.k1_interval is not None
                else None
            ),
            "k1_width_float": round(self.k1_width_float, 6) if self.k1_width_float is not None else None,
            "covers_true_k1": self.covers_true_k1,
            "solver_calls": self.solver_calls,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
        }


def _sample_prior_particles(
    model: DriftArrayModel,
    num_particles: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (K_particles [P, N], g_particles [P], b_particles [P]) from prior box."""
    rng = np.random.default_rng(seed)
    k_lo, k_hi = float(model.k_min), float(model.k_max)
    g_lo, g_hi = float(model.g_min), float(model.g_max)
    b_hi = float(model.bias_bound)
    ks = rng.uniform(k_lo, k_hi, size=(num_particles, model.dim))
    gs = rng.uniform(g_lo, g_hi, size=(num_particles,))
    bs = rng.uniform(-b_hi, b_hi, size=(num_particles,))
    return (ks, gs, bs)


def _predict_particles_batch(
    model: DriftArrayModel,
    k_mat: np.ndarray,
    ks: np.ndarray,
    gs: np.ndarray,
    bs: np.ndarray,
    action: DriftAction,
) -> np.ndarray:
    """Predict [P, N] noiseless observations for all particles under ``action``."""
    p_vec = np.array([float(f) for f in action.forces], dtype=np.float64)
    d = p_vec[None, :] / ks  # [P, N]
    q = d @ k_mat.T          # [P, N]
    v = np.clip(q, 0.0, float(model.s_max))
    return gs[:, None] * v + bs[:, None]


def _update_particle_weights(
    model: DriftArrayModel,
    k_mat: np.ndarray,
    ks: np.ndarray,
    gs: np.ndarray,
    bs: np.ndarray,
    log_w: np.ndarray,
    obs: DriftObservation,
) -> np.ndarray:
    """Soft box-likelihood update for particle posterior."""
    preds = _predict_particles_batch(model, k_mat, ks, gs, bs, obs.action)
    y_obs = np.array([float(v) for v in obs.y], dtype=np.float64)
    rhos = np.array([float(obs.rho_for_channel(ch)) for ch in range(model.dim)], dtype=np.float64)
    tols = float(model.delta_noise) + gs[:, None] * rhos[None, :]
    excess = np.maximum(0.0, np.abs(preds - y_obs[None, :]) - tols)
    sigma_soft = max(float(model.delta_noise), 0.02)
    ll = -0.5 * np.sum((excess / sigma_soft) ** 2, axis=1)
    new_lw = log_w + ll
    new_lw -= np.max(new_lw)
    return new_lw


def _bald_score_action(
    model: DriftArrayModel,
    k_mat: np.ndarray,
    ks: np.ndarray,
    gs: np.ndarray,
    bs: np.ndarray,
    weights: np.ndarray,
    action: DriftAction,
    rho_provider: RhoProvider | None,
) -> float:
    """Approximate BALD / EIG score: 0.5 * sum_c log(1 + Var(y_c) / sigma_eff_c^2)."""
    preds = _predict_particles_batch(model, k_mat, ks, gs, bs, action)
    mean_y = np.sum(weights[:, None] * preds, axis=0)
    var_y = np.sum(weights[:, None] * (preds - mean_y[None, :]) ** 2, axis=0)

    rhos_f = rho_provider(action) if rho_provider is not None else None
    rhos = (
        np.array([float(r) for r in rhos_f], dtype=np.float64)
        if rhos_f is not None
        else np.zeros(model.dim, dtype=np.float64)
    )
    mean_g = float(np.sum(weights * gs))
    sigma_eff = np.maximum(float(model.delta_noise) + mean_g * rhos, 1e-4)
    return float(0.5 * np.sum(np.log1p(var_y / (sigma_eff ** 2))))


def run_exploration_strategy(
    strategy: StrategyName,
    model: DriftArrayModel,
    oracle: ObservationOracle,
    candidate_actions: Sequence[DriftAction],
    true_k1: float,
    max_steps: int = 4,
    seed: int = 0,
    rho_provider: RhoProvider | None = None,
) -> StrategyTrialResult:
    """Run one active exploration strategy under budget ``max_steps`` with exact Fraction certification."""
    t0 = time.perf_counter()
    stats = ReparamSolverStats()
    rng = random.Random(seed)

    history: list[DriftObservation] = []
    actions_taken: list[DriftAction] = []
    visited: set[DriftAction] = set()

    # Particle filter state for Bayesian EIG/BALD
    k_mat = np.array([[float(v) for v in row] for row in model.coupling_matrix], dtype=np.float64)
    if strategy == "bayesian_eig_bald":
        ks_p, gs_p, bs_p = _sample_prior_particles(model, num_particles=240, seed=seed + 997)
        log_w = np.zeros(240, dtype=np.float64)
    else:
        ks_p = gs_p = bs_p = log_w = np.empty(0)

    prior_scale_witness = _build_prior_scale_invariant_witness(model)
    use_outer_t = strategy == "wcd_outer_t"
    outer_t_stats = LPStats()

    def _solve_inner(hist: Sequence[DriftObservation]):
        if use_outer_t:
            return sequential_drift_set_inversion(model, hist, num_t_slices=8, stats=outer_t_stats)
        return reparam_drift_set_inversion(model, hist, stats=stats)

    cur_res = _solve_inner(history)

    for _step in range(1, max_steps + 1):
        if cur_res.status == CertStatus.SEPARATED:
            break

        pool = [u for u in candidate_actions if u not in visited]
        if not pool:
            pool = list(candidate_actions)
        if not pool:
            break

        if strategy == "random_uniform":
            chosen = rng.choice(pool)

        elif strategy == "bayesian_eig_bald":
            w_norm = np.exp(log_w)
            w_sum = float(np.sum(w_norm))
            w_norm = w_norm / w_sum if w_sum > 0 else np.full_like(w_norm, 1.0 / len(w_norm))
            scored = sorted(
                (
                    (_bald_score_action(model, k_mat, ks_p, gs_p, bs_p, w_norm, u, rho_provider), idx, u)
                    for idx, u in enumerate(pool)
                ),
                key=lambda item: (-item[0], item[1]),
            )
            chosen = scored[0][2]

        elif strategy in ("worst_case_diameter", "wcd_reparam_milp", "wcd_outer_t"):
            # Evaluate every candidate u in pool against current extremal feasible worlds
            probe_worlds: list[DriftWorldState] = []
            if cur_res.collision_witness is not None:
                probe_worlds = [cur_res.collision_witness.world_a, cur_res.collision_witness.world_b]
            elif prior_scale_witness is not None:
                probe_worlds = [prior_scale_witness.world_a, prior_scale_witness.world_b]

            best_u = pool[0]
            best_worst_w = float("inf")
            for u in pool:
                rho_ov = rho_provider(u) if rho_provider is not None else None
                worst_w_u = 0.0
                for pw in probe_worlds:
                    y_sim = model.forward_exact(pw, u)
                    sim_obs = DriftObservation(action=u, y=y_sim, rho_signal_override=rho_ov)
                    sim_res = _solve_inner(tuple(history) + (sim_obs,))
                    w_sim = (
                        float(sim_res.k1_interval[1] - sim_res.k1_interval[0])
                        if sim_res.k1_interval is not None
                        else float(model.k_max - model.k_min)
                    )
                    if w_sim > worst_w_u:
                        worst_w_u = w_sim
                if worst_w_u < best_worst_w:
                    best_worst_w = worst_w_u
                    best_u = u
            chosen = best_u

        elif strategy == "ceg_reparam_milp":
            if not history and prior_scale_witness is not None:
                active_w: DriftCollisionWitness | None = prior_scale_witness
            elif cur_res.collision_witness is not None:
                active_w = cur_res.collision_witness
            else:
                active_w = prior_scale_witness

            if active_w is not None:
                scored = sorted(
                    (
                        (_pair_output_separation_float(model, active_w, u), idx, u)
                        for idx, u in enumerate(pool)
                    ),
                    key=lambda item: (-item[0], item[1]),
                )
                chosen = scored[0][2]
            else:
                chosen = pool[0]
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

        visited.add(chosen)
        obs_new = oracle(chosen)
        history.append(obs_new)
        actions_taken.append(chosen)

        if strategy == "bayesian_eig_bald":
            log_w = _update_particle_weights(model, k_mat, ks_p, gs_p, bs_p, log_w, obs_new)

        cur_res = _solve_inner(history)

    elapsed = time.perf_counter() - t0
    k1_int = cur_res.k1_interval
    k1_w = float(k1_int[1] - k1_int[0]) if k1_int is not None else None
    covers = k1_int is not None and float(k1_int[0]) <= true_k1 <= float(k1_int[1])
    total_calls = outer_t_stats.lp_calls if use_outer_t else stats.total_calls

    return StrategyTrialResult(
        strategy=strategy,
        final_status=cur_res.status,
        steps_taken=len(actions_taken),
        k1_interval=k1_int,
        k1_width_float=k1_w,
        covers_true_k1=covers,
        solver_calls=total_calls,
        elapsed_seconds=elapsed,
        actions_taken=tuple(actions_taken),
    )
