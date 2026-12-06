"""Stage 2 Sequential Set Inversion under Unknown Static Calibration Drift (LESSON-AP-02).

Architecture (strictly obeying LESSON-AP-02):
- NEVER eliminates beta = b/g independently per step/channel (avoids zero-denominator
  blowup when y_a ~= y_b and preserves the exact coupling beta in [-B*t, B*t]).
- Uses outer 1D splitting over inverse gain t = 1/g in [1/g_max, 1/g_min].
- On each t-interval [t_lo, t_hi], first computes the exact Fraction intersection
  interval [beta_L, beta_U] jointly from beta in [-B*t, B*t] and all observation
  bounds, pruning infeasible t-slices with zero LP calls.
- On surviving (t-slice, saturation-mode) cells, uses HiGHS LP only to propose
  Farkas infeasibility duals, s_1 min/max dual bounds, and candidate extremal
  worlds. Every final enclosure and verdict is verified independently by
  ``src.verify`` in exact ``fractions.Fraction`` arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from src.models import (
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.verify import (
    CertStatus,
    DriftCollisionWitness,
    DriftTSliceProof,
    VerificationReport,
    build_drift_t_slice_system_exact,
    enumerate_drift_sat_modes,
    verify_drift_collision_witness,
    verify_drift_t_split_k1_enclosure,
)

from .set_inversion import (
    LPStats,
    _extract_nonneg_dual,
    _solve_phase1_feasibility,
    _system_to_numpy,
)


@dataclass(frozen=True)
class SequentialDriftInversionResult:
    """Verified output of LESSON-AP-02 outer-t sequential set inversion."""

    report: VerificationReport
    k1_interval: tuple[Fraction, Fraction] | None
    t_slices_total: int
    t_slices_beta_pruned: int
    collision_witness: DriftCollisionWitness | None
    lp_calls: int

    @property
    def status(self) -> CertStatus:
        return self.report.status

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
            "t_slices_total": self.t_slices_total,
            "t_slices_beta_pruned": self.t_slices_beta_pruned,
            "collision_witness": (
                self.collision_witness.to_dict()
                if self.collision_witness is not None
                else None
            ),
            "lp_calls": self.lp_calls,
        }


def _build_outer_t_partition(
    model: DriftArrayModel,
    num_t_slices: int,
    gain_hint: tuple[Fraction, Fraction] | None = None,
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Build exact Fraction partition covering [1/g_max, 1/g_min].

    When ``gain_hint = (g_lo, g_hi)`` is supplied (e.g., from Tier-0 dual-anchor
    bounds), exact inverse-gain cut points ``1/g_hi`` and ``1/g_lo`` are inserted
    and the active region ``[1/g_hi, 1/g_lo]`` is subdivided into ``num_t_slices``
    slices while still covering the full exterior ``[1/g_max, 1/g_hi]`` and
    ``[1/g_lo, 1/g_min]`` so the independent verifier checks the complete domain.
    """
    t_min = model.t_min_inv_gain
    t_max = model.t_max_inv_gain
    if t_min == t_max:
        return ((t_min, t_max),)

    slices: list[tuple[Fraction, Fraction]] = []
    if gain_hint is not None and gain_hint[0] <= gain_hint[1]:
        t_active_lo = max(t_min, Fraction(1) / gain_hint[1])
        t_active_hi = min(t_max, Fraction(1) / gain_hint[0])
        if t_min < t_active_lo:
            slices.append((t_min, t_active_lo))
        if t_active_lo < t_active_hi:
            for i in range(num_t_slices):
                a = t_active_lo + (t_active_hi - t_active_lo) * Fraction(i, num_t_slices)
                b = t_active_lo + (t_active_hi - t_active_lo) * Fraction(i + 1, num_t_slices)
                slices.append((a, b))
        elif t_active_lo == t_active_hi:
            slices.append((t_active_lo, t_active_hi))
        if t_active_hi < t_max:
            slices.append((t_active_hi, t_max))
        return tuple(slices)

    for i in range(num_t_slices):
        a = t_min + (t_max - t_min) * Fraction(i, num_t_slices)
        b = t_min + (t_max - t_min) * Fraction(i + 1, num_t_slices)
        slices.append((a, b))
    return tuple(slices)


def _x_to_drift_world(
    x_vec: np.ndarray,
    model: DriftArrayModel,
    t_lo: Fraction,
    t_hi: Fraction,
) -> DriftWorldState | None:
    """Convert LP solution (t, beta, s_1, ..., s_N) into an exact DriftWorldState."""
    t_val = min(max(Fraction(float(x_vec[0])), t_lo), t_hi)
    if t_val <= 0:
        return None
    g_val = Fraction(1) / t_val
    if g_val < model.g_min:
        g_val = model.g_min
    elif g_val > model.g_max:
        g_val = model.g_max
    t_eff = Fraction(1) / g_val

    beta_val = Fraction(float(x_vec[1]))
    b_val = beta_val / t_eff
    if b_val < -model.bias_bound:
        b_val = -model.bias_bound
    elif b_val > model.bias_bound:
        b_val = model.bias_bound

    ks: list[Fraction] = []
    for j in range(model.dim):
        s_val = Fraction(float(x_vec[2 + j]))
        if s_val < model.s_min_compliance:
            s_val = model.s_min_compliance
        elif s_val > model.s_max_compliance:
            s_val = model.s_max_compliance
        if s_val <= 0:
            return None
        ks.append(Fraction(1) / s_val)

    return DriftWorldState(stiffnesses=tuple(ks), gain=g_val, bias=b_val)


def _world_satisfies_history_exact(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    world: DriftWorldState,
) -> bool:
    if not model.contains_world_exact(world):
        return False
    for obs in history:
        y_pred = model.forward_exact(world, obs.action)
        for ch in range(model.dim):
            tol = model.delta_noise + world.gain * obs.rho_for_channel(ch)
            if abs(y_pred[ch] - obs.y[ch]) > tol:
                return False
    return True


def sequential_drift_set_inversion(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    num_t_slices: int = 8,
    gain_hint: tuple[Fraction, Fraction] | None = None,
    stats: LPStats | None = None,
) -> SequentialDriftInversionResult:
    """Run LESSON-AP-02 outer-t splitting sequential set inversion with exact Fraction verification."""
    local_stats = stats if stats is not None else LPStats()
    start_calls = local_stats.lp_calls

    t_slices = _build_outer_t_partition(model, num_t_slices=num_t_slices, gain_hint=gain_hint)
    sat_modes_list = enumerate_drift_sat_modes(model, history)

    n = model.dim
    neg_s1 = (Fraction(0), Fraction(0), Fraction(-1)) + (Fraction(0),) * (n - 1)
    pos_s1 = (Fraction(0), Fraction(0), Fraction(1)) + (Fraction(0),) * (n - 1)
    c_min_s1 = np.zeros(2 + n, dtype=np.float64)
    c_min_s1[2] = 1.0
    c_max_s1 = np.zeros(2 + n, dtype=np.float64)
    c_max_s1[2] = -1.0

    slice_proofs: list[DriftTSliceProof] = []
    beta_pruned_count = 0
    candidate_worlds: list[DriftWorldState] = []

    for t_lo, t_hi in t_slices:
        for modes in sat_modes_list:
            sys_m = build_drift_t_slice_system_exact(model, history, t_lo, t_hi, modes)
            if sys_m.trivially_infeasible:
                beta_pruned_count += 1
                continue

            is_feas, infeas_proof, x_feas = _solve_phase1_feasibility(sys_m, local_stats)
            if not is_feas and infeas_proof is not None:
                slice_proofs.append(
                    DriftTSliceProof(
                        t_lo=t_lo,
                        t_hi=t_hi,
                        sat_modes=modes,
                        infeasibility_proof=infeas_proof,
                    )
                )
                continue

            a_ub, b_ub, bounds = _system_to_numpy(sys_m)
            m_rows = len(sys_m.rows)

            local_stats.lp_calls += 1
            res_min = linprog(c_min_s1, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            s1_min_proof = (
                _extract_nonneg_dual(res_min, m_rows, system=sys_m, objective=neg_s1)
                if res_min.success
                else None
            )

            local_stats.lp_calls += 1
            res_max = linprog(c_max_s1, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            s1_max_proof = (
                _extract_nonneg_dual(res_max, m_rows, system=sys_m, objective=pos_s1)
                if res_max.success
                else None
            )

            # Collect exact-Fraction feasible extremal worlds (pulling slightly toward x_feas if on float boundary)
            for res_cand in (res_min, res_max):
                if res_cand.success and res_cand.x is not None:
                    for eps_pull in (0.0, 1e-12, 1e-9, 1e-6, 1e-4):
                        x_try = (
                            res_cand.x
                            if x_feas is None or eps_pull == 0.0
                            else (1.0 - eps_pull) * res_cand.x + eps_pull * x_feas
                        )
                        w = _x_to_drift_world(x_try, model, t_lo, t_hi)
                        if w is not None and _world_satisfies_history_exact(model, history, w):
                            candidate_worlds.append(w)
                            break

            slice_proofs.append(
                DriftTSliceProof(
                    t_lo=t_lo,
                    t_hi=t_hi,
                    sat_modes=modes,
                    s1_min_proof=s1_min_proof,
                    s1_max_proof=s1_max_proof,
                )
            )

    # Independent pure-stdlib Fraction verification of the full outer-t cover
    enclosure_rep, k1_interval = verify_drift_t_split_k1_enclosure(
        model, history, t_slices, slice_proofs
    )

    if enclosure_rep.status == CertStatus.SEPARATED:
        return SequentialDriftInversionResult(
            report=enclosure_rep,
            k1_interval=k1_interval,
            t_slices_total=len(t_slices),
            t_slices_beta_pruned=beta_pruned_count,
            collision_witness=None,
            lp_calls=local_stats.lp_calls - start_calls,
        )

    # If not certified SEPARATED, test extremal candidate worlds for a verified COLLISION
    if len(candidate_worlds) >= 2:
        sorted_w = sorted(candidate_worlds, key=lambda w: w.stiffnesses[0])
        w_min, w_max = sorted_w[0], sorted_w[-1]
        cand_witness = DriftCollisionWitness(world_a=w_min, world_b=w_max)
        w_rep = verify_drift_collision_witness(model, history, (), cand_witness)
        if w_rep.status == CertStatus.COLLISION:
            return SequentialDriftInversionResult(
                report=w_rep,
                k1_interval=k1_interval,
                t_slices_total=len(t_slices),
                t_slices_beta_pruned=beta_pruned_count,
                collision_witness=cand_witness,
                lp_calls=local_stats.lp_calls - start_calls,
            )

    return SequentialDriftInversionResult(
        report=enclosure_rep,
        k1_interval=k1_interval,
        t_slices_total=len(t_slices),
        t_slices_beta_pruned=beta_pruned_count,
        collision_witness=None,
        lp_calls=local_stats.lp_calls - start_calls,
    )
