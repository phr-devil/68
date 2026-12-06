"""Stage 7 Smooth Soft-Saturation (``soft_rational``) Outer-Envelope Solver.

For ``phi_S(z) = S * z / (S + z)`` (concave, strictly increasing on z >= 0),
we construct a 100% sound exact-Fraction piecewise-linear outer envelope in
outer-t coordinates (t = 1/g, beta = b/g, s_1..s_N):
- Upper bound: family of exact rational tangents phi_S(z) <= phi_S(z_m) + phi_S'(z_m)*(z - z_m).
- Lower bound: exact rational secant on each sub-interval [z_a, z_b] of [z_min, z_max].

Every final [k1_lo, k1_hi] enclosure is verified in pure-stdlib ``fractions.Fraction``
via Neumaier-Shcherbina dual bounds (Zero False Safety).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from src.models import (
    DriftArrayModel,
    DriftObservation,
    SaturationOperator,
)
from src.verify import (
    CertStatus,
    ExactLinearSystem,
    VerificationReport,
    evaluate_neumaier_dual_bound_exact,
)

from .set_inversion import (
    LPStats,
    _extract_nonneg_dual,
    _solve_phase1_feasibility,
    _system_to_numpy,
)


def forward_soft_rational_exact(
    model: DriftArrayModel,
    stiffnesses: Sequence[Fraction],
    gain: Fraction,
    bias: Fraction,
    forces: Sequence[Fraction],
) -> tuple[Fraction, ...]:
    """Exact rational forward evaluation under phi_S(z) = S * z / (S + z)."""
    sat = SaturationOperator(s_min=Fraction(0), s_max=model.s_max, mode="soft_rational")
    d = tuple(p / k for p, k in zip(forces, stiffnesses))
    q = tuple(
        sum((k_ij * d_j for k_ij, d_j in zip(row, d)), Fraction(0))
        for row in model.coupling_matrix
    )
    return tuple(gain * sat.apply_scalar_exact(qi) + bias for qi in q)


def _phi_and_deriv_exact(s_max: Fraction, z: Fraction) -> tuple[Fraction, Fraction]:
    """Exact rational value and derivative of phi_S(z) = S*z / (S + z)."""
    denom = s_max + z
    val = (s_max * z) / denom
    deriv = (s_max * s_max) / (denom * denom)
    return (val, deriv)


@dataclass(frozen=True)
class SoftSatResult:
    """Verified k1 enclosure for smooth soft_rational saturation."""

    status: CertStatus
    k1_interval: tuple[Fraction, Fraction] | None
    k1_width_float: float | None
    lp_calls: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "k1_interval": [str(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_interval_float": [float(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_width_float": round(self.k1_width_float, 6) if self.k1_width_float is not None else None,
            "lp_calls": self.lp_calls,
            "reason": self.reason,
        }


def solve_soft_rational_outer_envelope(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    num_t_slices: int = 8,
    num_z_pieces: int = 4,
    num_tangents: int = 4,
    stats: LPStats | None = None,
) -> SoftSatResult:
    """Certify [k1_lo, k1_hi] under smooth soft_rational saturation via exact
    Fraction tangent+secant outer envelopes and Neumaier-Shcherbina dual verification.
    """
    local_stats = stats if stats is not None else LPStats()
    start_calls = local_stats.lp_calls
    n = model.dim
    s_max = model.s_max

    t_min = model.t_min_inv_gain
    t_max = model.t_max_inv_gain
    t_slices = [
        (
            t_min + (t_max - t_min) * Fraction(i, num_t_slices),
            t_min + (t_max - t_min) * Fraction(i + 1, num_t_slices),
        )
        for i in range(num_t_slices)
    ]

    # Precompute z-bounds [z_min, z_max] and piecewise sub-intervals per (obs, ch)
    slot_pieces: list[list[tuple[Fraction, Fraction]]] = []
    slot_a_rows: list[tuple[Fraction, ...]] = []
    slot_y_bounds: list[tuple[Fraction, Fraction]] = []

    for obs in history:
        for ch in range(n):
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n))
            z_lo = sum((v * model.s_min_compliance for v in a_row), Fraction(0))
            z_hi = sum((v * model.s_max_compliance for v in a_row), Fraction(0))
            slot_a_rows.append(a_row)
            slot_y_bounds.append((obs.y[ch] - model.delta_noise, obs.y[ch] + model.delta_noise))
            # Split wide z-intervals (e.g., high-force channels) into num_z_pieces
            if z_hi - z_lo > Fraction(1, 2) and num_z_pieces > 1:
                pieces = [
                    (
                        z_lo + (z_hi - z_lo) * Fraction(k, num_z_pieces),
                        z_lo + (z_hi - z_lo) * Fraction(k + 1, num_z_pieces),
                    )
                    for k in range(num_z_pieces)
                ]
            else:
                pieces = [(z_lo, z_hi)]
            slot_pieces.append(pieces)

    piece_combos = list(itertools.product(*slot_pieces))
    zero = Fraction(0)
    one = Fraction(1)
    zero_vec = (zero,) * (2 + n)
    neg_s1 = (zero, zero, Fraction(-1)) + (zero,) * (n - 1)
    pos_s1 = (zero, zero, one) + (zero,) * (n - 1)
    c_min_s1 = np.zeros(2 + n, dtype=np.float64)
    c_min_s1[2] = 1.0
    c_max_s1 = np.zeros(2 + n, dtype=np.float64)
    c_max_s1[2] = -1.0

    global_s1_lo: Fraction | None = None
    global_s1_hi: Fraction | None = None

    for t_lo, t_hi in t_slices:
        beta_lo = -model.bias_bound * t_hi
        beta_hi = model.bias_bound * t_hi
        for combo in piece_combos:
            rows: list[tuple[Fraction, ...]] = [
                (-model.bias_bound, one) + (zero,) * n,
                (-model.bias_bound, -one) + (zero,) * n,
            ]
            rhs: list[Fraction] = [zero, zero]

            for (za, zb), a_row, (y_lo, y_hi) in zip(combo, slot_a_rows, slot_y_bounds):
                # Sub-interval z in [za, zb]
                rows.append((zero, zero) + a_row)
                rhs.append(zb)
                rows.append((zero, zero) + tuple(-v for v in a_row))
                rhs.append(-za)

                # Secant lower bound: phi_S(z) >= phi(za) + slope*(z - za)
                # => y_hi*t - beta >= phi(za) + slope*(z - za)  <=>  -y_hi*t + beta + slope*z <= slope*za - phi(za)
                phi_a, _ = _phi_and_deriv_exact(s_max, za)
                phi_b, _ = _phi_and_deriv_exact(s_max, zb)
                slope = (phi_b - phi_a) / (zb - za) if zb > za else zero
                rows.append((-y_hi, one) + tuple(slope * v for v in a_row))
                rhs.append(slope * za - phi_a)

                # Tangent upper bounds at knots in [za, zb]:
                # y_lo*t - beta <= phi(zm) + dm*(z - zm)  <=>  y_lo*t - beta - dm*z <= phi(zm) - dm*zm
                knots = (
                    [za + (zb - za) * Fraction(m, num_tangents - 1) for m in range(num_tangents)]
                    if zb > za and num_tangents > 1
                    else [za]
                )
                for zm in knots:
                    phi_m, dm = _phi_and_deriv_exact(s_max, zm)
                    rows.append((y_lo, -one) + tuple(-dm * v for v in a_row))
                    rhs.append(phi_m - dm * zm)

            sys_m = ExactLinearSystem(
                rows=tuple(rows),
                rhs=tuple(rhs),
                lower=(t_lo, beta_lo) + (model.s_min_compliance,) * n,
                upper=(t_hi, beta_hi) + (model.s_max_compliance,) * n,
            )

            is_feas, inf_proof, _ = _solve_phase1_feasibility(sys_m, local_stats)
            if not is_feas and inf_proof is not None:
                ok_inf, bnd_inf, _ = evaluate_neumaier_dual_bound_exact(sys_m, zero_vec, inf_proof)
                if ok_inf and bnd_inf is not None and bnd_inf < 0:
                    continue

            a_ub, b_ub, bounds = _system_to_numpy(sys_m)
            m_rows = len(sys_m.rows)

            local_stats.lp_calls += 1
            res_min = linprog(c_min_s1, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            local_stats.lp_calls += 1
            res_max = linprog(c_max_s1, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

            if not (res_min.success and res_max.success):
                return SoftSatResult(
                    status=CertStatus.UNRESOLVED,
                    k1_interval=None,
                    k1_width_float=None,
                    lp_calls=local_stats.lp_calls - start_calls,
                    reason="LP failed on soft_rational outer-envelope cell",
                )

            p_min = _extract_nonneg_dual(res_min, m_rows, system=sys_m, objective=neg_s1)
            p_max = _extract_nonneg_dual(res_max, m_rows, system=sys_m, objective=pos_s1)
            ok_l, bnd_l, _ = evaluate_neumaier_dual_bound_exact(sys_m, neg_s1, p_min)
            ok_u, bnd_u, _ = evaluate_neumaier_dual_bound_exact(sys_m, pos_s1, p_max)
            if not ok_l or bnd_l is None or not ok_u or bnd_u is None:
                return SoftSatResult(
                    status=CertStatus.UNRESOLVED,
                    k1_interval=None,
                    k1_width_float=None,
                    lp_calls=local_stats.lp_calls - start_calls,
                    reason="Exact Neumaier dual evaluation failed",
                )

            s1_lo_loc = max(model.s_min_compliance, -bnd_l)
            s1_hi_loc = min(model.s_max_compliance, bnd_u)
            if s1_lo_loc > s1_hi_loc:
                continue
            if global_s1_lo is None or s1_lo_loc < global_s1_lo:
                global_s1_lo = s1_lo_loc
            if global_s1_hi is None or s1_hi_loc > global_s1_hi:
                global_s1_hi = s1_hi_loc

    if global_s1_lo is None or global_s1_hi is None:
        return SoftSatResult(
            status=CertStatus.SEPARATED,
            k1_interval=None,
            k1_width_float=0.0,
            lp_calls=local_stats.lp_calls - start_calls,
            reason="All soft_rational outer-envelope cells infeasible",
        )

    k1_lo = Fraction(1) / global_s1_hi
    k1_hi = Fraction(1) / global_s1_lo
    width = k1_hi - k1_lo
    status = CertStatus.SEPARATED if width <= model.two_tau else CertStatus.COLLISION
    return SoftSatResult(
        status=status,
        k1_interval=(k1_lo, k1_hi),
        k1_width_float=float(width),
        lp_calls=local_stats.lp_calls - start_calls,
        reason=f"Exact Fraction soft_rational tangent+secant envelope: k1 in [{k1_lo}, {k1_hi}] (width={float(width):.4f})",
    )
