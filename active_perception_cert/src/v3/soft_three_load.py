"""AP-v3.0 Three-Load Closed-Form ``soft_rational`` Inversion (V3-T4).

For single-taxel loads p_1 < p_2 < p_3 with linear coupling factor a_eff = 1 - c
(or general effective compliance ratio alpha = a_eff / k_1),
    y_m = g * (S * alpha * p_m) / (S + alpha * p_m) + b + e_m,  |e_m| <= delta.

Defining r = S / alpha = S * k_1 / a_eff:
    R = ((y_2 - y_1) / (y_3 - y_2)) * ((p_3 - p_2) / (p_2 - p_1)) = (r + p_3) / (r + p_1)
    => r = (p_3 - R * p_1) / (R - 1)
    => k_1 = a_eff * r / S.

All noiseless and noisy interval propagations use pure ``fractions.Fraction``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ThreeLoadSoftResult:
    feasible: bool
    r_interval: tuple[Fraction, Fraction] | None
    k1_interval: tuple[Fraction, Fraction] | None
    k1_width_float: float | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "feasible": self.feasible,
            "r_interval": [str(v) for v in self.r_interval] if self.r_interval else None,
            "k1_interval": [str(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_interval_float": [float(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_width_float": round(self.k1_width_float, 6) if self.k1_width_float is not None else None,
            "reason": self.reason,
        }


def invert_three_load_soft_rational_exact(
    p1: Fraction,
    p2: Fraction,
    p3: Fraction,
    y1: Fraction,
    y2: Fraction,
    y3: Fraction,
    a_eff: Fraction,
    s_sat: Fraction,
    delta_noise: Fraction,
    k_min: Fraction,
    k_max: Fraction,
) -> ThreeLoadSoftResult:
    """Exact Fraction closed-form 3-load inversion with bounded noise interval propagation."""
    if not (Fraction(0) < p1 < p2 < p3):
        return ThreeLoadSoftResult(False, None, None, None, "Requires 0 < p1 < p2 < p3")

    d21_nom = y2 - y1
    d32_nom = y3 - y2
    two_delta = Fraction(2) * delta_noise
    d21_lo, d21_hi = d21_nom - two_delta, d21_nom + two_delta
    d32_lo, d32_hi = d32_nom - two_delta, d32_nom + two_delta

    if d21_lo <= 0 or d32_lo <= 0:
        return ThreeLoadSoftResult(
            True,
            None,
            (k_min, k_max),
            float(k_max - k_min),
            "Noise swamps adjacent load differences (d21_lo <= 0 or d32_lo <= 0)",
        )

    scale = (p3 - p2) / (p2 - p1)
    r_ratio_lo = (d21_lo / d32_hi) * scale
    r_ratio_hi = (d21_hi / d32_lo) * scale

    if r_ratio_lo <= Fraction(1):
        # Upper R > 1 gives lower bound on r; R <= 1 corresponds to r -> infinity (k1 -> k_max)
        if r_ratio_hi <= Fraction(1):
            return ThreeLoadSoftResult(True, None, (k_min, k_max), float(k_max - k_min), "R_hi <= 1: uninformative")
        r_lo = (p3 - r_ratio_hi * p1) / (r_ratio_hi - Fraction(1))
        r_hi = (k_max * s_sat) / a_eff
    else:
        # r(R) = (p3 - R*p1)/(R - 1) is strictly decreasing in R > 1
        r_lo = (p3 - r_ratio_hi * p1) / (r_ratio_hi - Fraction(1))
        r_hi = (p3 - r_ratio_lo * p1) / (r_ratio_lo - Fraction(1))

    k1_lo = max(k_min, (a_eff * r_lo) / s_sat)
    k1_hi = min(k_max, (a_eff * r_hi) / s_sat)
    if k1_lo > k1_hi:
        return ThreeLoadSoftResult(False, (r_lo, r_hi), None, None, "Empty k1 interval")

    return ThreeLoadSoftResult(
        True,
        (r_lo, r_hi),
        (k1_lo, k1_hi),
        float(k1_hi - k1_lo),
        f"Exact 3-load soft_rational interval k1 in [{k1_lo}, {k1_hi}]",
    )
