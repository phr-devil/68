"""AP-v3.0 Full 4x4 Coupling Sensitivity H(c) Analysis (V3-T3).

For the 2-taxel 2-step system under background preload p_min > 0:
    p_0 = (F_0 - p_min, p_min),   p_1 = (F_1 - p_min, p_min)
with ch1 saturated at step 0 (v_{0,1} = S) and linear elsewhere:
    y_{0,1} = g*S + b
    y_{0,2} = c*(F_0 - p_min)*q_1 + (1-c)*p_min*q_2 + b
    y_{1,1} = (1-c)*(F_1 - p_min)*q_1 + c*p_min*q_2 + b
    y_{1,2} = c*(F_1 - p_min)*q_1 + (1-c)*p_min*q_2 + b

in variables x = (q_1, q_2, g, b), the full 4x4 Jacobian / observation matrix is:
    H(c) = [[ 0,                0,              S, 1 ],
            [ c*(F0-pmin),      (1-c)*pmin,     0, 1 ],
            [ (1-c)*(F1-pmin),  c*pmin,         0, 1 ],
            [ c*(F1-pmin),      (1-c)*pmin,     0, 1 ]]
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .v3_verifier import exact_det_4x4


@dataclass(frozen=True)
class SensitivityMetrics4x4:
    c: Fraction
    det_exact: Fraction
    abs_det_float: float
    sigma_min_raw: float
    sigma_min_normalized: float
    cond_normalized: float

    def to_dict(self) -> dict[str, object]:
        return {
            "c_frac": str(self.c),
            "c_float": round(float(self.c), 6),
            "det_exact": str(self.det_exact),
            "abs_det_float": round(self.abs_det_float, 8),
            "sigma_min_raw": round(self.sigma_min_raw, 8),
            "sigma_min_normalized": round(self.sigma_min_normalized, 8),
            "cond_normalized": round(self.cond_normalized, 6),
        }


def build_H_matrix_exact(
    c: Fraction,
    f0: Fraction,
    f1: Fraction,
    p_min: Fraction,
    s_sat: Fraction,
) -> tuple[tuple[Fraction, ...], ...]:
    """Build exact 4x4 observation matrix H(c) wrt (q_1, q_2, g, b)."""
    one_m_c = Fraction(1) - c
    zero = Fraction(0)
    one = Fraction(1)
    return (
        (zero, zero, s_sat, one),
        (c * (f0 - p_min), one_m_c * p_min, zero, one),
        (one_m_c * (f1 - p_min), c * p_min, zero, one),
        (c * (f1 - p_min), one_m_c * p_min, zero, one),
    )


def analyze_H_sensitivity(
    c: Fraction,
    f0: Fraction,
    f1: Fraction,
    p_min: Fraction,
    s_sat: Fraction,
) -> SensitivityMetrics4x4:
    """Compute exact Fraction det(H(c)), sigma_min, and column-normalized cond(H(c))."""
    h_exact = build_H_matrix_exact(c, f0, f1, p_min, s_sat)
    det_ex = exact_det_4x4(h_exact)

    h_np = np.array([[float(v) for v in row] for row in h_exact], dtype=np.float64)
    svals_raw = np.linalg.svd(h_np, compute_uv=False)
    sigma_min_raw = float(svals_raw[-1])

    # Column-normalized H_norm (removes arbitrary unit scaling across q_1, q_2, g, b)
    col_norms = np.linalg.norm(h_np, axis=0)
    col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    h_norm = h_np / col_norms[None, :]
    svals_norm = np.linalg.svd(h_norm, compute_uv=False)
    sigma_min_norm = float(svals_norm[-1])
    cond_norm = float(svals_norm[0] / max(sigma_min_norm, 1e-15))

    return SensitivityMetrics4x4(
        c=c,
        det_exact=det_ex,
        abs_det_float=abs(float(det_ex)),
        sigma_min_raw=sigma_min_raw,
        sigma_min_normalized=sigma_min_norm,
        cond_normalized=cond_norm,
    )
