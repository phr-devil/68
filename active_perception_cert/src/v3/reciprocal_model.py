"""AP-v3.0 Maxwell-Betti Reciprocal Spring Network & Correlated Residual Model.

Energy-consistent physical model:
    A(x, c) = diag(x) + L(c)     (L(c) >= 0 symmetric graph Laplacian)
    d = A(x, c)^{-1} p           (Maxwell-Betti reciprocal compliance, symmetric PD)
    E_mech = 1/2 * p^T A(x, c)^{-1} p   (exact quasistatic elastic mechanical work)

Supports 4 control/sensing modalities:
1. ``force_indep``       : apply p, observe clipped displacement clip(d, 0, S)
2. ``disp_no_total_f``   : apply rigid uniform displacement u_d * 1, observe clipped d (blind to x!)
3. ``disp_with_total_f`` : apply rigid uniform displacement u_d * 1, observe total reaction F = 1^T A(x,c) d = u_d * sum(x)
4. ``mixed``             : apply u_d on subset + force on remainder, observe force/displacement

Also supports correlated latent residual envelopes:
    r_t = Phi(p_t) @ xi + r_rem,   ||xi||_inf <= Xi, ||r_rem||_inf <= delta_rem
vs conservative independent box envelopes.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Sequence

import numpy as np

from src.models import to_fraction

ControlMode = Literal["force_indep", "disp_no_total_f", "disp_with_total_f", "mixed"]


@dataclass(frozen=True)
class ReciprocalSpringNetwork:
    """N-node Maxwell-Betti reciprocal spring network A(x, c) = diag(x) + L(c)."""

    dim: int
    c: Fraction
    s_max: Fraction = Fraction(1)
    gain: Fraction = Fraction(1)
    bias: Fraction = Fraction(0)

    def laplacian_matrix(self) -> np.ndarray:
        """Symmetric 1D-chain graph Laplacian L(c) >= 0 with coupling stiffness c >= 0."""
        n = self.dim
        c_f = float(self.c)
        l_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            if i > 0:
                l_mat[i, i] += c_f
                l_mat[i, i - 1] = -c_f
            if i + 1 < n:
                l_mat[i, i] += c_f
                l_mat[i, i + 1] = -c_f
        return l_mat

    def stiffness_matrix(self, k_vec: Sequence[float]) -> np.ndarray:
        """A(x, c) = diag(x) + L(c), symmetric positive definite for x > 0, c >= 0."""
        return np.diag(np.array(k_vec, dtype=np.float64)) + self.laplacian_matrix()

    def displacement_and_work(
        self, k_vec: Sequence[float], forces: Sequence[float]
    ) -> tuple[np.ndarray, float]:
        """Compute d = A(x, c)^{-1} p and elastic mechanical work 0.5 * p^T d."""
        a_mat = self.stiffness_matrix(k_vec)
        p = np.array(forces, dtype=np.float64)
        d = np.linalg.solve(a_mat, p)
        e_mech = 0.5 * float(np.dot(p, d))
        return (d, e_mech)

    def observe(
        self,
        k_vec: Sequence[float],
        control_mode: ControlMode,
        cmd: Sequence[float],
        gain: float | None = None,
        bias: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (noiseless observation vector, mechanical work E_mech)."""
        g = float(self.gain) if gain is None else gain
        b = float(self.bias) if bias is None else bias
        s_sat = float(self.s_max)
        a_mat = self.stiffness_matrix(k_vec)

        if control_mode == "force_indep":
            p = np.array(cmd, dtype=np.float64)
            d = np.linalg.solve(a_mat, p)
            e_mech = 0.5 * float(np.dot(p, d))
            v = np.clip(d, 0.0, s_sat)
            return (g * v + b, e_mech)

        if control_mode == "disp_no_total_f":
            u_d = float(cmd[0])
            d = np.full(self.dim, u_d, dtype=np.float64)
            p = a_mat @ d
            e_mech = 0.5 * float(np.dot(p, d))
            v = np.clip(d, 0.0, s_sat)
            return (g * v + b, e_mech)

        if control_mode == "disp_with_total_f":
            u_d = float(cmd[0])
            d = np.full(self.dim, u_d, dtype=np.float64)
            p = a_mat @ d
            e_mech = 0.5 * float(np.dot(p, d))
            # Observe clipped displacement + total reaction force F_tot = 1^T p = u_d * sum(k)
            f_tot = float(np.sum(p))
            v = np.clip(d, 0.0, s_sat)
            obs = np.concatenate([g * v + b, [g * min(f_tot, s_sat * 10.0) + b]])
            return (obs, e_mech)

        if control_mode == "mixed":
            # cmd[0] = prescribed displacement on taxel 0, cmd[1] = prescribed force on taxel 1
            # Solve A[1,1]*d1 + A[1,0]*d0 = p1 => d1 = (p1 - A[1,0]*d0)/A[1,1], then p0 = A[0,0]*d0 + A[0,1]*d1
            d0 = float(cmd[0])
            p1 = float(cmd[1])
            d1 = (p1 - a_mat[1, 0] * d0) / a_mat[1, 1]
            p0 = a_mat[0, 0] * d0 + a_mat[0, 1] * d1
            d = np.array([d0, d1], dtype=np.float64)
            p = np.array([p0, p1], dtype=np.float64)
            e_mech = 0.5 * float(np.dot(p, d))
            # Observe reaction force p0 (scaled) and clipped displacement d1
            obs = np.array([g * min(max(p0, 0.0), s_sat * 10.0) + b, g * np.clip(d1, 0.0, s_sat) + b])
            return (obs, e_mech)

        raise ValueError(f"Unknown control_mode: {control_mode!r}")


@dataclass(frozen=True)
class CorrelatedResidualEnvelope:
    """Correlated latent residual model r_t = Phi(p_t) @ xi + r_rem,t."""

    xi_bound: float
    delta_rem: float

    def phi_matrix(self, forces: Sequence[float]) -> np.ndarray:
        """Rank-1 shared latent load-coupling sensitivity Phi(p_t) [N, 1]."""
        p = np.array(forces, dtype=np.float64)
        return (0.04 * p)[:, None]

    def indep_box_radius(self, forces: Sequence[float]) -> np.ndarray:
        """Conservative independent channel box radius |Phi(p_t)| * xi_bound + delta_rem."""
        phi = np.abs(self.phi_matrix(forces)).sum(axis=1)
        return phi * self.xi_bound + self.delta_rem
