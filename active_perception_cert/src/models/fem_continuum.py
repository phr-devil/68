"""Independent 2D Linear-Elasticity Continuum FEM Tactile Oracle (``scikit-fem``).

PURPOSE (Anti-Homologous Physical Stress Test):
    Provides a genuinely independent continuum mechanics forward model solving
    the 2D plane-stress Navier-Cauchy PDE ``-div(sigma(u)) = 0`` on a finite
    rectangular tissue slab with heterogeneous Young's modulus field ``E(x, y)``
    (soft elastic matrix + localized inclusions), clamped rigid bottom backing,
    free lateral boundaries, and finite-width top contact indenters.

    Unlike the nominal matrix model ``K(c) @ (p / k)``, the FEM response
    naturally exhibits state-dependent cross-taxel coupling, lateral boundary
    effects, and non-diagonal compliance interactions.

ISOLATION NOTE:
    This module depends on ``numpy`` and ``skfem`` and is intentionally NOT
    re-exported from ``src.models.__init__`` so that ``src.verify`` remains
    100% pure Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np
from skfem import (
    Basis,
    BilinearForm,
    ElementQuad1,
    ElementVector,
    FacetBasis,
    LinearForm,
    MeshQuad,
    enforce,
    solve,
)
from skfem.helpers import ddot, sym_grad, trace


@dataclass(frozen=True)
class FEMSpecimenConfig:
    """2D heterogeneous continuum slab geometry & material parameters."""

    lx: float = 2.0
    ly: float = 1.0
    nx: int = 24
    ny: int = 12
    nu: float = 0.35
    e_bg: float = 1.5
    patch1_center: float = 0.65
    patch2_center: float = 1.35
    patch_half_width: float = 0.15
    inclusion_y_min: float = 0.20


class ContinuumFEM2TaxelOracle:
    """2D plane-stress linear elasticity FEM solver for a 2-taxel tactile slab."""

    def __init__(self, cfg: FEMSpecimenConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else FEMSpecimenConfig()
        xs = np.linspace(0.0, self.cfg.lx, self.cfg.nx + 1)
        ys = np.linspace(0.0, self.cfg.ly, self.cfg.ny + 1)
        self.mesh = MeshQuad.init_tensor(xs, ys)
        self.elem = ElementVector(ElementQuad1())
        self.basis = Basis(self.mesh, self.elem)

        # Boundary facets: bottom clamped (y == 0), top loaded (y == ly)
        top_facets = self.mesh.facets_satisfying(lambda x: np.isclose(x[1], self.cfg.ly))
        self.fbasis_top = FacetBasis(self.mesh, self.elem, facets=top_facets)
        self.bottom_dofs = self.basis.get_dofs(lambda x: np.isclose(x[1], 0.0))

        # Pre-assemble unit downward traction RHS vectors for patch 1 and patch 2
        self._rhs_unit = (
            self._assemble_patch_traction(self.cfg.patch1_center),
            self._assemble_patch_traction(self.cfg.patch2_center),
        )
        # Pre-assemble patch-averaging linear functionals for vertical indentation (-u_y)
        self._avg_weights = (
            self._assemble_patch_average_weights(self.cfg.patch1_center),
            self._assemble_patch_average_weights(self.cfg.patch2_center),
        )

        # Calibrate homogeneous reference scale & nominal coupling at E1 = E2 = E_bg
        c_ref = self.compliance_matrix(self.cfg.e_bg, self.cfg.e_bg)
        # Normalize so that at homogeneous E = E_bg, row-sum of normalized compliance = 1 / E_bg
        row_sum_ref = 0.5 * ((c_ref[0, 0] + c_ref[0, 1]) + (c_ref[1, 0] + c_ref[1, 1]))
        self.norm_scale = row_sum_ref * self.cfg.e_bg
        self.c_nominal_float = float(
            0.5 * (c_ref[0, 1] / (c_ref[0, 0] + c_ref[0, 1]) + c_ref[1, 0] / (c_ref[1, 0] + c_ref[1, 1]))
        )
        self.c_nominal_fraction = Fraction(self.c_nominal_float).limit_denominator(100)

    def _assemble_patch_traction(self, x_center: float) -> np.ndarray:
        hw = self.cfg.patch_half_width
        width = 2.0 * hw

        @LinearForm
        def load_form(v, w):
            in_patch = (np.abs(w.x[0] - x_center) <= hw).astype(float)
            # Downward unit total force distributed over patch width
            return -(in_patch / width) * v[1]

        return load_form.assemble(self.fbasis_top)

    def _assemble_patch_average_weights(self, x_center: float) -> np.ndarray:
        hw = self.cfg.patch_half_width
        width = 2.0 * hw

        @LinearForm
        def avg_form(v, w):
            in_patch = (np.abs(w.x[0] - x_center) <= hw).astype(float)
            # Average downward displacement (-u_y) over contact patch
            return -(in_patch / width) * v[1]

        return avg_form.assemble(self.fbasis_top)

    def _youngs_modulus_field(self, e1: float, e2: float, x_coords: np.ndarray) -> np.ndarray:
        """Spatially heterogeneous Young's modulus E(x, y): soft matrix + 2 regional inclusions."""
        x = x_coords[0]
        y = x_coords[1]
        e_field = np.full_like(x, self.cfg.e_bg, dtype=np.float64)

        # Region 1 inclusion under taxel 1
        in_r1 = (x >= 0.25) & (x <= 1.00) & (y >= self.cfg.inclusion_y_min)
        # Region 2 inclusion under taxel 2
        in_r2 = (x > 1.00) & (x <= 1.75) & (y >= self.cfg.inclusion_y_min)
        e_field = np.where(in_r1, e1, e_field)
        e_field = np.where(in_r2, e2, e_field)
        return e_field

    def compliance_matrix(self, e1: float, e2: float) -> np.ndarray:
        """Assemble & solve 2D plane-stress FEM stiffness matrix for specimen (e1, e2).

        Returns raw 2x2 compliance matrix C_FEM where indentation w = C_FEM @ p.
        """
        nu = self.cfg.nu

        @BilinearForm
        def elasticity(u, v, w):
            e_val = self._youngs_modulus_field(e1, e2, w.x)
            # 2D plane-stress Lame parameters
            mu = e_val / (2.0 * (1.0 + nu))
            lam = (e_val * nu) / (1.0 - nu * nu)
            eps_u = sym_grad(u)
            eps_v = sym_grad(v)
            return 2.0 * mu * ddot(eps_u, eps_v) + lam * trace(eps_u) * trace(eps_v)

        k_mat = elasticity.assemble(self.basis)
        c_mat = np.zeros((2, 2), dtype=np.float64)
        for j in range(2):
            a_bc, b_bc = enforce(k_mat, self._rhs_unit[j], D=self.bottom_dofs)
            u_sol = solve(a_bc, b_bc)
            c_mat[0, j] = float(np.dot(self._avg_weights[0], u_sol))
            c_mat[1, j] = float(np.dot(self._avg_weights[1], u_sol))
        return c_mat

    def normalized_compliance_matrix(self, e1: float, e2: float) -> np.ndarray:
        """Return FEM compliance matrix normalized by homogeneous reference scale."""
        return self.compliance_matrix(e1, e2) / self.norm_scale

    def effective_stiffnesses(self, e1: float, e2: float) -> tuple[float, float]:
        """Effective local stiffnesses k_eff_i = (1 - c_nom) / C_norm_{ii}."""
        c_norm = self.normalized_compliance_matrix(e1, e2)
        diag_nom = 1.0 - self.c_nominal_float
        return (diag_nom / float(c_norm[0, 0]), diag_nom / float(c_norm[1, 1]))

    def forward_clipped_signal(
        self,
        e1: float,
        e2: float,
        forces: Sequence[float],
        s_max: float = 1.0,
    ) -> tuple[float, float]:
        """Compute clipped normalized FEM indentation clip(C_norm(e1, e2) @ p, 0, S)."""
        c_norm = self.normalized_compliance_matrix(e1, e2)
        p = np.array([float(forces[0]), float(forces[1])], dtype=np.float64)
        w = c_norm @ p
        return (
            float(np.clip(w[0], 0.0, s_max)),
            float(np.clip(w[1], 0.0, s_max)),
        )

    def forward_observation(
        self,
        e1: float,
        e2: float,
        gain: float,
        bias: float,
        forces: Sequence[float],
        s_max: float = 1.0,
        noise: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float]:
        """Full drifted & noisy FEM observation y = g * clip(w_FEM, 0, S) + b + e."""
        v = self.forward_clipped_signal(e1, e2, forces, s_max=s_max)
        return (
            gain * v[0] + bias + noise[0],
            gain * v[1] + bias + noise[1],
        )


@dataclass(frozen=True)
class ForceDependentMismatchEnvelope:
    """Exact-Fraction force-dependent continuum mismatch envelope.

    Supports two linear modes in ``p_t``:
    - ``isotropic``: ``rho_i(p_t) = gamma0 + gamma1 * ||p_t||_1``
    - ``per_channel``: ``rho_i(p_t) = gamma0 + gamma_diag * p_{t,i} + gamma_cross * sum_{j!=i} p_{t,j}``
      (exploits the physical fact that diagonal compliance defines ``k_eff_i``,
      so mismatch is concentrated on cross-taxel shear coupling).
    """

    gamma0: Fraction
    gamma1_diag: Fraction
    gamma1_cross: Fraction
    mode: str = "per_channel"

    def rho_for_action(self, forces: Sequence[Fraction]) -> tuple[Fraction, ...]:
        total_f = sum(forces, Fraction(0))
        if total_f == Fraction(0):
            return tuple(Fraction(0) for _ in forces)
        if self.mode == "isotropic":
            val = self.gamma0 + self.gamma1_cross * total_f
            return tuple(val for _ in forces)
        out: list[Fraction] = []
        for i, fi in enumerate(forces):
            cross_f = total_f - fi
            out.append(self.gamma0 + self.gamma1_diag * fi + self.gamma1_cross * cross_f)
        return tuple(out)

    def to_dict(self) -> dict[str, str]:
        return {
            "mode": self.mode,
            "gamma0": str(self.gamma0),
            "gamma1_diag": str(self.gamma1_diag),
            "gamma1_cross": str(self.gamma1_cross),
        }


def calibrate_force_dependent_envelopes(
    fem: ContinuumFEM2TaxelOracle,
    specimens: Sequence[tuple[float, float]],
    actions: Sequence[tuple[float, float]],
    s_max: float = 1.0,
) -> tuple[ForceDependentMismatchEnvelope, ForceDependentMismatchEnvelope]:
    """Calibrate outward-rounded exact-Fraction isotropic & per-channel linear envelopes
    covering all ``(specimen, action)`` pairs on the independent 2D FEM oracle.
    """
    import math

    c_nom = float(fem.c_nominal_fraction)
    max_iso_slope = 0.0
    max_diag_slope = 0.0
    max_cross_slope = 0.0
    max_zero_err = 0.0

    for e1, e2 in specimens:
        k1_eff, k2_eff = fem.effective_stiffnesses(e1, e2)
        for p1, p2 in actions:
            f_sum = p1 + p2
            v_fem = fem.forward_clipped_signal(e1, e2, (p1, p2), s_max=s_max)
            v_nom = (
                min(s_max, (1.0 - c_nom) * p1 / k1_eff + c_nom * p2 / k2_eff),
                min(s_max, c_nom * p1 / k1_eff + (1.0 - c_nom) * p2 / k2_eff),
            )
            e_ch0 = abs(v_fem[0] - v_nom[0])
            e_ch1 = abs(v_fem[1] - v_nom[1])

            if f_sum == 0.0:
                max_zero_err = max(max_zero_err, e_ch0, e_ch1)
                continue

            max_iso_slope = max(max_iso_slope, max(e_ch0, e_ch1) / f_sum)
            # Channel 0: diag=p1, cross=p2; Channel 1: diag=p2, cross=p1
            if p1 > 0.0 and p2 == 0.0:
                max_diag_slope = max(max_diag_slope, e_ch0 / p1)
                max_cross_slope = max(max_cross_slope, e_ch1 / p1)
            elif p2 > 0.0 and p1 == 0.0:
                max_diag_slope = max(max_diag_slope, e_ch1 / p2)
                max_cross_slope = max(max_cross_slope, e_ch0 / p2)
            else:
                # Combined load: attribute conservatively to cross slope
                max_cross_slope = max(max_cross_slope, e_ch0 / p2, e_ch1 / p1)

    def ceil_frac(val: float, denom: int = 1000) -> Fraction:
        if val <= 1e-12:
            return Fraction(0)
        return Fraction(math.ceil(val * denom + 1e-9), denom)

    g0 = ceil_frac(max_zero_err, 10000)
    iso_env = ForceDependentMismatchEnvelope(
        gamma0=g0,
        gamma1_diag=ceil_frac(max_iso_slope, 1000),
        gamma1_cross=ceil_frac(max_iso_slope, 1000),
        mode="isotropic",
    )
    per_ch_env = ForceDependentMismatchEnvelope(
        gamma0=g0,
        gamma1_diag=ceil_frac(max_diag_slope, 1000),
        gamma1_cross=ceil_frac(max_cross_slope, 1000),
        mode="per_channel",
    )
    return (iso_env, per_ch_env)


@dataclass(frozen=True)
class InclusionBox:
    """Arbitrary rectangular inclusion in 2D slab: (x_min, x_max, y_min, y_max, E_val)."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    e_val: float


def compliance_matrix_with_inclusions(
    fem: ContinuumFEM2TaxelOracle,
    inclusions: Sequence[InclusionBox],
) -> np.ndarray:
    """Solve 2D plane-stress FEM compliance matrix for arbitrary unseen inclusion geometries."""
    nu = fem.cfg.nu

    @BilinearForm
    def elasticity_custom(u, v, w):
        x = w.x[0]
        y = w.x[1]
        e_field = np.full_like(x, fem.cfg.e_bg, dtype=np.float64)
        for inc in inclusions:
            mask = (x >= inc.x_min) & (x <= inc.x_max) & (y >= inc.y_min) & (y <= inc.y_max)
            e_field = np.where(mask, inc.e_val, e_field)
        mu = e_field / (2.0 * (1.0 + nu))
        lam = (e_field * nu) / (1.0 - nu * nu)
        eps_u = sym_grad(u)
        eps_v = sym_grad(v)
        return 2.0 * mu * ddot(eps_u, eps_v) + lam * trace(eps_u) * trace(eps_v)

    k_mat = elasticity_custom.assemble(fem.basis)
    c_mat = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        a_bc, b_bc = enforce(k_mat, fem._rhs_unit[j], D=fem.bottom_dofs)
        u_sol = solve(a_bc, b_bc)
        c_mat[0, j] = float(np.dot(fem._avg_weights[0], u_sol))
        c_mat[1, j] = float(np.dot(fem._avg_weights[1], u_sol))
    return c_mat / fem.norm_scale


def effective_stiffnesses_from_c_norm(
    fem: ContinuumFEM2TaxelOracle,
    c_norm: np.ndarray,
) -> tuple[float, float]:
    """Explicit ground-truth effective stiffness extraction:
    k_{j,eff} = (1 - c_nom) / C_norm_{jj}.
    """
    diag_nom = 1.0 - fem.c_nominal_float
    return (diag_nom / float(c_norm[0, 0]), diag_nom / float(c_norm[1, 1]))


def forward_observation_from_c_norm(
    c_norm: np.ndarray,
    gain: float,
    bias: float,
    forces: Sequence[float],
    s_max: float = 1.0,
    noise: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Evaluate y = g * clip(C_norm @ p, 0, S) + b + e for arbitrary FEM specimen."""
    p = np.array([float(forces[0]), float(forces[1])], dtype=np.float64)
    w = c_norm @ p
    v0 = float(np.clip(w[0], 0.0, s_max))
    v1 = float(np.clip(w[1], 0.0, s_max))
    return (gain * v0 + bias + noise[0], gain * v1 + bias + noise[1])

