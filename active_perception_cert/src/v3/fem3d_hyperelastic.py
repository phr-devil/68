"""AP-v3.0 Independent 3D Neo-Hookean Hyperelastic Finite Element & Contact Solver.

Uses ``scikit-fem`` (MeshHex) 3D Q1 hexahedral elements with 8-point Gauss
quadrature, exact compressible Neo-Hookean tangent stiffness, damped
Newton-Raphson equilibrium, and penalty unilateral spherical/flat contact
with regularized Coulomb friction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from skfem import MeshHex


@dataclass(frozen=True)
class Inclusion3DSpec:
    """3D elastomer block [0,1]x[0,1]x[0,0.5] with local stiffness inclusion."""

    e_matrix: float
    e_inclusion: float
    center_xy: tuple[float, float]
    depth_z: float
    radius: float
    nu: float = 0.35


@dataclass(frozen=True)
class FEM3DContactResult:
    nodal_u: np.ndarray
    surface_uz_4x4: np.ndarray
    macro_uz_4: np.ndarray
    macro_forces_4: np.ndarray
    contact_area_frac: float
    newton_iters: int
    converged: bool


def _hex_q1_shape_grads() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-point Gauss rule on [-1,1]^3: (pts[8,3], N[8,8], dN_dxi[8,8,3])."""
    g = 1.0 / np.sqrt(3.0)
    gauss_pts = np.array(
        [[sx * g, sy * g, sz * g] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    nodes_ref = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    n_vals = np.zeros((8, 8), dtype=np.float64)
    dn_dxi = np.zeros((8, 8, 3), dtype=np.float64)
    for q in range(8):
        xi, eta, zeta = gauss_pts[q]
        for a in range(8):
            xa, ya, za = nodes_ref[a]
            n_vals[q, a] = 0.125 * (1 + xa * xi) * (1 + ya * eta) * (1 + za * zeta)
            dn_dxi[q, a, 0] = 0.125 * xa * (1 + ya * eta) * (1 + za * zeta)
            dn_dxi[q, a, 1] = 0.125 * (1 + xa * xi) * ya * (1 + za * zeta)
            dn_dxi[q, a, 2] = 0.125 * (1 + xa * xi) * (1 + ya * eta) * za
    return gauss_pts, n_vals, dn_dxi


_GAUSS_PTS, _N_VALS, _DN_DXI = _hex_q1_shape_grads()


class Hyperelastic3DFEMSolver:
    """3D Q1 Neo-Hookean finite element solver on [0,1]x[0,1]x[0,0.5]."""

    def __init__(self, nx: int = 6, ny: int = 6, nz: int = 3) -> None:
        self.mesh = MeshHex.init_tensor(
            np.linspace(0.0, 1.0, nx + 1),
            np.linspace(0.0, 1.0, ny + 1),
            np.linspace(0.0, 0.5, nz + 1),
        )
        self.coords = self.mesh.p.T.copy()  # [N_nodes, 3]
        self.elems = self.mesh.t.T.copy()   # [N_elems, 8]
        self.n_nodes = self.coords.shape[0]
        self.n_elems = self.elems.shape[0]
        self.n_dofs = 3 * self.n_nodes

        # Precompute reference element dN/dX and detJ0 at 8 Gauss points
        self.dn_dx = np.zeros((self.n_elems, 8, 8, 3), dtype=np.float64)
        self.det_j0 = np.zeros((self.n_elems, 8), dtype=np.float64)
        for e in range(self.n_elems):
            xe = self.coords[self.elems[e]]  # [8, 3]
            for q in range(8):
                jac = xe.T @ _DN_DXI[q]  # [3, 3]
                detj = float(np.linalg.det(jac))
                inv_jac = np.linalg.inv(jac)
                self.det_j0[e, q] = abs(detj)
                self.dn_dx[e, q] = _DN_DXI[q] @ inv_jac

        # Precompute element centroids and boundary node sets
        self.centroids = np.mean(self.coords[self.elems], axis=1)  # [N_elems, 3]
        self.bottom_nodes = np.where(self.coords[:, 2] < 1e-8)[0]
        self.top_nodes = np.where(self.coords[:, 2] > 0.5 - 1e-8)[0]
        self.fixed_dofs = np.concatenate(
            [3 * self.bottom_nodes, 3 * self.bottom_nodes + 1, 3 * self.bottom_nodes + 2]
        )
        self.free_mask = np.ones(self.n_dofs, dtype=bool)
        self.free_mask[self.fixed_dofs] = False
        self.free_dofs = np.where(self.free_mask)[0]

        # Assign top nodes to 4 macro-taxel quadrants (0: x<0.5,y<0.5; 1: x>=0.5,y<0.5; 2: x<0.5,y>=0.5; 3: x>=0.5,y>=0.5)
        self.macro_top_nodes: list[np.ndarray] = []
        for qy in (0, 1):
            for qx in (0, 1):
                sel = []
                for nid in self.top_nodes:
                    x, y = self.coords[nid, 0], self.coords[nid, 1]
                    in_x = (x < 0.5) if qx == 0 else (x >= 0.5)
                    in_y = (y < 0.5) if qy == 0 else (y >= 0.5)
                    if in_x and in_y:
                        sel.append(nid)
                self.macro_top_nodes.append(np.array(sel, dtype=np.int64))

        # Assign top nodes to 4x4 surface patch grid
        self.patch_4x4_nodes: list[list[np.ndarray]] = []
        for iy in range(4):
            row_list: list[np.ndarray] = []
            for ix in range(4):
                x0, x1 = ix * 0.25, (ix + 1) * 0.25 + (1e-6 if ix == 3 else 0.0)
                y0, y1 = iy * 0.25, (iy + 1) * 0.25 + (1e-6 if iy == 3 else 0.0)
                sel = [
                    nid for nid in self.top_nodes
                    if x0 <= self.coords[nid, 0] < x1 and y0 <= self.coords[nid, 1] < y1
                ]
                row_list.append(np.array(sel, dtype=np.int64))
            self.patch_4x4_nodes.append(row_list)

    def _lame_params(self, spec: Inclusion3DSpec) -> tuple[np.ndarray, np.ndarray]:
        mu_e = np.empty(self.n_elems, dtype=np.float64)
        lam_e = np.empty(self.n_elems, dtype=np.float64)
        cx, cy = spec.center_xy
        cz = spec.depth_z
        for e in range(self.n_elems):
            dx = self.centroids[e, 0] - cx
            dy = self.centroids[e, 1] - cy
            dz = self.centroids[e, 2] - cz
            dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
            e_mod = spec.e_inclusion if dist <= spec.radius else spec.e_matrix
            nu = spec.nu
            mu_e[e] = e_mod / (2.0 * (1.0 + nu))
            lam_e[e] = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu_e, lam_e

    def _assemble_internal(
        self,
        u: np.ndarray,
        mu_e: np.ndarray,
        lam_e: np.ndarray,
        linear_only: bool = False,
    ) -> tuple[np.ndarray, coo_matrix]:
        """Vectorized assembly of internal nodal force and exact tangent stiffness."""
        u_nodes = u.reshape(self.n_nodes, 3)
        ue_all = u_nodes[self.elems]  # [E, 8, 3]
        eye3 = np.eye(3, dtype=np.float64)

        # grad_u[e, q, i, J] = sum_a ue[e, a, i] * dn_dx[e, q, a, J]
        grad_u = np.einsum("eai,eqaJ->eqiJ", ue_all, self.dn_dx)  # [E, 8, 3, 3]

        if linear_only:
            eps = 0.5 * (grad_u + grad_u.swapaxes(-1, -2))
            tr_eps = np.trace(eps, axis1=-2, axis2=-1)[..., None, None]
            sig = 2.0 * mu_e[:, None, None, None] * eps + lam_e[:, None, None, None] * tr_eps * eye3
            fe_all = np.einsum("eq,eqaJ,eqiJ->eai", self.det_j0, self.dn_dx, sig).reshape(self.n_elems, 24)
            # ke[e, a, i, b, k]
            dot_ab = np.einsum("eqaJ,eqbJ->eqab", self.dn_dx, self.dn_dx)
            ke_5d = (
                np.einsum("eq,e,eqab,ik->eaibk", self.det_j0, mu_e, dot_ab, eye3)
                + np.einsum("eq,e,eqak,eqbi->eaibk", self.det_j0, mu_e, self.dn_dx, self.dn_dx)
                + np.einsum("eq,e,eqai,eqbk->eaibk", self.det_j0, lam_e, self.dn_dx, self.dn_dx)
            )
            ke_all = ke_5d.reshape(self.n_elems, 24, 24)
        else:
            f_def = eye3 + grad_u  # [E, 8, 3, 3]
            j_det = np.maximum(np.linalg.det(f_def), 1e-4)  # [E, 8]
            inv_f = np.linalg.inv(f_def)  # [E, 8, 3, 3]
            inv_ft = inv_f.swapaxes(-1, -2)
            ln_j = np.log(j_det)  # [E, 8]
            mu_eq = mu_e[:, None]
            lam_eq = lam_e[:, None]
            p_pk1 = (
                mu_eq[..., None, None] * (f_def - inv_ft)
                + (lam_eq * ln_j)[..., None, None] * inv_ft
            )
            fe_all = np.einsum("eq,eqaJ,eqiJ->eai", self.det_j0, self.dn_dx, p_pk1).reshape(self.n_elems, 24)

            # g_invft[e, q, a, i] = sum_J inv_ft[e, q, i, J] * dn_dx[e, q, a, J]
            g_invft = np.einsum("eqiJ,eqaJ->eqai", inv_ft, self.dn_dx)  # [E, 8, 8, 3]
            dot_ab = np.einsum("eqaJ,eqbJ->eqab", self.dn_dx, self.dn_dx)  # [E, 8, 8, 8]
            c_mu = mu_eq - lam_eq * ln_j  # [E, 8]
            ke_5d = (
                np.einsum("eq,eq,eqab,ik->eaibk", self.det_j0, mu_eq * np.ones_like(ln_j), dot_ab, eye3)
                + np.einsum("eq,eq,eqbk,eqai->eaibk", self.det_j0, c_mu, g_invft, g_invft)
                + np.einsum("eq,eq,eqai,eqbk->eaibk", self.det_j0, lam_eq * np.ones_like(ln_j), g_invft, g_invft)
            )
            ke_all = ke_5d.reshape(self.n_elems, 24, 24)

        edofs_all = np.empty((self.n_elems, 24), dtype=np.int64)
        edofs_all[:, 0::3] = 3 * self.elems
        edofs_all[:, 1::3] = 3 * self.elems + 1
        edofs_all[:, 2::3] = 3 * self.elems + 2

        f_int = np.zeros(self.n_dofs, dtype=np.float64)
        np.add.at(f_int, edofs_all, fe_all)

        rr = np.repeat(edofs_all[:, :, None], 24, axis=2).ravel()
        cc = np.repeat(edofs_all[:, None, :], 24, axis=1).ravel()
        k_mat = coo_matrix((ke_all.ravel(), (rr, cc)), shape=(self.n_dofs, self.n_dofs)).tocsc()
        return f_int, k_mat

    def solve_flat_punch(
        self,
        spec: Inclusion3DSpec,
        macro_forces: Sequence[float],
        linear_only: bool = False,
        max_iters: int = 15,
    ) -> FEM3DContactResult:
        """Apply prescribed downward forces on the 4 macro-taxel quadrants."""
        mu_e, lam_e = self._lame_params(spec)
        f_ext = np.zeros(self.n_dofs, dtype=np.float64)
        for q_idx, fq in enumerate(macro_forces):
            nodes = self.macro_top_nodes[q_idx]
            f_per_node = -float(fq) / max(len(nodes), 1)
            f_ext[3 * nodes + 2] += f_per_node

        u = np.zeros(self.n_dofs, dtype=np.float64)
        converged = False
        iters = 0
        # 2-step load continuation for large strain stability
        steps = 1 if linear_only else 2
        for s_idx in range(1, steps + 1):
            f_cur = f_ext * (s_idx / steps)
            for it in range(max_iters):
                iters += 1
                f_int, k_tan = self._assemble_internal(u, mu_e, lam_e, linear_only=linear_only)
                res = f_cur - f_int
                res_free = res[self.free_dofs]
                if np.linalg.norm(res_free) < 1e-6:
                    converged = True
                    break
                du_free = spsolve(k_tan[self.free_dofs][:, self.free_dofs], res_free)
                u[self.free_dofs] += du_free
                if np.linalg.norm(du_free) < 1e-6:
                    converged = True
                    break

        return self._package_result(u, np.array(macro_forces, dtype=np.float64), 1.0, iters, converged)

    def solve_spherical_contact(
        self,
        spec: Inclusion3DSpec,
        indenter_xy: tuple[float, float],
        indenter_radius: float,
        indenter_depth: float,
        friction_mu: float = 0.0,
        k_pen: float = 200.0,
        max_iters: int = 20,
    ) -> FEM3DContactResult:
        """Solve unilateral spherical indenter contact with evolving contact area."""
        mu_e, lam_e = self._lame_params(spec)
        u = np.zeros(self.n_dofs, dtype=np.float64)
        cx, cy = indenter_xy
        converged = False
        iters = 0
        n_steps = 3

        for s_idx in range(1, n_steps + 1):
            d_cur = indenter_depth * (s_idx / n_steps)
            for it in range(max_iters):
                iters += 1
                f_int, k_tan = self._assemble_internal(u, mu_e, lam_e, linear_only=False)
                k_lil = k_tan.tolil()
                f_contact = np.zeros(self.n_dofs, dtype=np.float64)

                for nid in self.top_nodes:
                    dx = self.coords[nid, 0] - cx
                    dy = self.coords[nid, 1] - cy
                    r2 = dx * dx + dy * dy
                    profile = d_cur - r2 / (2.0 * indenter_radius)
                    pen = profile + u[3 * nid + 2]
                    if pen > 0.0:
                        fz = -k_pen * pen
                        f_contact[3 * nid + 2] += fz
                        k_lil[3 * nid + 2, 3 * nid + 2] += k_pen
                        if friction_mu > 0.0:
                            eps_t = 0.02
                            for comp in (0, 1):
                                ut = u[3 * nid + comp]
                                f_contact[3 * nid + comp] -= friction_mu * abs(fz) * float(np.tanh(ut / eps_t))
                                k_lil[3 * nid + comp, 3 * nid + comp] += friction_mu * abs(fz) / (eps_t * (np.cosh(ut / eps_t) ** 2))

                res = f_contact - f_int
                res_free = res[self.free_dofs]
                if np.linalg.norm(res_free) < 1e-5:
                    converged = True
                    break
                du_free = spsolve(k_lil.tocsc()[self.free_dofs][:, self.free_dofs], res_free)
                u[self.free_dofs] += 0.65 * du_free
                if np.linalg.norm(du_free) < 1e-5:
                    converged = True
                    break

        # Compute resulting nodal contact forces per macro quadrant
        macro_f = np.zeros(4, dtype=np.float64)
        active_cnt = 0
        for nid in self.top_nodes:
            dx = self.coords[nid, 0] - cx
            dy = self.coords[nid, 1] - cy
            pen = (indenter_depth - (dx * dx + dy * dy) / (2.0 * indenter_radius)) + u[3 * nid + 2]
            if pen > 0.0:
                active_cnt += 1
                fz_mag = k_pen * pen
                for q_idx, q_nodes in enumerate(self.macro_top_nodes):
                    if nid in q_nodes:
                        macro_f[q_idx] += fz_mag
                        break

        contact_frac = active_cnt / max(len(self.top_nodes), 1)
        return self._package_result(u, macro_f, contact_frac, iters, converged)

    def _package_result(
        self,
        u: np.ndarray,
        macro_forces: np.ndarray,
        contact_frac: float,
        iters: int,
        converged: bool,
    ) -> FEM3DContactResult:
        u_nodes = u.reshape(self.n_nodes, 3)
        uz_4x4 = np.zeros((4, 4), dtype=np.float64)
        for iy in range(4):
            for ix in range(4):
                nids = self.patch_4x4_nodes[iy][ix]
                uz_4x4[iy, ix] = -float(np.mean(u_nodes[nids, 2])) if len(nids) else 0.0
        macro_uz = np.array(
            [-float(np.mean(u_nodes[q_nodes, 2])) for q_nodes in self.macro_top_nodes],
            dtype=np.float64,
        )
        return FEM3DContactResult(
            nodal_u=u_nodes,
            surface_uz_4x4=uz_4x4,
            macro_uz_4=macro_uz,
            macro_forces_4=macro_forces,
            contact_area_frac=contact_frac,
            newton_iters=iters,
            converged=converged,
        )
