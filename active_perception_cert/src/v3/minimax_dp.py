"""AP-v3.0 Small-Scale Certified Minimax Dynamic Programming (minimax_dp.py).

Computes finite-horizon closed-loop minimax risk bounds over a finite discrete
action set U_d and outer-approximated observation interval cells:
- R_T^UB : conservative outer-envelope upper bound (guaranteed achievable worst-case
           half-width of certified k_1 interval).
- R_T^LB : valid adversarial world-pair lower bound (max indistinguishable half-gap
           across all policies in Pi_CL over the discrete world ensemble).
- Gap_T  : R_T^UB - R_T^LB.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Sequence

import numpy as np

from src.models import DriftAction

from .v3_verifier import UnknownSModelSpec, UnknownSWorldState


@dataclass(frozen=True)
class MinimaxDPResult:
    horizon_T: int
    r_ub: float
    r_lb: float
    gap_t: float
    num_worlds: int
    num_actions: int
    dp_states_visited: int
    timed_out: bool
    elapsed_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "horizon_T": self.horizon_T,
            "R_T_UB": round(self.r_ub, 6),
            "R_T_LB": round(self.r_lb, 6),
            "Gap_T": round(self.gap_t, 6),
            "num_worlds": self.num_worlds,
            "num_actions": self.num_actions,
            "dp_states_visited": self.dp_states_visited,
            "timed_out": self.timed_out,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
        }


class MinimaxDPPlanner:
    """Finite-horizon exact/outer-envelope minimax DP over discrete world grid."""

    def __init__(
        self,
        model: UnknownSModelSpec,
        worlds: Sequence[UnknownSWorldState],
        actions: Sequence[DriftAction],
        obs_bin_width: float | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.model = model
        self.worlds = list(worlds)
        self.actions = list(actions)
        self.timeout_seconds = timeout_seconds
        self.delta = float(model.delta_noise)
        self.bin_w = obs_bin_width if obs_bin_width is not None else max(2.0 * self.delta, 0.05)

        # Precompute [W, A, N] exact forward outputs as floats for fast DP transitions
        w_cnt, a_cnt, dim = len(self.worlds), len(self.actions), model.dim
        self.k1_vals = np.array([float(w.stiffnesses[0]) for w in self.worlds], dtype=np.float64)
        self.y_table = np.zeros((w_cnt, a_cnt, dim), dtype=np.float64)
        for wi, w in enumerate(self.worlds):
            for ai, act in enumerate(self.actions):
                yf = model.forward_exact(w, act)
                for ch in range(dim):
                    self.y_table[wi, ai, ch] = float(yf[ch])

        # Precompute per-action outer observation cells (conservative covering)
        self.states_visited = 0
        self.timed_out = False
        self._t0 = time.perf_counter()

    def _half_width(self, mask_bits: int) -> float:
        idxs = [i for i in range(len(self.worlds)) if (mask_bits >> i) & 1]
        if len(idxs) <= 1:
            return 0.0
        ks = self.k1_vals[idxs]
        return 0.5 * float(np.max(ks) - np.min(ks))

    def _observation_children(self, mask_bits: int, act_idx: int) -> tuple[list[int], list[int]]:
        """Return (outer_child_masks, adversarial_pair_child_masks) for action act_idx."""
        idxs = [i for i in range(len(self.worlds)) if (mask_bits >> i) & 1]
        if not idxs:
            return ([], [])
        ys = self.y_table[idxs, act_idx, :]  # [M, dim]
        dim = ys.shape[1]

        # Outer-envelope cell grid: cover every quantized bin with +- delta overlap
        # (conservative: any world within delta + bin_w/2 of bin center stays in child)
        centers = np.round(ys / self.bin_w) * self.bin_w
        unique_centers = np.unique(centers, axis=0)
        tol_outer = self.delta + 0.5 * self.bin_w + 1e-12
        outer_masks: list[int] = []
        seen_outer: set[int] = set()
        for c_vec in unique_centers:
            diff = np.max(np.abs(ys - c_vec[None, :]), axis=1)
            m_bits = 0
            for loc_i, w_i in enumerate(idxs):
                if diff[loc_i] <= tol_outer:
                    m_bits |= (1 << w_i)
            if m_bits and m_bits not in seen_outer:
                seen_outer.add(m_bits)
                outer_masks.append(m_bits)

        # Lower-bound adversarial observations: exact y_a (for each w_a in idxs, any w_b with |y_b - y_a| <= 2*delta
        # could overlap at observation y_a; even tighter: any observation y_mid = (y_a+y_b)/2 for |y_a-y_b|<=2*delta
        # retains at least {w_a, w_b} -> subset of outer_masks at y_mid).
        lb_masks: list[int] = []
        seen_lb: set[int] = set()
        for loc_a, w_a in enumerate(idxs):
            diff_a = np.max(np.abs(ys - ys[loc_a : loc_a + 1, :]), axis=1)
            m_bits = 0
            for loc_b, w_b in enumerate(idxs):
                if diff_a[loc_b] <= self.delta + 1e-12:
                    m_bits |= (1 << w_b)
            if m_bits and m_bits not in seen_lb:
                seen_lb.add(m_bits)
                lb_masks.append(m_bits)

        return (outer_masks, lb_masks)

    def solve(self, horizon_T: int) -> MinimaxDPResult:
        self._t0 = time.perf_counter()
        self.states_visited = 0
        self.timed_out = False
        full_mask = (1 << len(self.worlds)) - 1

        @lru_cache(maxsize=None)
        def dp_ub(mask_bits: int, rem_t: int) -> float:
            self.states_visited += 1
            if (time.perf_counter() - self._t0) > self.timeout_seconds:
                self.timed_out = True
                return self._half_width(mask_bits)
            hw = self._half_width(mask_bits)
            if rem_t == 0 or hw == 0.0:
                return hw
            best = hw
            for ai in range(len(self.actions)):
                outer_children, _ = self._observation_children(mask_bits, ai)
                worst = 0.0
                for cm in outer_children:
                    v = dp_ub(cm, rem_t - 1)
                    if v > worst:
                        worst = v
                    if worst >= best:
                        break
                if worst < best:
                    best = worst
            return best

        @lru_cache(maxsize=None)
        def dp_lb(mask_bits: int, rem_t: int) -> float:
            self.states_visited += 1
            if (time.perf_counter() - self._t0) > self.timeout_seconds:
                self.timed_out = True
                return 0.0
            hw = self._half_width(mask_bits)
            if rem_t == 0 or hw == 0.0:
                return hw
            best = hw
            for ai in range(len(self.actions)):
                _, lb_children = self._observation_children(mask_bits, ai)
                worst = 0.0
                for cm in lb_children:
                    v = dp_lb(cm, rem_t - 1)
                    if v > worst:
                        worst = v
                    if worst >= best:
                        break
                if worst < best:
                    best = worst
            return best

        r_ub = dp_ub(full_mask, horizon_T)
        r_lb = dp_lb(full_mask, horizon_T)
        if r_ub < r_lb:
            r_ub = r_lb
        self._dp_ub = dp_ub

        return MinimaxDPResult(
            horizon_T=horizon_T,
            r_ub=r_ub,
            r_lb=r_lb,
            gap_t=r_ub - r_lb,
            num_worlds=len(self.worlds),
            num_actions=len(self.actions),
            dp_states_visited=self.states_visited,
            timed_out=self.timed_out,
            elapsed_seconds=time.perf_counter() - self._t0,
        )

    def choose_next_action(self, compatible_mask: int, rem_t: int) -> DriftAction:
        """Select minimax-DP optimal action for the current compatible world mask."""
        if not hasattr(self, "_dp_ub"):
            self.solve(max(1, rem_t))
        best_ai = 0
        best_worst = float("inf")
        for ai in range(len(self.actions)):
            outer_children, _ = self._observation_children(compatible_mask, ai)
            worst = max((self._dp_ub(cm, rem_t - 1) for cm in outer_children), default=0.0)
            if worst < best_worst:
                best_worst = worst
                best_ai = ai
        return self.actions[best_ai]
