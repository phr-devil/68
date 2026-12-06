"""Stage 2 N-taxel physical model with unknown static calibration drift (g, b).

Observation model (pure Python standard library, exact Fraction arithmetic):
    d_i(x, u_t) = p_{t,i} / k_i = p_{t,i} * s_i
    v_t(x, u_t) = clip(K @ d(x, u_t), 0, S)
    y_t         = g * v_t(x, u_t) + b * 1 + e_t,   ||e_t||_inf <= delta

Unknown static state & calibration parameters (constant across T steps):
    - x = (k_1, ..., k_N) in [k_min, k_max]^N  (regional stiffnesses, k_i > 0)
    - g in [g_min, g_max]                      (shared positive gain, g > 0)
    - b in [-B, B]                             (shared additive bias, B >= 0)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Sequence

from .operators import ScalarLike, to_fraction


@dataclass(frozen=True)
class DriftWorldState:
    """Joint hidden world (x, g, b) = (stiffnesses, shared gain, shared bias)."""

    stiffnesses: tuple[Fraction, ...]
    gain: Fraction
    bias: Fraction

    def __post_init__(self) -> None:
        ks = tuple(to_fraction(k) for k in self.stiffnesses)
        if not ks:
            raise ValueError("DriftWorldState requires at least one taxel")
        for k in ks:
            if k <= 0:
                raise ValueError(f"All stiffnesses must be > 0, got {ks}")
        g = to_fraction(self.gain)
        if g <= 0:
            raise ValueError(f"Gain g must be strictly positive, got {g}")
        b = to_fraction(self.bias)
        object.__setattr__(self, "stiffnesses", ks)
        object.__setattr__(self, "gain", g)
        object.__setattr__(self, "bias", b)

    @property
    def dim(self) -> int:
        return len(self.stiffnesses)

    @property
    def compliances(self) -> tuple[Fraction, ...]:
        return tuple(Fraction(1) / k for k in self.stiffnesses)

    def to_dict(self) -> dict[str, object]:
        return {
            "stiffnesses": [str(k) for k in self.stiffnesses],
            "stiffnesses_float": [float(k) for k in self.stiffnesses],
            "gain": str(self.gain),
            "gain_float": float(self.gain),
            "bias": str(self.bias),
            "bias_float": float(self.bias),
        }


@dataclass(frozen=True)
class DriftAction:
    """Pressing force vector u_t = p_t = (p_{t,1}, ..., p_{t,N}) >= 0."""

    forces: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        fs = tuple(to_fraction(f) for f in self.forces)
        if not fs:
            raise ValueError("DriftAction requires at least one taxel force")
        for f in fs:
            if f < 0:
                raise ValueError(f"Taxel forces must be non-negative, got {fs}")
        object.__setattr__(self, "forces", fs)

    @property
    def max_force(self) -> Fraction:
        return max(self.forces)

    def to_dict(self) -> dict[str, object]:
        return {
            "forces": [str(f) for f in self.forces],
            "forces_float": [float(f) for f in self.forces],
        }


@dataclass(frozen=True)
class DriftObservation:
    """Single-step action-observation pair (u_t, y_t) for N-taxel drift array.

    ``rho_signal_override`` optionally specifies a per-channel signal-space model
    mismatch bound ``rho_i(p_t) >= 0`` (e.g., force-dependent FEM envelope
    ``gamma_0 + gamma_1 * ||p_t||_1``), which enters linearly in ``(q, g, b)`` as:
        |y_{t,i} - (g * v_{t,i} + b)| <= delta_noise + g * rho_i(p_t).
    When ``None``, zero model mismatch is assumed (backward compatible).
    """

    action: DriftAction
    y: tuple[Fraction, ...]
    rho_signal_override: tuple[Fraction, ...] | None = None

    def __post_init__(self) -> None:
        ys = tuple(to_fraction(v) for v in self.y)
        if len(ys) != len(self.action.forces):
            raise ValueError(
                f"Observation dim {len(ys)} != action dim {len(self.action.forces)}"
            )
        object.__setattr__(self, "y", ys)
        if self.rho_signal_override is not None:
            rhos = tuple(to_fraction(r) for r in self.rho_signal_override)
            if len(rhos) != len(ys):
                raise ValueError(
                    f"rho_signal_override dim {len(rhos)} != observation dim {len(ys)}"
                )
            for r in rhos:
                if r < 0:
                    raise ValueError(f"rho_signal_override entries must be >= 0, got {rhos}")
            object.__setattr__(self, "rho_signal_override", rhos)

    def rho_for_channel(self, ch: int) -> Fraction:
        if self.rho_signal_override is None:
            return Fraction(0)
        return self.rho_signal_override[ch]

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "action": self.action.to_dict(),
            "y": [str(v) for v in self.y],
            "y_float": [float(v) for v in self.y],
        }
        if self.rho_signal_override is not None:
            out["rho_signal_override"] = [str(r) for r in self.rho_signal_override]
        return out


@dataclass(frozen=True)
class DriftArrayModel:
    """N-taxel coupled hard-saturation array with unknown static calibration drift (g, b)."""

    coupling_matrix: tuple[tuple[Fraction, ...], ...]
    k_min: Fraction
    k_max: Fraction
    g_min: Fraction
    g_max: Fraction
    bias_bound: Fraction  # B >= 0, so b in [-B, B]
    s_max: Fraction       # S > 0, hard clip [0, S]
    delta_noise: Fraction # ||e_t||_inf <= delta_noise
    two_tau: Fraction     # Dangerous task gap strictly > two_tau
    p_max: Fraction       # Action force box: 0 <= p_{t,j} <= p_max
    task_metric: Literal["k1_abs", "stiffness_linf"] = "k1_abs"

    def __post_init__(self) -> None:
        mat = tuple(
            tuple(to_fraction(v) for v in row)
            for row in self.coupling_matrix
        )
        n = len(mat)
        if n == 0 or any(len(row) != n for row in mat):
            raise ValueError("coupling_matrix must be a non-empty square N x N matrix")
        for row in mat:
            for v in row:
                if v < 0:
                    raise ValueError(f"coupling_matrix entries must be >= 0, got {v}")
        k_min = to_fraction(self.k_min)
        k_max = to_fraction(self.k_max)
        g_min = to_fraction(self.g_min)
        g_max = to_fraction(self.g_max)
        bias_bound = to_fraction(self.bias_bound)
        s_max = to_fraction(self.s_max)
        delta_noise = to_fraction(self.delta_noise)
        two_tau = to_fraction(self.two_tau)
        p_max = to_fraction(self.p_max)

        if k_min <= 0 or k_min > k_max:
            raise ValueError(f"Invalid stiffness bounds [{k_min}, {k_max}]")
        if g_min <= 0 or g_min > g_max:
            raise ValueError(f"Invalid gain bounds [{g_min}, {g_max}]")
        if bias_bound < 0:
            raise ValueError(f"bias_bound B must be >= 0, got {bias_bound}")
        if s_max <= 0:
            raise ValueError(f"Saturation threshold S must be > 0, got {s_max}")
        if delta_noise < 0:
            raise ValueError(f"delta_noise must be >= 0, got {delta_noise}")
        if two_tau <= 0:
            raise ValueError(f"two_tau must be > 0, got {two_tau}")
        if p_max < 0:
            raise ValueError(f"p_max must be >= 0, got {p_max}")

        object.__setattr__(self, "coupling_matrix", mat)
        object.__setattr__(self, "k_min", k_min)
        object.__setattr__(self, "k_max", k_max)
        object.__setattr__(self, "g_min", g_min)
        object.__setattr__(self, "g_max", g_max)
        object.__setattr__(self, "bias_bound", bias_bound)
        object.__setattr__(self, "s_max", s_max)
        object.__setattr__(self, "delta_noise", delta_noise)
        object.__setattr__(self, "two_tau", two_tau)
        object.__setattr__(self, "p_max", p_max)

    @property
    def dim(self) -> int:
        return len(self.coupling_matrix)

    @property
    def kappa_bar(self) -> Fraction:
        """Row-sum upper bound kappa_bar = max_i sum_j K_{ij}."""
        return max(sum(row, Fraction(0)) for row in self.coupling_matrix)

    @property
    def s_min_compliance(self) -> Fraction:
        return Fraction(1) / self.k_max

    @property
    def s_max_compliance(self) -> Fraction:
        return Fraction(1) / self.k_min

    @property
    def t_min_inv_gain(self) -> Fraction:
        return Fraction(1) / self.g_max

    @property
    def t_max_inv_gain(self) -> Fraction:
        return Fraction(1) / self.g_min

    def contains_world_exact(self, world: DriftWorldState) -> bool:
        if world.dim != self.dim:
            return False
        if not (self.g_min <= world.gain <= self.g_max):
            return False
        if not (-self.bias_bound <= world.bias <= self.bias_bound):
            return False
        return all(self.k_min <= k <= self.k_max for k in world.stiffnesses)

    def contains_action_exact(self, action: DriftAction) -> bool:
        if len(action.forces) != self.dim:
            return False
        return all(Fraction(0) <= f <= self.p_max for f in action.forces)

    def pre_saturation_exact(
        self, stiffnesses: Sequence[Fraction], action: DriftAction
    ) -> tuple[Fraction, ...]:
        """Compute q = K @ (p / k) in exact Fraction arithmetic."""
        d = tuple(p / k for p, k in zip(action.forces, stiffnesses))
        return tuple(
            sum((k_ij * d_j for k_ij, d_j in zip(row, d)), Fraction(0))
            for row in self.coupling_matrix
        )

    def clipped_signal_exact(
        self, stiffnesses: Sequence[Fraction], action: DriftAction
    ) -> tuple[Fraction, ...]:
        """Compute v = clip(K @ (p / k), 0, S) in exact Fraction arithmetic."""
        q = self.pre_saturation_exact(stiffnesses, action)
        return tuple(min(max(v, Fraction(0)), self.s_max) for v in q)

    def forward_exact(
        self, world: DriftWorldState, action: DriftAction
    ) -> tuple[Fraction, ...]:
        """Compute noiseless observation g * clip(K @ d(x, u), 0, S) + b * 1 in exact Fraction."""
        v = self.clipped_signal_exact(world.stiffnesses, action)
        return tuple(world.gain * vi + world.bias for vi in v)

    def task_distance_exact(
        self, world_a: DriftWorldState, world_b: DriftWorldState
    ) -> Fraction:
        if self.task_metric == "k1_abs":
            return abs(world_a.stiffnesses[0] - world_b.stiffnesses[0])
        return max(
            abs(ka - kb) for ka, kb in zip(world_a.stiffnesses, world_b.stiffnesses)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "dim": self.dim,
            "coupling_matrix": [[str(v) for v in row] for row in self.coupling_matrix],
            "kappa_bar": str(self.kappa_bar),
            "k_min": str(self.k_min),
            "k_max": str(self.k_max),
            "g_min": str(self.g_min),
            "g_max": str(self.g_max),
            "bias_bound": str(self.bias_bound),
            "s_max": str(self.s_max),
            "delta_noise": str(self.delta_noise),
            "two_tau": str(self.two_tau),
            "p_max": str(self.p_max),
            "task_metric": self.task_metric,
        }
