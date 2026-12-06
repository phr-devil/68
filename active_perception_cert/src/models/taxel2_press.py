"""2-taxel coupled hard-saturation active pressing physical model.

State:
    k = (k1, k2) in [k1_min, k1_max] x [k2_min, k2_max], k_i > 0 (regional stiffness).
    Compliance coordinates: s = (s1, s2) = (1/k1, 1/k2).

Action:
    u_t = (F_t, alpha_t), where F_t in [F_min, F_max] is total pressing force
    and alpha_t in [alpha_min, alpha_max] subset [0, 1] is load distribution ratio.
    Local applied forces: f1 = alpha_t * F_t, f2 = (1 - alpha_t) * F_t.

Forward physical transform:
    z(k, u_t) = (f1 / k1, f2 / k2) = (f1 * s1, f2 * s2)
    q(k, u_t) = K(c) @ z(k, u_t)
    T(k, u_t) = phi_S(q(k, u_t))
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .operators import CouplingKernel, NoiseBox, SaturationOperator, ScalarLike, to_fraction


@dataclass(frozen=True)
class StiffnessDomain:
    """Box prior on 2-region stiffnesses k = (k1, k2) > 0."""

    k1_min: Fraction
    k1_max: Fraction
    k2_min: Fraction
    k2_max: Fraction

    def __post_init__(self) -> None:
        k1_min = to_fraction(self.k1_min)
        k1_max = to_fraction(self.k1_max)
        k2_min = to_fraction(self.k2_min)
        k2_max = to_fraction(self.k2_max)
        if k1_min <= 0 or k2_min <= 0:
            raise ValueError("Stiffness lower bounds must be strictly positive")
        if k1_min > k1_max or k2_min > k2_max:
            raise ValueError("Stiffness min bounds must not exceed max bounds")
        object.__setattr__(self, "k1_min", k1_min)
        object.__setattr__(self, "k1_max", k1_max)
        object.__setattr__(self, "k2_min", k2_min)
        object.__setattr__(self, "k2_max", k2_max)

    @property
    def compliance_bounds(self) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        """Exact compliance bounds: s_i = 1/k_i in [1/k_i_max, 1/k_i_min]."""
        return (
            (Fraction(1, 1) / self.k1_max, Fraction(1, 1) / self.k1_min),
            (Fraction(1, 1) / self.k2_max, Fraction(1, 1) / self.k2_min),
        )

    def contains_exact(self, state: "State2Taxel") -> bool:
        return (
            self.k1_min <= state.k1 <= self.k1_max
            and self.k2_min <= state.k2 <= self.k2_max
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "k1_min": str(self.k1_min),
            "k1_max": str(self.k1_max),
            "k2_min": str(self.k2_min),
            "k2_max": str(self.k2_max),
        }


@dataclass(frozen=True)
class ActionBounds:
    """Admissible action set u = (F, alpha)."""

    f_min: Fraction
    f_max: Fraction
    alpha_min: Fraction = Fraction(0)
    alpha_max: Fraction = Fraction(1)

    def __post_init__(self) -> None:
        f_min = to_fraction(self.f_min)
        f_max = to_fraction(self.f_max)
        a_min = to_fraction(self.alpha_min)
        a_max = to_fraction(self.alpha_max)
        if f_min <= 0 or f_min > f_max:
            raise ValueError(f"Invalid force bounds: [{f_min}, {f_max}]")
        if not (Fraction(0) <= a_min <= a_max <= Fraction(1)):
            raise ValueError(f"Invalid alpha bounds: [{a_min}, {a_max}]")
        object.__setattr__(self, "f_min", f_min)
        object.__setattr__(self, "f_max", f_max)
        object.__setattr__(self, "alpha_min", a_min)
        object.__setattr__(self, "alpha_max", a_max)

    def contains_exact(self, action: "Action2Taxel") -> bool:
        return (
            self.f_min <= action.force <= self.f_max
            and self.alpha_min <= action.alpha <= self.alpha_max
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "f_min": str(self.f_min),
            "f_max": str(self.f_max),
            "alpha_min": str(self.alpha_min),
            "alpha_max": str(self.alpha_max),
        }


@dataclass(frozen=True)
class State2Taxel:
    """Physical stiffness state k = (k1, k2)."""

    k1: Fraction
    k2: Fraction

    def __post_init__(self) -> None:
        k1 = to_fraction(self.k1)
        k2 = to_fraction(self.k2)
        if k1 <= 0 or k2 <= 0:
            raise ValueError(f"Stiffness must be strictly positive, got ({k1}, {k2})")
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "k2", k2)

    @property
    def compliance(self) -> tuple[Fraction, Fraction]:
        return (Fraction(1) / self.k1, Fraction(1) / self.k2)

    @classmethod
    def from_compliance(cls, s1: ScalarLike, s2: ScalarLike) -> "State2Taxel":
        s1_f = to_fraction(s1)
        s2_f = to_fraction(s2)
        if s1_f <= 0 or s2_f <= 0:
            raise ValueError(f"Compliance must be strictly positive, got ({s1_f}, {s2_f})")
        return cls(k1=Fraction(1) / s1_f, k2=Fraction(1) / s2_f)

    def to_dict(self) -> dict[str, str | float]:
        return {
            "k1": str(self.k1),
            "k2": str(self.k2),
            "k1_float": float(self.k1),
            "k2_float": float(self.k2),
        }


@dataclass(frozen=True)
class Action2Taxel:
    """Pressing action u_t = (F_t, alpha_t)."""

    force: Fraction
    alpha: Fraction

    def __post_init__(self) -> None:
        f = to_fraction(self.force)
        a = to_fraction(self.alpha)
        if f <= 0:
            raise ValueError(f"Pressing force must be strictly positive, got {f}")
        if not (Fraction(0) <= a <= Fraction(1)):
            raise ValueError(f"Load ratio alpha must lie in [0, 1], got {a}")
        object.__setattr__(self, "force", f)
        object.__setattr__(self, "alpha", a)

    @property
    def local_forces_exact(self) -> tuple[Fraction, Fraction]:
        return (self.alpha * self.force, (Fraction(1) - self.alpha) * self.force)

    @property
    def local_forces_float(self) -> tuple[float, float]:
        f = float(self.force)
        a = float(self.alpha)
        return (a * f, (1.0 - a) * f)

    def to_dict(self) -> dict[str, str | float]:
        return {
            "force": str(self.force),
            "alpha": str(self.alpha),
            "force_float": float(self.force),
            "alpha_float": float(self.alpha),
        }


@dataclass(frozen=True)
class Observation2Taxel:
    """Single-step action-observation pair (u_t, y_t).

    ``eps_override`` allows specifying an exact per-observation noise box
    (e.g., ``NoiseBox.uniform(2, 0)`` to represent an exact saturation plateau
    domain S_sat(u_0) = {k : T(k, u_0) = (S, S)}). When ``None``, the model's
    default ``model.noise`` is used.
    """

    action: Action2Taxel
    y: tuple[Fraction, Fraction]
    eps_override: NoiseBox | None = None

    def __post_init__(self) -> None:
        if len(self.y) != 2:
            raise ValueError(f"Observation y must be 2D, got len={len(self.y)}")
        y_frac = (to_fraction(self.y[0]), to_fraction(self.y[1]))
        object.__setattr__(self, "y", y_frac)
        if self.eps_override is not None and len(self.eps_override.eps) != 2:
            raise ValueError("Observation2Taxel.eps_override must be 2D")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "action": self.action.to_dict(),
            "y": [str(self.y[0]), str(self.y[1])],
            "y_float": [float(self.y[0]), float(self.y[1])],
        }
        if self.eps_override is not None:
            out["eps_override"] = self.eps_override.to_dict()
        return out


@dataclass(frozen=True)
class TaskSpec:
    """Downstream task separation threshold (2*tau) and task distance metric.

    AP-T aligned collision semantics:
    - Dangerous collision (COLLISION): ``distance_exact(k_a, k_b) > delta`` (strict ``> 2*tau``).
    - Safe boundary (SEPARATED): ``distance_exact(k_a, k_b) <= delta`` (exact ``== 2*tau`` is safe).

    Supported metrics:
    - ``k1_abs``: |k1_a - k1_b|
    - ``stiffness_linf``: max(|k1_a - k1_b|, |k2_a - k2_b|)
    - ``stiffness_diff``: |(k1_a - k2_a) - (k1_b - k2_b)|
    - ``compliance_linf``: max(|1/k1_a - 1/k1_b|, |1/k2_a - 1/k2_b|)
    """

    delta: Fraction
    metric: Literal["k1_abs", "stiffness_linf", "stiffness_diff", "compliance_linf"] = "stiffness_linf"

    def __post_init__(self) -> None:
        delta_f = to_fraction(self.delta)
        if delta_f <= 0:
            raise ValueError(f"Task threshold delta must be positive, got {delta_f}")
        if self.metric not in ("k1_abs", "stiffness_linf", "stiffness_diff", "compliance_linf"):
            raise ValueError(f"Unknown task metric: {self.metric!r}")
        object.__setattr__(self, "delta", delta_f)

    def distance_exact(self, state_a: State2Taxel, state_b: State2Taxel) -> Fraction:
        """Exact task gap between two stiffness states."""
        if self.metric == "k1_abs":
            return abs(state_a.k1 - state_b.k1)
        if self.metric == "stiffness_linf":
            return max(abs(state_a.k1 - state_b.k1), abs(state_a.k2 - state_b.k2))
        if self.metric == "stiffness_diff":
            return abs((state_a.k1 - state_a.k2) - (state_b.k1 - state_b.k2))
        sa1, sa2 = state_a.compliance
        sb1, sb2 = state_b.compliance
        return max(abs(sa1 - sb1), abs(sa2 - sb2))

    def is_collision_gap_exact(self, state_a: State2Taxel, state_b: State2Taxel) -> bool:
        """True iff task gap > delta (strictly greater than 2*tau)."""
        return self.distance_exact(state_a, state_b) > self.delta

    def to_dict(self) -> dict[str, str]:
        return {"delta": str(self.delta), "metric": self.metric}


@dataclass(frozen=True)
class Taxel2PressModel:
    """Full 2-taxel coupled hard-saturation active pressing environment."""

    domain: StiffnessDomain
    action_bounds: ActionBounds
    coupling: CouplingKernel
    saturation: SaturationOperator
    noise: NoiseBox
    task: TaskSpec

    def __post_init__(self) -> None:
        if len(self.noise.eps) != 2:
            raise ValueError("Taxel2PressModel requires a 2D NoiseBox")

    def linear_matrix_exact(
        self, action: Action2Taxel
    ) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        """Return exact 2x2 matrix A(u) such that q(s, u) = A(u) @ s in compliance space."""
        f1, f2 = action.local_forces_exact
        (k00, k01), (k10, k11) = self.coupling.matrix_2x2_exact()
        return (
            (k00 * f1, k01 * f2),
            (k10 * f1, k11 * f2),
        )

    def pre_saturation_exact(
        self, state: State2Taxel, action: Action2Taxel
    ) -> tuple[Fraction, Fraction]:
        """Compute q(k, u) = K(c) @ (f1/k1, f2/k2) in exact Fraction arithmetic."""
        f1, f2 = action.local_forces_exact
        z = (f1 / state.k1, f2 / state.k2)
        return self.coupling.apply_2d_exact(z)

    def forward_exact(
        self, state: State2Taxel, action: Action2Taxel
    ) -> tuple[Fraction, Fraction]:
        """Compute exact nonlinear forward transform T(k, u) = phi_S(K(c) @ (f1/k1, f2/k2))."""
        q = self.pre_saturation_exact(state, action)
        return self.saturation.apply_2d_exact(q)

    def forward_float(
        self, state: State2Taxel, action: Action2Taxel
    ) -> tuple[float, float]:
        """Compute floating-point forward transform T(k, u)."""
        f1, f2 = action.local_forces_float
        z = (f1 / float(state.k1), f2 / float(state.k2))
        q = self.coupling.apply_2d_float(z)
        return self.saturation.apply_2d_float(q)

    def to_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain.to_dict(),
            "action_bounds": self.action_bounds.to_dict(),
            "coupling": self.coupling.to_dict(),
            "saturation": self.saturation.to_dict(),
            "noise": self.noise.to_dict(),
            "task": self.task.to_dict(),
        }
