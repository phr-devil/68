"""Pure-stdlib physical operators: coupling kernel K(c), saturation phi_S, noise box."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Sequence, Union

ScalarLike = Union[int, float, str, Fraction]


def to_fraction(value: ScalarLike) -> Fraction:
    """Convert a scalar to an exact Fraction without silent decimal rounding.

    - ``Fraction`` / ``int`` / ``str`` are converted exactly.
    - ``float`` is converted via ``Fraction(value)``, which is exact for the
      IEEE-754 binary float value.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, str)):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be converted to Fraction: {value}")
        return Fraction(value)
    raise TypeError(f"Unsupported scalar type for Fraction conversion: {type(value)!r}")


@dataclass(frozen=True)
class CouplingKernel:
    """Mechanical coupling kernel K(c) between tactile sensing elements.

    Supported modes for 2-taxel systems:
    - ``row_stochastic`` (default): K(c) = [[1 - c, c], [c, 1 - c]], c in [0, 1/2).
      Preserves uniform signal scale (row sums = 1) and K(0) = I.
    - ``unnormalized``: K(c) = [[1, c], [c, 1]], c in [0, 1).
    """

    c: Fraction
    mode: Literal["row_stochastic", "unnormalized"] = "row_stochastic"

    def __post_init__(self) -> None:
        c_frac = to_fraction(self.c)
        object.__setattr__(self, "c", c_frac)
        if self.mode == "row_stochastic":
            if not (Fraction(0) <= c_frac < Fraction(1, 2)):
                raise ValueError(
                    f"row_stochastic coupling requires 0 <= c < 1/2, got {c_frac}"
                )
        elif self.mode == "unnormalized":
            if not (Fraction(0) <= c_frac < Fraction(1)):
                raise ValueError(
                    f"unnormalized coupling requires 0 <= c < 1, got {c_frac}"
                )
        else:
            raise ValueError(f"Unknown coupling mode: {self.mode!r}")

    def matrix_2x2_exact(self) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        """Return exact 2x2 coupling matrix K(c) in Fraction arithmetic."""
        c = self.c
        diag = Fraction(1) - c if self.mode == "row_stochastic" else Fraction(1)
        return ((diag, c), (c, diag))

    def apply_2d_exact(self, z: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        """Apply K(c) to a 2D vector in exact Fraction arithmetic."""
        (k00, k01), (k10, k11) = self.matrix_2x2_exact()
        return (k00 * z[0] + k01 * z[1], k10 * z[0] + k11 * z[1])

    def apply_2d_float(self, z: tuple[float, float]) -> tuple[float, float]:
        """Apply K(c) to a 2D float vector."""
        c = float(self.c)
        diag = 1.0 - c if self.mode == "row_stochastic" else 1.0
        return (diag * z[0] + c * z[1], c * z[0] + diag * z[1])

    def to_dict(self) -> dict[str, str]:
        return {"c": str(self.c), "mode": self.mode}


@dataclass(frozen=True)
class SaturationOperator:
    """Sensor saturation operator phi_S(q).

    Modes:
    - ``hard`` (Stage 1 default): clip(q, s_min, s_max) — piecewise-linear, exact in Fraction.
    - ``soft_rational``: s_max * q / (s_max + |q|) for q >= 0 (shifted if s_min != 0) — exact in Fraction.
    - ``soft_tanh``: s_max * tanh(q / s_max) — float evaluation only (not exact rational).
    """

    s_max: Fraction
    s_min: Fraction = Fraction(0)
    mode: Literal["hard", "soft_rational", "soft_tanh"] = "hard"

    def __post_init__(self) -> None:
        s_min_f = to_fraction(self.s_min)
        s_max_f = to_fraction(self.s_max)
        object.__setattr__(self, "s_min", s_min_f)
        object.__setattr__(self, "s_max", s_max_f)
        if s_max_f <= s_min_f:
            raise ValueError(f"Saturation requires s_max > s_min, got [{s_min_f}, {s_max_f}]")
        if self.mode not in ("hard", "soft_rational", "soft_tanh"):
            raise ValueError(f"Unknown saturation mode: {self.mode!r}")

    def apply_scalar_exact(self, q: Fraction) -> Fraction:
        """Evaluate phi_S(q) in exact Fraction arithmetic."""
        if self.mode == "hard":
            if q < self.s_min:
                return self.s_min
            if q > self.s_max:
                return self.s_max
            return q
        if self.mode == "soft_rational":
            span = self.s_max - self.s_min
            shifted = q - self.s_min
            if shifted <= 0:
                return self.s_min
            return self.s_min + (span * shifted) / (span + shifted)
        raise NotImplementedError(
            "soft_tanh is transcendental; use outward-rounded interval bounds or hard/soft_rational mode"
        )

    def apply_2d_exact(self, q: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (self.apply_scalar_exact(q[0]), self.apply_scalar_exact(q[1]))

    def apply_scalar_float(self, q: float) -> float:
        s_min = float(self.s_min)
        s_max = float(self.s_max)
        if self.mode == "hard":
            return min(max(q, s_min), s_max)
        if self.mode == "soft_rational":
            span = s_max - s_min
            shifted = q - s_min
            if shifted <= 0.0:
                return s_min
            return s_min + (span * shifted) / (span + shifted)
        span = s_max - s_min
        return s_min + span * math.tanh(max(q - s_min, 0.0) / span)

    def apply_2d_float(self, q: tuple[float, float]) -> tuple[float, float]:
        return (self.apply_scalar_float(q[0]), self.apply_scalar_float(q[1]))

    def to_dict(self) -> dict[str, str]:
        return {"s_min": str(self.s_min), "s_max": str(self.s_max), "mode": self.mode}


@dataclass(frozen=True)
class NoiseBox:
    """Bounded l_infinity observation noise box: |w_i| <= eps_i."""

    eps: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        eps_fracs = tuple(to_fraction(e) for e in self.eps)
        if not eps_fracs:
            raise ValueError("NoiseBox requires at least one channel")
        for e in eps_fracs:
            if e < 0:
                raise ValueError(f"Noise bound must be non-negative, got {e}")
        object.__setattr__(self, "eps", eps_fracs)

    @classmethod
    def uniform(cls, dim: int, eps: ScalarLike) -> "NoiseBox":
        e = to_fraction(eps)
        return cls(tuple(e for _ in range(dim)))

    def contains_residual_exact(self, y_pred: Sequence[Fraction], y_obs: Sequence[Fraction]) -> bool:
        """Exact check: |y_pred_i - y_obs_i| <= eps_i for all channels."""
        if len(y_pred) != len(self.eps) or len(y_obs) != len(self.eps):
            raise ValueError("Dimension mismatch in NoiseBox.contains_residual_exact")
        return all(abs(p - o) <= e for p, o, e in zip(y_pred, y_obs, self.eps))

    def pairwise_indistinguishable_exact(
        self, y_a: Sequence[Fraction], y_b: Sequence[Fraction]
    ) -> bool:
        """Exact check: |y_a_i - y_b_i| <= 2 * eps_i for all channels."""
        if len(y_a) != len(self.eps) or len(y_b) != len(self.eps):
            raise ValueError("Dimension mismatch in NoiseBox.pairwise_indistinguishable_exact")
        return all(abs(a - b) <= 2 * e for a, b, e in zip(y_a, y_b, self.eps))

    def to_dict(self) -> dict[str, list[str]]:
        return {"eps": [str(e) for e in self.eps]}
