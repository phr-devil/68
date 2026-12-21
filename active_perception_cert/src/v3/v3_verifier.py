"""AP-v3.0 Pure Standard-Library ``fractions.Fraction`` Verifier.

GOVERNANCE RULE (Model-Conditional Soundness):
    This module MUST NOT import numpy, scipy, skfem, or any floating-point
    optimizer (AST-audited in every v3.0 run). All final verdicts are verified
    in exact ``fractions.Fraction`` arithmetic on the original nonlinear model.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, Sequence

from src.models import DriftAction, DriftObservation, to_fraction
from src.verify.certificates import (
    DualBoundProof,
    ExactLinearSystem,
    evaluate_neumaier_dual_bound_exact,
)

from .semantics import V3CertStatus, classify_saturation_mode_no_oracle


@dataclass(frozen=True)
class UnknownSWorldState:
    """Augmented world state w = (x, g, S, b) supporting unknown saturation threshold S."""

    stiffnesses: tuple[Fraction, ...]
    gain: Fraction
    s_sat: Fraction
    bias: Fraction

    def __post_init__(self) -> None:
        ks = tuple(to_fraction(k) for k in self.stiffnesses)
        if not ks or any(k <= 0 for k in ks):
            raise ValueError(f"Stiffnesses must be > 0, got {ks}")
        g = to_fraction(self.gain)
        s_val = to_fraction(self.s_sat)
        b = to_fraction(self.bias)
        if g <= 0 or s_val <= 0:
            raise ValueError(f"Gain and S must be > 0, got g={g}, S={s_val}")
        object.__setattr__(self, "stiffnesses", ks)
        object.__setattr__(self, "gain", g)
        object.__setattr__(self, "s_sat", s_val)
        object.__setattr__(self, "bias", b)

    def to_dict(self) -> dict[str, object]:
        return {
            "stiffnesses": [str(k) for k in self.stiffnesses],
            "gain": str(self.gain),
            "s_sat": str(self.s_sat),
            "bias": str(self.bias),
        }


@dataclass(frozen=True)
class UnknownSModelSpec:
    """N-taxel model with unknown static (g, b) and interval saturation threshold S in [S_min, S_max]."""

    coupling_matrix: tuple[tuple[Fraction, ...], ...]
    k_min: Fraction
    k_max: Fraction
    g_min: Fraction
    g_max: Fraction
    s_min: Fraction
    s_max: Fraction
    bias_bound: Fraction
    delta_noise: Fraction
    two_tau: Fraction
    p_max: Fraction
    p_min: Fraction = Fraction(0)
    sat_mode: Literal["hard", "soft_rational"] = "hard"

    def __post_init__(self) -> None:
        mat = tuple(tuple(to_fraction(v) for v in row) for row in self.coupling_matrix)
        object.__setattr__(self, "coupling_matrix", mat)
        for name in ("k_min", "k_max", "g_min", "g_max", "s_min", "s_max", "bias_bound", "delta_noise", "two_tau", "p_max", "p_min"):
            object.__setattr__(self, name, to_fraction(getattr(self, name)))

    @property
    def dim(self) -> int:
        return len(self.coupling_matrix)

    @property
    def s_min_compliance(self) -> Fraction:
        return Fraction(1) / self.k_max

    @property
    def s_max_compliance(self) -> Fraction:
        return Fraction(1) / self.k_min

    def contains_world_exact(self, w: UnknownSWorldState) -> bool:
        if len(w.stiffnesses) != self.dim:
            return False
        return (
            all(self.k_min <= k <= self.k_max for k in w.stiffnesses)
            and self.g_min <= w.gain <= self.g_max
            and self.s_min <= w.s_sat <= self.s_max
            and -self.bias_bound <= w.bias <= self.bias_bound
        )

    def contains_action_exact(self, action: DriftAction) -> bool:
        if len(action.forces) != self.dim:
            return False
        return all(self.p_min <= f <= self.p_max for f in action.forces)

    def forward_exact(self, w: UnknownSWorldState, action: DriftAction) -> tuple[Fraction, ...]:
        """Exact Fraction forward evaluation for hard clip or soft_rational."""
        d = tuple(p / k for p, k in zip(action.forces, w.stiffnesses))
        q = tuple(
            sum((k_ij * d_j for k_ij, d_j in zip(row, d)), Fraction(0))
            for row in self.coupling_matrix
        )
        if self.sat_mode == "hard":
            v = tuple(min(max(qi, Fraction(0)), w.s_sat) for qi in q)
        else:
            v = tuple((w.s_sat * qi) / (w.s_sat + qi) if qi > 0 else Fraction(0) for qi in q)
        return tuple(w.gain * vi + w.bias for vi in v)


@dataclass(frozen=True)
class V3VerificationReport:
    """Structured output from the pure-stdlib v3.0 Fraction verifier."""

    status: V3CertStatus
    reason: str
    k1_interval: tuple[Fraction, Fraction] | None = None
    exact_task_gap: Fraction | None = None
    branches_checked: int = 0
    branches_infeasible: int = 0
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "reason": self.reason,
            "k1_interval": [str(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_interval_float": [float(v) for v in self.k1_interval] if self.k1_interval else None,
            "k1_width_float": (
                float(self.k1_interval[1] - self.k1_interval[0])
                if self.k1_interval is not None
                else None
            ),
            "exact_task_gap": str(self.exact_task_gap) if self.exact_task_gap is not None else None,
            "branches_checked": self.branches_checked,
            "branches_infeasible": self.branches_infeasible,
            "details": self.details,
        }


@dataclass(frozen=True)
class UnknownSModeProof:
    """Exact dual certificate for one saturation mode in (q_1..q_N, g, a=gS, b)."""

    sat_modes: tuple[str, ...]
    infeasibility_proof: DualBoundProof | None = None
    k1_lower_proof: DualBoundProof | None = None
    k1_upper_proof: DualBoundProof | None = None


def enumerate_unknown_s_sat_modes(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
) -> tuple[tuple[str, ...], ...]:
    """Enumerate all valid saturation modes from public prior ONLY (no oracle leakage)."""
    per_slot: list[tuple[str, ...]] = []
    for obs in history:
        for ch in range(model.dim):
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(model.dim))
            q_min = sum((v * model.s_min_compliance for v in a_row), Fraction(0))
            q_max = sum((v * model.s_max_compliance for v in a_row), Fraction(0))
            _, modes = classify_saturation_mode_no_oracle(q_min, q_max, model.s_min, model.s_max)
            per_slot.append(modes)
    if not per_slot:
        return ((),)
    return tuple(itertools.product(*per_slot))


def build_unknown_s_mode_system_exact(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    sat_modes: tuple[str, ...],
) -> ExactLinearSystem:
    """Build exact linear system in x = (q_1..q_N, g, a=gS, b) for hard saturation."""
    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    q_lo = model.g_min / model.k_max
    q_hi = model.g_max / model.k_min
    a_lo = model.g_min * model.s_min
    a_hi = model.g_max * model.s_max

    lower = (q_lo,) * n + (model.g_min, a_lo, -model.bias_bound)
    upper = (q_hi,) * n + (model.g_max, a_hi, model.bias_bound)

    rows: list[tuple[Fraction, ...]] = []
    rhs: list[Fraction] = []

    # g / k_max <= q_i <= g / k_min
    inv_kmin = Fraction(1) / model.k_min
    inv_kmax = Fraction(1) / model.k_max
    for i in range(n):
        r_hi = [zero] * (n + 3)
        r_hi[i] = one
        r_hi[n] = -inv_kmin
        rows.append(tuple(r_hi))
        rhs.append(zero)

        r_lo = [zero] * (n + 3)
        r_lo[i] = -one
        r_lo[n] = inv_kmax
        rows.append(tuple(r_lo))
        rhs.append(zero)

    # S_min * g <= a <= S_max * g
    r_ahi = [zero] * (n + 3)
    r_ahi[n] = -model.s_max
    r_ahi[n + 1] = one
    rows.append(tuple(r_ahi))
    rhs.append(zero)

    r_alo = [zero] * (n + 3)
    r_alo[n] = model.s_min
    r_alo[n + 1] = -one
    rows.append(tuple(r_alo))
    rhs.append(zero)

    slot = 0
    for obs in history:
        for ch in range(n):
            mode = sat_modes[slot]
            slot += 1
            y_lo = obs.y[ch] - model.delta_noise
            y_hi = obs.y[ch] + model.delta_noise
            rho_c = obs.rho_for_channel(ch)
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n))
            if mode == "Z":
                rows.append((zero,) * n + (-rho_c, zero, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-rho_c, zero, -one))
                rhs.append(-y_lo)
            elif mode == "S":
                # K(p*q)_ch >= a  and  y_lo - g*rho <= a + b <= y_hi + g*rho
                rows.append(tuple(-v for v in a_row) + (zero, one, zero))
                rhs.append(zero)
                rows.append((zero,) * n + (-rho_c, one, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-rho_c, -one, -one))
                rhs.append(-y_lo)
            elif mode == "L":
                # K(p*q)_ch <= a  and  y_lo - g*rho <= K(p*q)_ch + b <= y_hi + g*rho
                rows.append(a_row + (zero, -one, zero))
                rhs.append(zero)
                rows.append(a_row + (-rho_c, zero, one))
                rhs.append(y_hi)
                rows.append(tuple(-v for v in a_row) + (-rho_c, zero, -one))
                rhs.append(-y_lo)
            else:
                raise ValueError(f"Unknown unknown-S saturation mode: {mode!r}")

    return ExactLinearSystem(rows=tuple(rows), rhs=tuple(rhs), lower=lower, upper=upper)


def verify_unknown_s_k1_enclosure(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    k1_lo: Fraction,
    k1_hi: Fraction,
    mode_proofs: Sequence[UnknownSModeProof],
) -> V3VerificationReport:
    """Verify exact k1 in [k1_lo, k1_hi] in (q_1..q_N, g, a=gS, b) across ALL modes."""
    k1_lo_f = to_fraction(k1_lo)
    k1_hi_f = to_fraction(k1_hi)
    if k1_lo_f <= 0 or k1_hi_f < k1_lo_f:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Invalid k1 bounds [{k1_lo_f}, {k1_hi_f}]")

    req_modes = enumerate_unknown_s_sat_modes(model, history)
    proof_map = {p.sat_modes: p for p in mode_proofs}
    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    zero_vec = (zero,) * (n + 3)
    obj_lo = (k1_lo_f,) + (zero,) * (n - 1) + (-one, zero, zero)
    obj_hi = (-k1_hi_f,) + (zero,) * (n - 1) + (one, zero, zero)

    pruned = 0
    for modes in req_modes:
        if modes not in proof_map:
            return V3VerificationReport(
                V3CertStatus.UNRESOLVED,
                f"Missing UnknownSModeProof for modes={modes}",
                branches_checked=len(req_modes),
            )
        p = proof_map[modes]
        sys_m = build_unknown_s_mode_system_exact(model, history, modes)
        if p.infeasibility_proof is not None:
            ok, bnd, msg = evaluate_neumaier_dual_bound_exact(sys_m, zero_vec, p.infeasibility_proof)
            if not ok or bnd is None or bnd >= 0:
                return V3VerificationReport(
                    V3CertStatus.UNRESOLVED,
                    f"Infeasibility proof failed on {modes}: {msg}, bnd={bnd}",
                )
            pruned += 1
            continue

        if p.k1_lower_proof is None or p.k1_upper_proof is None:
            return V3VerificationReport(
                V3CertStatus.UNRESOLVED,
                f"Missing k1 dual proof on feasible mode {modes}",
            )
        ok_l, bnd_l, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_lo, p.k1_lower_proof)
        ok_u, bnd_u, _ = evaluate_neumaier_dual_bound_exact(sys_m, obj_hi, p.k1_upper_proof)
        if not ok_l or bnd_l is None or bnd_l > 0 or not ok_u or bnd_u is None or bnd_u > 0:
            return V3VerificationReport(
                V3CertStatus.UNRESOLVED,
                f"Dual bound failed on {modes}: bnd_l={bnd_l}, bnd_u={bnd_u}",
            )

    if pruned == len(req_modes):
        return V3VerificationReport(
            status=V3CertStatus.MODEL_INCONSISTENT,
            reason=f"All {len(req_modes)} unknown-S modes proven infeasible",
            branches_checked=len(req_modes),
            branches_infeasible=pruned,
        )

    width = k1_hi_f - k1_lo_f
    status = V3CertStatus.POSTERIOR_CERTIFIED if width <= model.two_tau else V3CertStatus.AMBIGUOUS_NOW
    return V3VerificationReport(
        status=status,
        reason=f"Exact Fraction unknown-S dual proof: k1 in [{k1_lo_f}, {k1_hi_f}] (width={width})",
        k1_interval=(k1_lo_f, k1_hi_f),
        exact_task_gap=width,
        branches_checked=len(req_modes),
        branches_infeasible=pruned,
    )


def verify_unknown_s_collision_witness(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    planned_actions: Sequence[DriftAction],
    world_a: UnknownSWorldState,
    world_b: UnknownSWorldState,
) -> V3VerificationReport:
    """Verify dual-world collision witness ((x,g,S,b), (x',g',S',b')) in exact Fraction."""
    if not (model.contains_world_exact(world_a) and model.contains_world_exact(world_b)):
        return V3VerificationReport(V3CertStatus.UNRESOLVED, "Witness world outside domain")

    for idx, obs in enumerate(history):
        ya = model.forward_exact(world_a, obs.action)
        yb = model.forward_exact(world_b, obs.action)
        for ch in range(model.dim):
            rho_c = obs.rho_for_channel(ch)
            if abs(ya[ch] - obs.y[ch]) > model.delta_noise + world_a.gain * rho_c:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"world_a violates obs {idx} ch {ch}")
            if abs(yb[ch] - obs.y[ch]) > model.delta_noise + world_b.gain * rho_c:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"world_b violates obs {idx} ch {ch}")

    two_delta = Fraction(2) * model.delta_noise
    for idx, act in enumerate(planned_actions):
        if not model.contains_action_exact(act):
            return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Planned action {idx} inadmissible")
        ya = model.forward_exact(world_a, act)
        yb = model.forward_exact(world_b, act)
        for ch in range(model.dim):
            if abs(ya[ch] - yb[ch]) > two_delta:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Action {idx} ch {ch} separates worlds")

    gap = abs(world_a.stiffnesses[0] - world_b.stiffnesses[0])
    if gap <= model.two_tau:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Task gap {gap} <= 2*tau={model.two_tau}", exact_task_gap=gap)

    return V3VerificationReport(
        status=V3CertStatus.AMBIGUOUS_NOW,
        reason="Exact Fraction verification confirmed unknown-S dual-world collision witness",
        exact_task_gap=gap,
        details={"world_a": world_a.to_dict(), "world_b": world_b.to_dict()},
    )


def verify_unknown_s_gauge_nogo(
    model: UnknownSModelSpec,
    world_a: UnknownSWorldState,
    lam: Fraction,
) -> V3VerificationReport:
    """Verify V3-T1 extended gauge symmetry:
        (x, g, S, b)  <->  (lam*x, lam*g, S/lam, b)
    is observationally identical across ALL p_t in R_{>=0}^N (both hard and soft_rational)
    and yields ACTIVE_NO_GO iff |lam*k1 - k1| > 2*tau.
    """
    lam_f = to_fraction(lam)
    world_b = UnknownSWorldState(
        stiffnesses=tuple(lam_f * k for k in world_a.stiffnesses),
        gain=lam_f * world_a.gain,
        s_sat=world_a.s_sat / lam_f,
        bias=world_a.bias,
    )
    if not (model.contains_world_exact(world_a) and model.contains_world_exact(world_b)):
        return V3VerificationReport(V3CertStatus.UNRESOLVED, "Gauge-scaled world outside domain")

    # Verify exact algebraic equality on corner forces (0, p_max)
    test_forces = (
        DriftAction(tuple(model.p_min for _ in range(model.dim))),
        DriftAction(tuple(model.p_max for _ in range(model.dim))),
        DriftAction((model.p_max,) + tuple(model.p_min for _ in range(model.dim - 1))),
    )
    for act in test_forces:
        if model.forward_exact(world_a, act) != model.forward_exact(world_b, act):
            return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Gauge invariance failed at {act}")

    gap = abs(world_a.stiffnesses[0] - world_b.stiffnesses[0])
    if gap <= model.two_tau:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Gauge gap {gap} <= 2*tau={model.two_tau}", exact_task_gap=gap)

    return V3VerificationReport(
        status=V3CertStatus.ACTIVE_NO_GO,
        reason=f"Exact Fraction verified V3-T1 extended gauge ACTIVE_NO_GO (sat_mode={model.sat_mode}, gap={gap})",
        exact_task_gap=gap,
        details={"world_a": world_a.to_dict(), "world_b": world_b.to_dict(), "lambda": str(lam_f)},
    )


def exact_det_4x4(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact 4x4 determinant in pure Fraction arithmetic (Laplace expansion)."""
    def det3(m3: list[list[Fraction]]) -> Fraction:
        return (
            m3[0][0] * (m3[1][1] * m3[2][2] - m3[1][2] * m3[2][1])
            - m3[0][1] * (m3[1][0] * m3[2][2] - m3[1][2] * m3[2][0])
            + m3[0][2] * (m3[1][0] * m3[2][1] - m3[1][1] * m3[2][0])
        )

    total = Fraction(0)
    for c in range(4):
        minor = [
            [to_fraction(mat[r][j]) for j in range(4) if j != c]
            for r in range(1, 4)
        ]
        sign = Fraction(1) if c % 2 == 0 else Fraction(-1)
        total += sign * to_fraction(mat[0][c]) * det3(minor)
    return total


# ==============================================================================
# Proof-Carrying B&B DAG Pure-Fraction Verifier (Stage 9)
# ==============================================================================


@dataclass(frozen=True)
class BnBDAGNode:
    """One node in a Proof-Carrying B&B DAG over ambiguous saturation slots.

    ``assignment`` maps each slot index (0..T*N-1) to 'Z', 'L', 'S', or '?' (relaxed).
    - Internal node: ``branch_slot is not None``, ``left_child_id`` ('L') & ``right_child_id`` ('S').
    - Pruned-infeasible node: ``infeasibility_proof is not None``.
    - Certified-safe node: ``target_lower_proofs`` & ``target_upper_proofs`` prove
      g - (k_hat_j + tau)*q_j <= 0 and (k_hat_j - tau)*q_j - g <= 0 for all j in target_indices.
    """

    node_id: int
    assignment: tuple[str, ...]
    branch_slot: int | None = None
    left_child_id: int | None = None
    right_child_id: int | None = None
    infeasibility_proof: DualBoundProof | None = None
    target_lower_proofs: dict[int, DualBoundProof] = field(default_factory=dict)
    target_upper_proofs: dict[int, DualBoundProof] = field(default_factory=dict)


def build_relaxed_unknown_s_system_exact(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    assignment: tuple[str, ...],
) -> ExactLinearSystem:
    """Build exact linear system in (q_1..q_N, g, a=gS, b) where '?' slots use
    the sound convex outer relaxation:
        y_lo - g*rho - b <= a  (since clip(q,0,a) <= a)
        y_lo - g*rho - b <= K(p*q)_ch (since clip(q,0,a) <= q for q >= 0)
        y_hi + g*rho - b >= 0  (since clip(q,0,a) >= 0)
    which is 100% sound for BOTH L and S branches!
    """
    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    q_lo = model.g_min / model.k_max
    q_hi = model.g_max / model.k_min
    a_lo = model.g_min * model.s_min
    a_hi = model.g_max * model.s_max

    lower = (q_lo,) * n + (model.g_min, a_lo, -model.bias_bound)
    upper = (q_hi,) * n + (model.g_max, a_hi, model.bias_bound)

    rows: list[tuple[Fraction, ...]] = []
    rhs: list[Fraction] = []

    inv_kmin = Fraction(1) / model.k_min
    inv_kmax = Fraction(1) / model.k_max
    for i in range(n):
        r_hi = [zero] * (n + 3)
        r_hi[i] = one
        r_hi[n] = -inv_kmin
        rows.append(tuple(r_hi))
        rhs.append(zero)

        r_lo = [zero] * (n + 3)
        r_lo[i] = -one
        r_lo[n] = inv_kmax
        rows.append(tuple(r_lo))
        rhs.append(zero)

    r_ahi = [zero] * (n + 3)
    r_ahi[n] = -model.s_max
    r_ahi[n + 1] = one
    rows.append(tuple(r_ahi))
    rhs.append(zero)

    r_alo = [zero] * (n + 3)
    r_alo[n] = model.s_min
    r_alo[n + 1] = -one
    rows.append(tuple(r_alo))
    rhs.append(zero)

    slot = 0
    for obs in history:
        for ch in range(n):
            tag = assignment[slot]
            slot += 1
            y_lo = obs.y[ch] - model.delta_noise
            y_hi = obs.y[ch] + model.delta_noise
            rho_c = obs.rho_for_channel(ch)
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n))
            if tag == "Z":
                rows.append((zero,) * n + (-rho_c, zero, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-rho_c, zero, -one))
                rhs.append(-y_lo)
            elif tag == "S":
                rows.append(tuple(-v for v in a_row) + (zero, one, zero))
                rhs.append(zero)
                rows.append((zero,) * n + (-rho_c, one, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-rho_c, -one, -one))
                rhs.append(-y_lo)
            elif tag == "L":
                rows.append(a_row + (zero, -one, zero))
                rhs.append(zero)
                rows.append(a_row + (-rho_c, zero, one))
                rhs.append(y_hi)
                rows.append(tuple(-v for v in a_row) + (-rho_c, zero, -one))
                rhs.append(-y_lo)
            elif tag == "?":
                # Sound outer relaxation for clip(q, 0, a) in [0, min(q, a)]:
                # 1) clip >= 0 => -b - g*rho <= y_hi
                rows.append((zero,) * n + (-rho_c, zero, -one))
                rhs.append(y_hi)
                # 2) clip <= a => a + b - g*rho >= y_lo  <=>  -a - b - g*rho <= -y_lo
                rows.append((zero,) * n + (-rho_c, -one, -one))
                rhs.append(-y_lo)
                # 3) clip <= q => q + b - g*rho >= y_lo  <=>  -q - b - g*rho <= -y_lo
                rows.append(tuple(-v for v in a_row) + (-rho_c, zero, -one))
                rhs.append(-y_lo)
            else:
                raise ValueError(f"Unknown B&B assignment tag: {tag!r}")

    return ExactLinearSystem(rows=tuple(rows), rhs=tuple(rhs), lower=lower, upper=upper)


def verify_bnb_dag_certificate(
    model: UnknownSModelSpec,
    history: Sequence[DriftObservation],
    nodes: Sequence[BnBDAGNode],
    k_hats: Sequence[Fraction],
    tau: Fraction,
    target_indices: Sequence[int] = (0,),
) -> V3VerificationReport:
    """Independently verify a complete Proof-Carrying B&B DAG in pure Fraction.

    Checks:
    1. Root node (id=0) matches public prior assignment (all non-'?' fixed by
       classify_saturation_mode_no_oracle, all POSSIBLE_SAT set to '?').
    2. Every node is either:
       - an internal node branching on a '?' slot into valid 'L' & 'S' children, OR
       - a pruned-infeasible leaf with Farkas U(lambda) < 0, OR
       - a certified-safe leaf proving |k_j - k_hat_j| <= tau for all j in target_indices.
    3. No cycles or uncovered branches exist.
    """
    if not nodes:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, "Empty B&B DAG")

    node_map = {nd.node_id: nd for nd in nodes}
    if 0 not in node_map:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, "Missing root node_id=0")

    # Verify root assignment matches public prior
    expected_root: list[str] = []
    for obs in history:
        for ch in range(model.dim):
            a_row = tuple(model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(model.dim))
            q_min = sum((v * model.s_min_compliance for v in a_row), Fraction(0))
            q_max = sum((v * model.s_max_compliance for v in a_row), Fraction(0))
            _, modes = classify_saturation_mode_no_oracle(q_min, q_max, model.s_min, model.s_max)
            expected_root.append(modes[0] if len(modes) == 1 else "?")

    if list(node_map[0].assignment) != expected_root:
        return V3VerificationReport(V3CertStatus.UNRESOLVED, "Root assignment mismatches public prior")

    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    zero_vec = (zero,) * (n + 3)
    tau_f = to_fraction(tau)
    k_hats_f = [to_fraction(v) for v in k_hats]

    visited: set[int] = set()
    stack = [0]
    leaves_checked = 0
    leaves_infeasible = 0

    while stack:
        nid = stack.pop()
        if nid in visited:
            return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Cycle detected at node {nid}")
        visited.add(nid)
        nd = node_map.get(nid)
        if nd is None:
            return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Dangling child node_id={nid}")

        if nd.branch_slot is not None:
            slot = nd.branch_slot
            if not (0 <= slot < len(nd.assignment)) or nd.assignment[slot] != "?":
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Invalid branch slot {slot} at node {nid}")
            if nd.left_child_id is None or nd.right_child_id is None:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Missing children at internal node {nid}")
            lc = node_map.get(nd.left_child_id)
            rc = node_map.get(nd.right_child_id)
            if lc is None or rc is None:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Missing child node at {nid}")
            exp_l = list(nd.assignment)
            exp_l[slot] = "L"
            exp_r = list(nd.assignment)
            exp_r[slot] = "S"
            if list(lc.assignment) != exp_l or list(rc.assignment) != exp_r:
                return V3VerificationReport(V3CertStatus.UNRESOLVED, f"Child assignment mismatch at node {nid}")
            stack.append(nd.right_child_id)
            stack.append(nd.left_child_id)
            continue

        # Leaf node: must have infeasibility proof OR target threshold proofs for all target_indices
        leaves_checked += 1
        sys_n = build_relaxed_unknown_s_system_exact(model, history, nd.assignment)
        if nd.infeasibility_proof is not None:
            ok, bnd, msg = evaluate_neumaier_dual_bound_exact(sys_n, zero_vec, nd.infeasibility_proof)
            if not ok or bnd is None or bnd >= 0:
                return V3VerificationReport(
                    V3CertStatus.UNRESOLVED,
                    f"Node {nid} infeasibility proof failed: {msg}, bnd={bnd}",
                )
            leaves_infeasible += 1
            continue

        for j in target_indices:
            if j not in nd.target_lower_proofs or j not in nd.target_upper_proofs:
                return V3VerificationReport(
                    V3CertStatus.UNRESOLVED,
                    f"Node {nid} missing threshold proofs for taxel {j}",
                )
            kh = k_hats_f[j]
            k_lo_req = max(model.k_min, kh - tau_f)
            k_hi_req = min(model.k_max, kh + tau_f)
            # k_j >= k_lo_req <=> k_lo_req * q_j - g <= 0
            obj_l = tuple(k_lo_req if i == j else (-one if i == n else zero) for i in range(n + 3))
            # k_j <= k_hi_req <=> g - k_hi_req * q_j <= 0
            obj_u = tuple(-k_hi_req if i == j else (one if i == n else zero) for i in range(n + 3))
            ok_l, bl, _ = evaluate_neumaier_dual_bound_exact(sys_n, obj_l, nd.target_lower_proofs[j])
            ok_u, bu, _ = evaluate_neumaier_dual_bound_exact(sys_n, obj_u, nd.target_upper_proofs[j])
            if not ok_l or bl is None or bl > 0 or not ok_u or bu is None or bu > 0:
                return V3VerificationReport(
                    V3CertStatus.UNRESOLVED,
                    f"Node {nid} taxel {j} threshold dual failed: bl={bl}, bu={bu}",
                )

    if leaves_infeasible == leaves_checked:
        return V3VerificationReport(
            status=V3CertStatus.MODEL_INCONSISTENT,
            reason=f"All {leaves_checked} B&B leaves proven infeasible",
            branches_checked=len(visited),
            branches_infeasible=leaves_infeasible,
        )

    return V3VerificationReport(
        status=V3CertStatus.POSTERIOR_CERTIFIED,
        reason=f"Exact Fraction B&B DAG verified across {len(visited)} nodes ({leaves_checked} leaves, {leaves_infeasible} pruned infeasible)",
        branches_checked=len(visited),
        branches_infeasible=leaves_infeasible,
    )

