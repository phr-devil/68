"""Exact pure-stdlib Fraction verifier for COLLISION and SEPARATED certificates.

This module uses ONLY Python standard library modules and ``src.models`` (which is
itself pure standard library). No floating-point tolerances are ever used.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Mapping, Sequence

from src.models import (
    Action2Taxel,
    DriftAction,
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
    Observation2Taxel,
    State2Taxel,
    Taxel2PressModel,
    to_fraction,
)


class CertStatus(str, Enum):
    """Canonical certification verdict."""

    SEPARATED = "SEPARATED"
    COLLISION = "COLLISION"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class CollisionWitness:
    """Candidate pair of indistinguishable states with unsafe task gap."""

    state_a: State2Taxel
    state_b: State2Taxel

    def to_dict(self) -> dict[str, object]:
        return {
            "state_a": self.state_a.to_dict(),
            "state_b": self.state_b.to_dict(),
        }


@dataclass(frozen=True)
class DualBoundProof:
    """Non-negative rational dual multipliers certifying max c^T x <= U(lambda).

    For ``A x <= b`` and ``x_L <= x <= x_U``, any ``lambdas >= 0`` yields an
    exact, tolerance-free sound upper bound (Neumaier-Shcherbina, 2004):
        r = c - A^T lambda
        U(lambda) = lambda^T b + sum_j max(r_j * x_L[j], r_j * x_U[j]).
    """

    lambdas: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lambdas", tuple(to_fraction(v) for v in self.lambdas))


@dataclass(frozen=True)
class BranchDualProof:
    """Certificate for one polyhedral saturation branch of the pairwise system.

    Either:
    - ``infeasibility_proof`` is provided (certifying ``max 0^T x < 0``, i.e. empty branch), OR
    - ``objective_proofs`` maps each required objective name to a ``DualBoundProof``
      certifying that the task gap is ``<= delta`` (AP-T safe boundary) on this branch.

    Optional branch-local compliance lower-bound proofs ``branch_lower_proofs``
    (keys: ``"s1_a"``, ``"s2_a"``, ``"s1_b"``, ``"s2_b"``) tighten the exact
    stiffness-to-compliance threshold on this specific branch.
    """

    branch_key: tuple[str, ...]
    infeasibility_proof: DualBoundProof | None = None
    objective_proofs: Mapping[str, DualBoundProof] = field(default_factory=dict)
    branch_lower_proofs: Mapping[str, DualBoundProof] = field(default_factory=dict)


@dataclass(frozen=True)
class SeparationCertificate:
    """Complete rational certificate claiming no unsafe collision pair exists.

    Optionally includes dual proofs tightening the compliance lower bounds
    ``s1_lower_proof`` / ``s2_lower_proof`` on the single-state feasible set F(H),
    which tightens the exact nonlinear stiffness-to-compliance Lipschitz factor
    ``1 / s_i_L^2``.
    """

    branch_proofs: tuple[BranchDualProof, ...]
    s1_lower_proof: DualBoundProof | None = None
    s2_lower_proof: DualBoundProof | None = None


@dataclass(frozen=True)
class ExactLinearSystem:
    """Exact rational linear inequality system A x <= b with box bounds x_L <= x <= x_U."""

    rows: tuple[tuple[Fraction, ...], ...]
    rhs: tuple[Fraction, ...]
    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    trivially_infeasible: bool = False
    infeasibility_reason: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Structured output from the independent exact Fraction verifier."""

    status: CertStatus
    reason: str
    exact_task_gap: Fraction | None = None
    exact_max_dual_bound: Fraction | None = None
    branches_checked: int = 0
    branches_infeasible: int = 0
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "reason": self.reason,
            "exact_task_gap": str(self.exact_task_gap) if self.exact_task_gap is not None else None,
            "exact_task_gap_float": (
                float(self.exact_task_gap) if self.exact_task_gap is not None else None
            ),
            "exact_max_dual_bound": (
                str(self.exact_max_dual_bound) if self.exact_max_dual_bound is not None else None
            ),
            "exact_max_dual_bound_float": (
                float(self.exact_max_dual_bound) if self.exact_max_dual_bound is not None else None
            ),
            "branches_checked": self.branches_checked,
            "branches_infeasible": self.branches_infeasible,
            "details": self.details,
        }


def evaluate_neumaier_dual_bound_exact(
    system: ExactLinearSystem,
    objective: Sequence[Fraction],
    proof: DualBoundProof,
) -> tuple[bool, Fraction | None, str]:
    """Compute exact Neumaier-Shcherbina sound upper bound in Fraction arithmetic.

    Returns ``(ok, bound, message)``. ``ok`` is False only if ``proof`` is
    malformed (wrong length or negative multiplier).
    """
    m = len(system.rows)
    n = len(system.lower)
    if len(objective) != n:
        return (False, None, f"Objective dim {len(objective)} != system dim {n}")
    if len(proof.lambdas) != m:
        return (False, None, f"Dual multiplier length {len(proof.lambdas)} != num rows {m}")
    for idx, lam in enumerate(proof.lambdas):
        if lam < 0:
            return (False, None, f"Negative dual multiplier at row {idx}: {lam}")

    # residual r = c - A^T lambda
    residual = [to_fraction(c_j) for c_j in objective]
    for row, lam in zip(system.rows, proof.lambdas):
        if lam == 0:
            continue
        for j in range(n):
            residual[j] -= lam * row[j]

    bound = Fraction(0)
    for b_i, lam in zip(system.rhs, proof.lambdas):
        if lam != 0:
            bound += lam * b_i

    for j in range(n):
        r_j = residual[j]
        if r_j == 0:
            continue
        term_l = r_j * system.lower[j]
        term_u = r_j * system.upper[j]
        bound += term_l if term_l >= term_u else term_u

    return (True, bound, "ok")


def build_history_system_exact(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
) -> ExactLinearSystem:
    """Build exact 2D compliance-space polytope F(H) = {s in [s_L, s_U] : A s <= b}.

    Valid for ``model.saturation.mode == "hard"`` (monotone clip).
    """
    if model.saturation.mode != "hard":
        raise ValueError(
            f"Exact polyhedral set inversion requires hard saturation, got {model.saturation.mode!r}"
        )

    (s1_l, s1_u), (s2_l, s2_u) = model.domain.compliance_bounds
    s_min = model.saturation.s_min
    s_max = model.saturation.s_max

    rows: list[tuple[Fraction, Fraction]] = []
    rhs: list[Fraction] = []

    for step_idx, obs in enumerate(history):
        if not model.action_bounds.contains_exact(obs.action):
            return ExactLinearSystem(
                rows=(),
                rhs=(),
                lower=(s1_l, s2_l),
                upper=(s1_u, s2_u),
                trivially_infeasible=True,
                infeasibility_reason=f"History step {step_idx} action outside ActionBounds",
            )
        a_mat = model.linear_matrix_exact(obs.action)
        obs_noise = obs.eps_override if obs.eps_override is not None else model.noise
        for ch in range(2):
            y_c = obs.y[ch]
            eps_c = obs_noise.eps[ch]
            lo_y = y_c - eps_c
            hi_y = y_c + eps_c
            if lo_y > s_max or hi_y < s_min:
                return ExactLinearSystem(
                    rows=(),
                    rhs=(),
                    lower=(s1_l, s2_l),
                    upper=(s1_u, s2_u),
                    trivially_infeasible=True,
                    infeasibility_reason=(
                        f"History step {step_idx} ch {ch} noise box [{lo_y}, {hi_y}] "
                        f"disjoint from saturation range [{s_min}, {s_max}]"
                    ),
                )
            a0, a1 = a_mat[ch]
            # Lower bound on q_ch: q_ch >= lo_y  <=>  -a0*s1 - a1*s2 <= -lo_y
            if lo_y > s_min:
                rows.append((-a0, -a1))
                rhs.append(-lo_y)
            # Upper bound on q_ch: q_ch <= hi_y  <=>  a0*s1 + a1*s2 <= hi_y
            if hi_y < s_max:
                rows.append((a0, a1))
                rhs.append(hi_y)

    return ExactLinearSystem(
        rows=tuple(rows),
        rhs=tuple(rhs),
        lower=(s1_l, s2_l),
        upper=(s1_u, s2_u),
    )


def enumerate_branch_keys(
    model: Taxel2PressModel,
    planned_actions: Sequence[Action2Taxel],
) -> tuple[tuple[str, ...], ...]:
    """Enumerate the complete exact set of pairwise saturation branches.

    For each planned action and each channel i in {0, 1}:
    - If 2*eps_i >= s_max - s_min: channel always collides -> ("ALL",)
    - Otherwise: exact 3-way cover ("L", "A", "U"):
        * "L": q_a <= s_min + 2*eps_i and q_b <= s_min + 2*eps_i
        * "A": |q_a - q_b| <= 2*eps_i
        * "U": q_a >= s_max - 2*eps_i and q_b >= s_max - 2*eps_i
    """
    if model.saturation.mode != "hard":
        raise ValueError(
            f"Exact branch enumeration requires hard saturation, got {model.saturation.mode!r}"
        )
    span = model.saturation.s_max - model.saturation.s_min
    per_slot: list[tuple[str, ...]] = []
    for _ in planned_actions:
        for ch in range(2):
            if 2 * model.noise.eps[ch] >= span:
                per_slot.append(("ALL",))
            else:
                per_slot.append(("L", "A", "U"))
    if not per_slot:
        return ((),)
    return tuple(itertools.product(*per_slot))


def build_pairwise_branch_system_exact(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    planned_actions: Sequence[Action2Taxel],
    branch_key: tuple[str, ...],
    s_lower_override: tuple[Fraction, Fraction] | None = None,
) -> ExactLinearSystem:
    """Build exact 4D compliance-space system for x = (s1_a, s2_a, s1_b, s2_b).

    Includes:
    - All history observation constraints on both s_a and s_b.
    - Pairwise collision branch constraints for every planned action & channel.
    """
    hist_sys = build_history_system_exact(model, history)
    s1_l, s2_l = hist_sys.lower
    s1_u, s2_u = hist_sys.upper
    if s_lower_override is not None:
        s1_l = max(s1_l, s_lower_override[0])
        s2_l = max(s2_l, s_lower_override[1])

    lower4 = (s1_l, s2_l, s1_l, s2_l)
    upper4 = (s1_u, s2_u, s1_u, s2_u)

    if hist_sys.trivially_infeasible:
        return ExactLinearSystem(
            rows=(),
            rhs=(),
            lower=lower4,
            upper=upper4,
            trivially_infeasible=True,
            infeasibility_reason=hist_sys.infeasibility_reason,
        )

    expected_slots = 2 * len(planned_actions)
    if len(branch_key) != expected_slots:
        raise ValueError(
            f"branch_key length {len(branch_key)} != expected {expected_slots}"
        )

    rows: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    rhs: list[Fraction] = []
    zero = Fraction(0)

    # History constraints on s_a (vars 0, 1) and s_b (vars 2, 3)
    for (r0, r1), b_val in zip(hist_sys.rows, hist_sys.rhs):
        rows.append((r0, r1, zero, zero))
        rhs.append(b_val)
        rows.append((zero, zero, r0, r1))
        rhs.append(b_val)

    s_min = model.saturation.s_min
    s_max = model.saturation.s_max

    slot = 0
    for act_idx, act in enumerate(planned_actions):
        if not model.action_bounds.contains_exact(act):
            return ExactLinearSystem(
                rows=(),
                rhs=(),
                lower=lower4,
                upper=upper4,
                trivially_infeasible=True,
                infeasibility_reason=f"Planned action {act_idx} outside ActionBounds",
            )
        a_mat = model.linear_matrix_exact(act)
        for ch in range(2):
            tag = branch_key[slot]
            slot += 1
            eps2 = 2 * model.noise.eps[ch]
            a0, a1 = a_mat[ch]
            if tag == "ALL":
                continue
            elif tag == "L":
                # q_a <= s_min + 2*eps and q_b <= s_min + 2*eps
                bound = s_min + eps2
                rows.append((a0, a1, zero, zero))
                rhs.append(bound)
                rows.append((zero, zero, a0, a1))
                rhs.append(bound)
            elif tag == "U":
                # q_a >= s_max - 2*eps and q_b >= s_max - 2*eps
                bound = -(s_max - eps2)
                rows.append((-a0, -a1, zero, zero))
                rhs.append(bound)
                rows.append((zero, zero, -a0, -a1))
                rhs.append(bound)
            elif tag == "A":
                # |q_a - q_b| <= 2*eps
                rows.append((a0, a1, -a0, -a1))
                rhs.append(eps2)
                rows.append((-a0, -a1, a0, a1))
                rhs.append(eps2)
            else:
                raise ValueError(f"Unknown branch tag: {tag!r}")

    return ExactLinearSystem(
        rows=tuple(rows),
        rhs=tuple(rhs),
        lower=lower4,
        upper=upper4,
    )


def verify_collision_witness(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    planned_actions: Sequence[Action2Taxel],
    witness: CollisionWitness,
) -> VerificationReport:
    """Independently verify a proposed collision witness on the exact nonlinear model.

    Returns ``CertStatus.COLLISION`` if and only if every domain, observation,
    pairwise indistinguishability, and task-gap condition holds in exact
    ``Fraction`` arithmetic. Otherwise returns ``CertStatus.UNRESOLVED``.
    """
    ka = witness.state_a
    kb = witness.state_b

    if not model.domain.contains_exact(ka):
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness state_a {ka} outside stiffness domain",
        )
    if not model.domain.contains_exact(kb):
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness state_b {kb} outside stiffness domain",
        )

    for idx, obs in enumerate(history):
        if not model.action_bounds.contains_exact(obs.action):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"History action {idx} outside ActionBounds",
            )
        ya = model.forward_exact(ka, obs.action)
        yb = model.forward_exact(kb, obs.action)
        obs_noise = obs.eps_override if obs.eps_override is not None else model.noise
        if not obs_noise.contains_residual_exact(ya, obs.y):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Witness state_a violates history step {idx}: T={ya}, y={obs.y}",
            )
        if not obs_noise.contains_residual_exact(yb, obs.y):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Witness state_b violates history step {idx}: T={yb}, y={obs.y}",
            )

    for idx, act in enumerate(planned_actions):
        if not model.action_bounds.contains_exact(act):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Planned action {idx} outside ActionBounds",
            )
        ya = model.forward_exact(ka, act)
        yb = model.forward_exact(kb, act)
        if not model.noise.pairwise_indistinguishable_exact(ya, yb):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=(
                    f"Witness pair separated by planned action {idx}: "
                    f"T(ka)={ya}, T(kb)={yb}, 2*eps={tuple(2*e for e in model.noise.eps)}"
                ),
            )

    gap = model.task.distance_exact(ka, kb)
    if gap <= model.task.delta:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness task gap {gap} <= delta {model.task.delta} (AP-T requires strict > 2*tau)",
            exact_task_gap=gap,
        )

    return VerificationReport(
        status=CertStatus.COLLISION,
        reason="Exact Fraction verification confirmed collision witness on nonlinear model",
        exact_task_gap=gap,
        details={"witness": witness.to_dict()},
    )


def verify_universal_action_collision_witness(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    witness: CollisionWitness,
) -> VerificationReport:
    """Prove in exact Fraction arithmetic that ``witness`` is unbreakable by ANY
    admissible next action u in [F_min, F_max] x [alpha_min, alpha_max] (Active No-Go).

    Because pre-saturation q_i(k, (F, alpha)) is affine in alpha and homogeneous
    linear in F >= 0, checking extreme corners of the action box yields an exact
    universal certificate over the continuous action set.
    """
    base_rep = verify_collision_witness(model, history, (), witness)
    if base_rep.status != CertStatus.COLLISION:
        return base_rep

    if model.saturation.mode != "hard":
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Universal Active No-Go verifier requires hard saturation, got {model.saturation.mode!r}",
        )

    ka, kb = witness.state_a, witness.state_b
    ab = model.action_bounds
    corners_fmin = (
        Action2Taxel(force=ab.f_min, alpha=ab.alpha_min),
        Action2Taxel(force=ab.f_min, alpha=ab.alpha_max),
    )
    corners_fmax = (
        Action2Taxel(force=ab.f_max, alpha=ab.alpha_min),
        Action2Taxel(force=ab.f_max, alpha=ab.alpha_max),
    )
    all_corners = corners_fmin + corners_fmax

    s_min = model.saturation.s_min
    s_max = model.saturation.s_max
    channel_proofs: list[str] = []

    for ch in range(2):
        eps2 = 2 * model.noise.eps[ch]
        # 1) Universal upper-saturation indistinguishability:
        #    q_ch(ka, u) >= S_max - 2*eps and q_ch(kb, u) >= S_max - 2*eps at (F_min, alpha_min/max)
        #    Since q_ch >= 0 is linear in F >= F_min and affine in alpha, holds for ALL (F, alpha).
        if all(
            model.pre_saturation_exact(ka, u)[ch] >= s_max - eps2
            and model.pre_saturation_exact(kb, u)[ch] >= s_max - eps2
            for u in corners_fmin
        ):
            channel_proofs.append(f"ch{ch}:universal_upper_saturation")
            continue

        # 2) Universal lower-saturation indistinguishability at F_max corners
        if all(
            model.pre_saturation_exact(ka, u)[ch] <= s_min + eps2
            and model.pre_saturation_exact(kb, u)[ch] <= s_min + eps2
            for u in corners_fmax
        ):
            channel_proofs.append(f"ch{ch}:universal_lower_saturation")
            continue

        # 3) Universal active-regime indistinguishability: |q_a - q_b| <= 2*eps at all 4 corners
        if all(
            abs(model.pre_saturation_exact(ka, u)[ch] - model.pre_saturation_exact(kb, u)[ch]) <= eps2
            for u in all_corners
        ):
            channel_proofs.append(f"ch{ch}:universal_linear_indistinguishable")
            continue

        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Channel {ch} not universally indistinguishable over action box",
            exact_task_gap=base_rep.exact_task_gap,
        )

    return VerificationReport(
        status=CertStatus.COLLISION,
        reason=(
            "Exact Fraction verification confirmed Active No-Go witness is unbreakable "
            f"across entire action box ({', '.join(channel_proofs)})"
        ),
        exact_task_gap=base_rep.exact_task_gap,
        details={"witness": witness.to_dict(), "channel_proofs": channel_proofs},
    )


def _exact_stiffness_compliance_threshold(delta: Fraction, s_lower: Fraction) -> Fraction | None:
    """Exact zero-gap threshold tau on |s_b - s_a| guaranteeing |k_a - k_b| <= delta.

    Proof: If k_a - k_b > delta with s_a >= s_lower > 0, then:
      - If delta * s_lower >= 1: k_a <= 1/s_lower <= delta, impossible (returns None -> trivially safe).
      - If delta * s_lower < 1: k_b < 1/s_lower - delta => s_b > s_lower / (1 - delta * s_lower),
        so s_b - s_a = (k_a - k_b) * s_a * s_b > delta * s_lower^2 / (1 - delta * s_lower).
    Contrapositive: s_b - s_a <= tau => k_a - k_b <= delta (exact, zero relaxation gap).
    """
    prod = delta * s_lower
    if prod >= 1:
        return None
    return (delta * s_lower * s_lower) / (Fraction(1) - prod)


def required_task_objectives(
    model: Taxel2PressModel,
    s1_lower: Fraction,
    s2_lower: Fraction,
) -> dict[str, tuple[tuple[Fraction, Fraction, Fraction, Fraction], Fraction]]:
    """Return exact linear objectives c^T x and upper-bound thresholds tau
    such that ``max c^T x <= tau`` for all objectives proves ``d_task(k_a, k_b) <= delta``.

    Variables are x = (s1_a, s2_a, s1_b, s2_b) with s_i = 1 / k_i >= s_i_lower > 0.
    """
    zero = Fraction(0)
    one = Fraction(1)
    delta = model.task.delta

    if model.task.metric == "k1_abs":
        tau1 = _exact_stiffness_compliance_threshold(delta, s1_lower)
        if tau1 is None:
            return {}
        return {
            "s1_a_minus_b": ((one, zero, -one, zero), tau1),
            "s1_b_minus_a": ((-one, zero, one, zero), tau1),
        }

    if model.task.metric == "compliance_linf":
        return {
            "s1_a_minus_b": ((one, zero, -one, zero), delta),
            "s1_b_minus_a": ((-one, zero, one, zero), delta),
            "s2_a_minus_b": ((zero, one, zero, -one), delta),
            "s2_b_minus_a": ((zero, -one, zero, one), delta),
        }

    if model.task.metric == "stiffness_linf":
        objs: dict[str, tuple[tuple[Fraction, Fraction, Fraction, Fraction], Fraction]] = {}
        tau1 = _exact_stiffness_compliance_threshold(delta, s1_lower)
        if tau1 is not None:
            objs["s1_a_minus_b"] = ((one, zero, -one, zero), tau1)
            objs["s1_b_minus_a"] = ((-one, zero, one, zero), tau1)
        tau2 = _exact_stiffness_compliance_threshold(delta, s2_lower)
        if tau2 is not None:
            objs["s2_a_minus_b"] = ((zero, one, zero, -one), tau2)
            objs["s2_b_minus_a"] = ((zero, -one, zero, one), tau2)
        return objs

    if model.task.metric == "stiffness_diff":
        w1 = Fraction(1) / (s1_lower * s1_lower)
        w2 = Fraction(1) / (s2_lower * s2_lower)
        return {
            "diff_pp": ((w1, w2, -w1, -w2), delta),
            "diff_pm": ((w1, -w2, -w1, w2), delta),
            "diff_mp": ((-w1, w2, w1, -w2), delta),
            "diff_mm": ((-w1, -w2, w1, w2), delta),
        }

    raise ValueError(f"Unsupported task metric: {model.task.metric!r}")


def verify_separation_certificate(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel],
    planned_actions: Sequence[Action2Taxel],
    certificate: SeparationCertificate,
) -> VerificationReport:
    """Independently verify a complete separation certificate in exact Fraction arithmetic.

    Returns ``CertStatus.SEPARATED`` if and only if:
    1. All planned/history actions are admissible.
    2. Optional compliance lower-bound tightenings on F(H) are soundly proven.
    3. EVERY branch in ``enumerate_branch_keys(model, planned_actions)`` is either
       trivially infeasible, proven infeasible via exact Neumaier-Shcherbina Farkas
       bound ``U(lambda) < 0``, or has every required task objective proven
       strictly below its exact nonlinear-to-linear threshold ``tau``.

    Any gap or failure returns ``CertStatus.UNRESOLVED`` (Zero False Safety).
    """
    if model.saturation.mode != "hard":
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Exact separation verifier only supports hard saturation, got {model.saturation.mode!r}",
        )

    for idx, act in enumerate(planned_actions):
        if not model.action_bounds.contains_exact(act):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Planned action {idx} outside ActionBounds",
            )

    hist_sys = build_history_system_exact(model, history)
    if hist_sys.trivially_infeasible:
        return VerificationReport(
            status=CertStatus.SEPARATED,
            reason=f"History feasible set is trivially empty: {hist_sys.infeasibility_reason}",
            branches_checked=0,
            branches_infeasible=0,
        )

    s1_lower, s2_lower = hist_sys.lower
    # Optional certified lower-bound tightening on s1, s2 over F(H):
    # To certify s_i >= L_new, certify max (-s_i) <= -L_new => L_new = -U(lambda).
    if certificate.s1_lower_proof is not None:
        ok, bound, msg = evaluate_neumaier_dual_bound_exact(
            hist_sys, (Fraction(-1), Fraction(0)), certificate.s1_lower_proof
        )
        if not ok or bound is None:
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Invalid s1_lower_proof: {msg}",
            )
        certified_s1_l = -bound
        if certified_s1_l > s1_lower:
            s1_lower = certified_s1_l

    if certificate.s2_lower_proof is not None:
        ok, bound, msg = evaluate_neumaier_dual_bound_exact(
            hist_sys, (Fraction(0), Fraction(-1)), certificate.s2_lower_proof
        )
        if not ok or bound is None:
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Invalid s2_lower_proof: {msg}",
            )
        certified_s2_l = -bound
        if certified_s2_l > s2_lower:
            s2_lower = certified_s2_l

    if s1_lower <= 0 or s2_lower <= 0:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Non-positive certified compliance lower bound: ({s1_lower}, {s2_lower})",
        )

    required_branches = enumerate_branch_keys(model, planned_actions)
    proof_by_key = {bp.branch_key: bp for bp in certificate.branch_proofs}

    missing = [bk for bk in required_branches if bk not in proof_by_key]
    if missing:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Certificate missing {len(missing)} required branches (first: {missing[0]})",
        )

    zero4 = (Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    branch_lower_objs = {
        "s1_a": (Fraction(-1), Fraction(0), Fraction(0), Fraction(0)),
        "s2_a": (Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
        "s1_b": (Fraction(0), Fraction(0), Fraction(-1), Fraction(0)),
        "s2_b": (Fraction(0), Fraction(0), Fraction(0), Fraction(-1)),
    }

    max_normalized_ratio: Fraction | None = None
    infeasible_count = 0

    for bk in required_branches:
        bp = proof_by_key[bk]
        sys_b = build_pairwise_branch_system_exact(
            model,
            history,
            planned_actions,
            bk,
            s_lower_override=(s1_lower, s2_lower),
        )
        if sys_b.trivially_infeasible:
            infeasible_count += 1
            continue

        if bp.infeasibility_proof is not None:
            ok, bound, msg = evaluate_neumaier_dual_bound_exact(
                sys_b, zero4, bp.infeasibility_proof
            )
            if not ok or bound is None:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Branch {bk} invalid infeasibility proof: {msg}",
                )
            if bound < 0:
                infeasible_count += 1
                continue
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Branch {bk} infeasibility proof failed: U(lambda) = {bound} >= 0",
            )

        # Optional branch-local compliance lower-bound tightening
        b_s1_a, b_s1_b = s1_lower, s1_lower
        b_s2_a, b_s2_b = s2_lower, s2_lower
        if bp.branch_lower_proofs:
            for key, obj_vec in branch_lower_objs.items():
                if key not in bp.branch_lower_proofs:
                    continue
                ok, bound, msg = evaluate_neumaier_dual_bound_exact(
                    sys_b, obj_vec, bp.branch_lower_proofs[key]
                )
                if not ok or bound is None:
                    return VerificationReport(
                        status=CertStatus.UNRESOLVED,
                        reason=f"Branch {bk} invalid branch_lower_proof {key!r}: {msg}",
                    )
                cert_lo = -bound
                if key == "s1_a" and cert_lo > b_s1_a:
                    b_s1_a = cert_lo
                elif key == "s1_b" and cert_lo > b_s1_b:
                    b_s1_b = cert_lo
                elif key == "s2_a" and cert_lo > b_s2_a:
                    b_s2_a = cert_lo
                elif key == "s2_b" and cert_lo > b_s2_b:
                    b_s2_b = cert_lo

        b_s1_lower = min(b_s1_a, b_s1_b)
        b_s2_lower = min(b_s2_a, b_s2_b)
        req_objs = required_task_objectives(model, b_s1_lower, b_s2_lower)

        # Verify every required task objective is <= threshold (exact boundary == 2*tau is SEPARATED)
        for obj_name, (c_vec, tau) in req_objs.items():
            if obj_name not in bp.objective_proofs:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Branch {bk} missing objective proof {obj_name!r}",
                )
            ok, bound, msg = evaluate_neumaier_dual_bound_exact(
                sys_b, c_vec, bp.objective_proofs[obj_name]
            )
            if not ok or bound is None:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Branch {bk} invalid proof for {obj_name!r}: {msg}",
                )
            if bound > tau:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=(
                        f"Branch {bk} objective {obj_name!r} dual bound {bound} > "
                        f"threshold {tau} (not separated)"
                    ),
                    exact_max_dual_bound=bound,
                )
            ratio = (bound * model.task.delta) / tau
            if max_normalized_ratio is None or ratio > max_normalized_ratio:
                max_normalized_ratio = ratio

    return VerificationReport(
        status=CertStatus.SEPARATED,
        reason=(
            f"Exact Fraction Neumaier-Shcherbina dual proof verified across all "
            f"{len(required_branches)} branches ({infeasible_count} infeasible)"
        ),
        exact_max_dual_bound=max_normalized_ratio,
        branches_checked=len(required_branches),
        branches_infeasible=infeasible_count,
        details={
            "certified_s1_lower": str(s1_lower),
            "certified_s2_lower": str(s2_lower),
        },
    )


# ==============================================================================
# Stage 2: N-Taxel Unknown Static Calibration Drift (x, g, b) Exact Verifiers
# ==============================================================================


@dataclass(frozen=True)
class DriftCollisionWitness:
    """Dual-world collision witness ((x, g, b), (x', g', b')) for Stage 2 drift array."""

    world_a: DriftWorldState
    world_b: DriftWorldState

    def to_dict(self) -> dict[str, object]:
        return {
            "world_a": self.world_a.to_dict(),
            "world_b": self.world_b.to_dict(),
        }


def verify_drift_collision_witness(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    planned_actions: Sequence[DriftAction],
    witness: DriftCollisionWitness,
    planned_rho_overrides: Sequence[tuple[Fraction, ...] | None] | None = None,
) -> VerificationReport:
    """Independently verify a Stage 2 dual-world collision witness on the exact nonlinear model.

    Supports ``AP-T-10-rev`` heterogeneous-gain collision threshold:
        eta_t(g) + eta_t(g') = 2*delta + (g + g') * rho_t
    via ``planned_rho_overrides`` (defaulting to ``None`` for zero mismatch).
    """
    wa = witness.world_a
    wb = witness.world_b

    if not model.contains_world_exact(wa):
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness world_a outside domain: {wa}",
        )
    if not model.contains_world_exact(wb):
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness world_b outside domain: {wb}",
        )

    for idx, obs in enumerate(history):
        if not model.contains_action_exact(obs.action):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"History step {idx} action outside [0, p_max]^N",
            )
        ya = model.forward_exact(wa, obs.action)
        yb = model.forward_exact(wb, obs.action)
        for ch in range(model.dim):
            rho_c = obs.rho_for_channel(ch)
            tol_a = model.delta_noise + wa.gain * rho_c
            tol_b = model.delta_noise + wb.gain * rho_c
            if abs(ya[ch] - obs.y[ch]) > tol_a:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"world_a violates history step {idx} ch {ch}: y_pred={ya[ch]}, y_obs={obs.y[ch]}, tol={tol_a}",
                )
            if abs(yb[ch] - obs.y[ch]) > tol_b:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"world_b violates history step {idx} ch {ch}: y_pred={yb[ch]}, y_obs={obs.y[ch]}, tol={tol_b}",
                )

    two_delta = Fraction(2) * model.delta_noise
    for idx, act in enumerate(planned_actions):
        if not model.contains_action_exact(act):
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Planned action {idx} outside [0, p_max]^N",
            )
        ya = model.forward_exact(wa, act)
        yb = model.forward_exact(wb, act)
        rho_ov = (
            planned_rho_overrides[idx]
            if planned_rho_overrides is not None and idx < len(planned_rho_overrides)
            else None
        )
        for ch in range(model.dim):
            rho_c = rho_ov[ch] if rho_ov is not None else Fraction(0)
            # AP-T-10-rev: eta_t(g) + eta_t(g') = 2*delta + (g + g') * rho_c
            thresh = two_delta + (wa.gain + wb.gain) * rho_c
            if abs(ya[ch] - yb[ch]) > thresh:
                return VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=(
                        f"Planned action {idx} ch {ch} separates worlds: "
                        f"|{ya[ch]} - {yb[ch]}| > {thresh}"
                    ),
                )

    gap = model.task_distance_exact(wa, wb)
    if gap <= model.two_tau:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness task gap {gap} <= two_tau {model.two_tau}",
            exact_task_gap=gap,
        )

    return VerificationReport(
        status=CertStatus.COLLISION,
        reason="Exact Fraction verification confirmed Stage 2 dual-world collision witness",
        exact_task_gap=gap,
        details={"witness": witness.to_dict()},
    )


def verify_drift_universal_scale_collision(
    model: DriftArrayModel,
    witness: DriftCollisionWitness,
) -> VerificationReport:
    """Prove in exact Fraction arithmetic that a scale-invariant dual-world witness
    is unbreakable across the ENTIRE continuous action space p_t in [0, p_max]^N.

    Sufficient exact conditions (AP-T-03):
    1. Both worlds lie in the prior domain and task gap > 2*tau.
    2. Exact scale invariance: g / k_j == g' / k'_j for all j, and |b - b'| <= 2*delta.
    3. At maximum action corner p_max_vec = (p_max, ..., p_max), neither world
       exceeds saturation S on any channel: K @ (p_max / k) <= S and K @ (p_max / k') <= S.
       Since K >= 0 and 0 <= p_t <= p_max_vec, clip is identity everywhere in [0, p_max]^N.
    """
    wa = witness.world_a
    wb = witness.world_b

    if not model.contains_world_exact(wa) or not model.contains_world_exact(wb):
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason="Witness world outside domain",
        )

    gap = model.task_distance_exact(wa, wb)
    if gap <= model.two_tau:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"Witness task gap {gap} <= two_tau {model.two_tau}",
            exact_task_gap=gap,
        )

    for j in range(model.dim):
        if wa.gain / wa.stiffnesses[j] != wb.gain / wb.stiffnesses[j]:
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=(
                    f"Scale invariance failed at taxel {j}: "
                    f"g/k={wa.gain / wa.stiffnesses[j]} != g'/k'={wb.gain / wb.stiffnesses[j]}"
                ),
                exact_task_gap=gap,
            )

    if abs(wa.bias - wb.bias) > Fraction(2) * model.delta_noise:
        return VerificationReport(
            status=CertStatus.UNRESOLVED,
            reason=f"|b - b'| = {abs(wa.bias - wb.bias)} > 2*delta",
            exact_task_gap=gap,
        )

    p_max_action = DriftAction(forces=tuple(model.p_max for _ in range(model.dim)))
    qa_max = model.pre_saturation_exact(wa.stiffnesses, p_max_action)
    qb_max = model.pre_saturation_exact(wb.stiffnesses, p_max_action)

    for ch in range(model.dim):
        if qa_max[ch] > model.s_max:
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"world_a can saturate ch {ch} at p_max: q={qa_max[ch]} > S={model.s_max}",
                exact_task_gap=gap,
            )
        if qb_max[ch] > model.s_max:
            return VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"world_b can saturate ch {ch} at p_max: q={qb_max[ch]} > S={model.s_max}",
                exact_task_gap=gap,
            )

    return VerificationReport(
        status=CertStatus.COLLISION,
        reason=(
            "Exact Fraction verification confirmed AP-T-03 scale-invariant Active No-Go "
            "witness is unbreakable across entire [0, p_max]^N action space"
        ),
        exact_task_gap=gap,
        details={
            "witness": witness.to_dict(),
            "qa_at_p_max": [str(v) for v in qa_max],
            "qb_at_p_max": [str(v) for v in qb_max],
        },
    )


def compute_exact_beta_interval_for_t_slice(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    t_lo: Fraction,
    t_hi: Fraction,
) -> tuple[Fraction, Fraction]:
    """LESSON-AP-02: Compute exact outer intersection interval [beta_L, beta_U] for
    beta = b / g = b * t over inverse-gain slice t in [t_lo, t_hi].

    Combines box coupling beta in [-B*t, B*t] with all observation bounds from
    v_{m,i} in [0, S], zero-force anchors (v = 0), and guaranteed-saturated
    channels (q_{m,i}(s_min) >= S => v = S). Never divides by (y_a - y_b).
    """
    beta_lo = -model.bias_bound * t_hi
    beta_hi = model.bias_bound * t_hi

    s_min_vec = tuple(model.s_min_compliance for _ in range(model.dim))
    s_max_vec = tuple(model.s_max_compliance for _ in range(model.dim))

    for obs in history:
        q_min = tuple(
            sum(
                (k_ij * obs.action.forces[j] * s_min_vec[j] for j, k_ij in enumerate(row)),
                Fraction(0),
            )
            for row in model.coupling_matrix
        )
        q_max = tuple(
            sum(
                (k_ij * obs.action.forces[j] * s_max_vec[j] for j, k_ij in enumerate(row)),
                Fraction(0),
            )
            for row in model.coupling_matrix
        )
        for ch in range(model.dim):
            y_lo = obs.y[ch] - model.delta_noise
            y_hi = obs.y[ch] + model.delta_noise

            # min/max of y_lo * t and y_hi * t over t in [t_lo, t_hi]
            yl_min = min(y_lo * t_lo, y_lo * t_hi)
            yh_max = max(y_hi * t_lo, y_hi * t_hi)

            # Universal clip bounds: 0 <= v <= S => y_lo*t - S <= beta <= y_hi*t
            v_lo = Fraction(0)
            v_hi = model.s_max
            if q_max[ch] == Fraction(0):
                # Zero-force anchor: v == 0 identically
                v_hi = Fraction(0)
            elif q_min[ch] >= model.s_max:
                # Guaranteed upper-saturation anchor: v == S identically
                v_lo = model.s_max

            beta_lo = max(beta_lo, yl_min - v_hi)
            beta_hi = min(beta_hi, yh_max - v_lo)

    return (beta_lo, beta_hi)


def build_drift_t_slice_system_exact(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    t_lo: Fraction,
    t_hi: Fraction,
    sat_modes: tuple[str, ...],
) -> ExactLinearSystem:
    """Build exact linear system in variables x = (t, beta, s_1, ..., s_N) over
    t in [t_lo, t_hi] with exact beta in [-B*t, B*t] coupling and channel
    saturation mode assignment ``sat_modes`` ('Z': zero, 'L': active linear, 'S': saturated).
    """
    n = model.dim
    beta_lo, beta_hi = compute_exact_beta_interval_for_t_slice(model, history, t_lo, t_hi)
    lower = (t_lo, beta_lo) + tuple(model.s_min_compliance for _ in range(n))
    upper = (t_hi, beta_hi) + tuple(model.s_max_compliance for _ in range(n))

    if beta_lo > beta_hi:
        return ExactLinearSystem(
            rows=(),
            rhs=(),
            lower=lower,
            upper=upper,
            trivially_infeasible=True,
            infeasibility_reason=f"Empty beta interval [{beta_lo}, {beta_hi}] on t in [{t_lo}, {t_hi}]",
        )

    zero = Fraction(0)
    one = Fraction(1)
    rows: list[tuple[Fraction, ...]] = []
    rhs: list[Fraction] = []

    # Exact pointwise box coupling: -B*t <= beta <= B*t
    #   beta - B*t <= 0  and  -beta - B*t <= 0
    rows.append((-model.bias_bound, one) + (zero,) * n)
    rhs.append(zero)
    rows.append((-model.bias_bound, -one) + (zero,) * n)
    rhs.append(zero)

    slot = 0
    for obs in history:
        for ch in range(n):
            mode = sat_modes[slot]
            slot += 1
            y_lo = obs.y[ch] - model.delta_noise
            y_hi = obs.y[ch] + model.delta_noise
            a_row = tuple(
                model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n)
            )
            if mode == "Z":
                # v = 0 => (y_lo)*t - beta <= 0  and  -(y_hi)*t + beta <= 0
                rows.append((y_lo, -one) + (zero,) * n)
                rhs.append(zero)
                rows.append((-y_hi, one) + (zero,) * n)
                rhs.append(zero)
            elif mode == "S":
                # q >= S and y_lo*t - beta <= S <= y_hi*t - beta
                rows.append((zero, zero) + tuple(-v for v in a_row))
                rhs.append(-model.s_max)
                rows.append((y_lo, -one) + (zero,) * n)
                rhs.append(model.s_max)
                rows.append((-y_hi, one) + (zero,) * n)
                rhs.append(-model.s_max)
            elif mode == "L":
                # 0 <= q <= S and y_lo*t - beta <= q <= y_hi*t - beta
                rows.append((zero, zero) + a_row)
                rhs.append(model.s_max)
                # y_lo*t - beta - q <= 0
                rows.append((y_lo, -one) + tuple(-v for v in a_row))
                rhs.append(zero)
                # -y_hi*t + beta + q <= 0
                rows.append((-y_hi, one) + a_row)
                rhs.append(zero)
            else:
                raise ValueError(f"Unknown Stage 2 saturation mode: {mode!r}")

    return ExactLinearSystem(
        rows=tuple(rows),
        rhs=tuple(rhs),
        lower=lower,
        upper=upper,
    )


def enumerate_drift_sat_modes(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
) -> tuple[tuple[str, ...], ...]:
    """Enumerate exact saturation mode combinations across all (step, channel) slots."""
    s_min_vec = tuple(model.s_min_compliance for _ in range(model.dim))
    s_max_vec = tuple(model.s_max_compliance for _ in range(model.dim))
    per_slot: list[tuple[str, ...]] = []
    for obs in history:
        for ch in range(model.dim):
            q_min = sum(
                (model.coupling_matrix[ch][j] * obs.action.forces[j] * s_min_vec[j] for j in range(model.dim)),
                Fraction(0),
            )
            q_max = sum(
                (model.coupling_matrix[ch][j] * obs.action.forces[j] * s_max_vec[j] for j in range(model.dim)),
                Fraction(0),
            )
            if q_max == Fraction(0):
                per_slot.append(("Z",))
            elif q_min >= model.s_max:
                per_slot.append(("S",))
            elif q_max <= model.s_max:
                per_slot.append(("L",))
            else:
                per_slot.append(("L", "S"))
    if not per_slot:
        return ((),)
    return tuple(itertools.product(*per_slot))


@dataclass(frozen=True)
class DriftTSliceProof:
    """Certificate for one outer t-interval [t_lo, t_hi] and one saturation mode."""

    t_lo: Fraction
    t_hi: Fraction
    sat_modes: tuple[str, ...]
    infeasibility_proof: DualBoundProof | None = None
    s1_min_proof: DualBoundProof | None = None  # certifies max (-s1) <= U => s1 >= -U
    s1_max_proof: DualBoundProof | None = None  # certifies max (+s1) <= U => s1 <= U


def verify_drift_t_split_k1_enclosure(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    t_slices: Sequence[tuple[Fraction, Fraction]],
    slice_proofs: Sequence[DriftTSliceProof],
) -> tuple[VerificationReport, tuple[Fraction, Fraction] | None]:
    """Independently verify outer-t partition and certified k1 enclosure [k1_lo, k1_hi].

    Checks that ``t_slices`` form a complete exact cover of [1/g_max, 1/g_min],
    verifies every (slice, sat_mode) via pure-Fraction beta-pruning or
    Neumaier-Shcherbina dual proofs, and returns ``(report, (k1_lo, k1_hi))``.
    """
    if not t_slices:
        return (
            VerificationReport(status=CertStatus.UNRESOLVED, reason="Empty t_slices partition"),
            None,
        )

    # Verify exact contiguous cover of [t_min, t_max]
    sorted_slices = sorted(t_slices, key=lambda pair: pair[0])
    if sorted_slices[0][0] > model.t_min_inv_gain or sorted_slices[-1][1] < model.t_max_inv_gain:
        return (
            VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=(
                    f"t_slices [{sorted_slices[0][0]}, {sorted_slices[-1][1]}] does not cover "
                    f"[1/g_max, 1/g_min] = [{model.t_min_inv_gain}, {model.t_max_inv_gain}]"
                ),
            ),
            None,
        )
    for idx in range(len(sorted_slices) - 1):
        if sorted_slices[idx][1] < sorted_slices[idx + 1][0]:
            return (
                VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Gap in t_slices between {sorted_slices[idx]} and {sorted_slices[idx + 1]}",
                ),
                None,
            )

    req_modes = enumerate_drift_sat_modes(model, history)
    proof_map = {(p.t_lo, p.t_hi, p.sat_modes): p for p in slice_proofs}

    n = model.dim
    zero_vec = (Fraction(0),) * (2 + n)
    neg_s1 = (Fraction(0), Fraction(0), Fraction(-1)) + (Fraction(0),) * (n - 1)
    pos_s1 = (Fraction(0), Fraction(0), Fraction(1)) + (Fraction(0),) * (n - 1)

    global_s1_lo: Fraction | None = None
    global_s1_hi: Fraction | None = None
    total_checked = 0
    total_pruned = 0

    for t_lo, t_hi in sorted_slices:
        for modes in req_modes:
            total_checked += 1
            sys_m = build_drift_t_slice_system_exact(model, history, t_lo, t_hi, modes)
            if sys_m.trivially_infeasible:
                total_pruned += 1
                continue
            key = (t_lo, t_hi, modes)
            if key not in proof_map:
                return (
                    VerificationReport(
                        status=CertStatus.UNRESOLVED,
                        reason=f"Missing proof for t_slice=({t_lo}, {t_hi}), modes={modes}",
                    ),
                    None,
                )
            p = proof_map[key]
            if p.infeasibility_proof is not None:
                ok, bnd, msg = evaluate_neumaier_dual_bound_exact(
                    sys_m, zero_vec, p.infeasibility_proof
                )
                if not ok or bnd is None or bnd >= 0:
                    return (
                        VerificationReport(
                            status=CertStatus.UNRESOLVED,
                            reason=f"Infeasibility proof failed on {key}: {msg}, bound={bnd}",
                        ),
                        None,
                    )
                total_pruned += 1
                continue

            if p.s1_min_proof is None or p.s1_max_proof is None:
                return (
                    VerificationReport(
                        status=CertStatus.UNRESOLVED,
                        reason=f"Missing s1_min/s1_max dual proof on feasible slice {key}",
                    ),
                    None,
                )

            ok_lo, bnd_neg_s1, msg_lo = evaluate_neumaier_dual_bound_exact(
                sys_m, neg_s1, p.s1_min_proof
            )
            ok_hi, bnd_pos_s1, msg_hi = evaluate_neumaier_dual_bound_exact(
                sys_m, pos_s1, p.s1_max_proof
            )
            if not ok_lo or bnd_neg_s1 is None or not ok_hi or bnd_pos_s1 is None:
                return (
                    VerificationReport(
                        status=CertStatus.UNRESOLVED,
                        reason=f"Invalid s1 dual proof on {key}: {msg_lo} / {msg_hi}",
                    ),
                    None,
                )

            # Clamp soundly into prior compliance box
            s1_lo_local = max(model.s_min_compliance, -bnd_neg_s1)
            s1_hi_local = min(model.s_max_compliance, bnd_pos_s1)
            if s1_lo_local > s1_hi_local:
                total_pruned += 1
                continue

            if global_s1_lo is None or s1_lo_local < global_s1_lo:
                global_s1_lo = s1_lo_local
            if global_s1_hi is None or s1_hi_local > global_s1_hi:
                global_s1_hi = s1_hi_local

    if global_s1_lo is None or global_s1_hi is None:
        return (
            VerificationReport(
                status=CertStatus.SEPARATED,
                reason=f"All {total_checked} (t-slice, mode) cells proven infeasible (empty feasible set)",
                branches_checked=total_checked,
                branches_infeasible=total_pruned,
            ),
            None,
        )

    k1_lo = Fraction(1) / global_s1_hi
    k1_hi = Fraction(1) / global_s1_lo
    width = k1_hi - k1_lo
    status = CertStatus.SEPARATED if width <= model.two_tau else CertStatus.UNRESOLVED

    return (
        VerificationReport(
            status=status,
            reason=(
                f"Exact Fraction outer-t verification certified k1 in [{k1_lo}, {k1_hi}] "
                f"(width={width}, 2*tau={model.two_tau}) across {total_checked} cells "
                f"({total_pruned} pruned)"
            ),
            exact_max_dual_bound=width,
            branches_checked=total_checked,
            branches_infeasible=total_pruned,
            details={
                "k1_interval": [str(k1_lo), str(k1_hi)],
                "k1_interval_float": [float(k1_lo), float(k1_hi)],
                "k1_width": str(width),
                "k1_width_float": float(width),
            },
        ),
        (k1_lo, k1_hi),
    )


# ==============================================================================
# Stage 2.6: Reparameterized q_i = g / k_i Exact Verifier (Zero t-Grid Splitting)
# ==============================================================================


@dataclass(frozen=True)
class ReparamModeProof:
    """Exact rational dual certificate for one saturation mode in (q_1..q_N, g, b)."""

    sat_modes: tuple[str, ...]
    infeasibility_proof: DualBoundProof | None = None
    # Certifies max (k1_lo * q_1 - g) <= 0  =>  g / q_1 >= k1_lo
    k1_lower_proof: DualBoundProof | None = None
    # Certifies max (g - k1_hi * q_1) <= 0  =>  g / q_1 <= k1_hi
    k1_upper_proof: DualBoundProof | None = None


def build_reparam_drift_mode_system_exact(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    sat_modes: tuple[str, ...],
) -> ExactLinearSystem:
    """Build exact linear system in x = (q_1, ..., q_N, g, b) where q_i = g / k_i.

    All stiffness box constraints g / k_max <= q_i <= g / k_min and clipped
    observation constraints y_t = clip(K (p_t * q), 0, g*S) + b*1 + e_t are
    exact linear inequalities for each fixed saturation mode assignment.
    """
    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    q_lo = model.g_min / model.k_max
    q_hi = model.g_max / model.k_min

    lower = (q_lo,) * n + (model.g_min, -model.bias_bound)
    upper = (q_hi,) * n + (model.g_max, model.bias_bound)

    rows: list[tuple[Fraction, ...]] = []
    rhs: list[Fraction] = []

    # Exact stiffness box: g/k_max <= q_i <= g/k_min
    inv_kmin = Fraction(1) / model.k_min
    inv_kmax = Fraction(1) / model.k_max
    for i in range(n):
        row_hi = [zero] * (n + 2)
        row_hi[i] = one
        row_hi[n] = -inv_kmin
        rows.append(tuple(row_hi))
        rhs.append(zero)

        row_lo = [zero] * (n + 2)
        row_lo[i] = -one
        row_lo[n] = inv_kmax
        rows.append(tuple(row_lo))
        rhs.append(zero)

    slot = 0
    for obs in history:
        for ch in range(n):
            mode = sat_modes[slot]
            slot += 1
            y_lo = obs.y[ch] - model.delta_noise
            y_hi = obs.y[ch] + model.delta_noise
            rho_c = obs.rho_for_channel(ch)
            a_row = tuple(
                model.coupling_matrix[ch][j] * obs.action.forces[j] for j in range(n)
            )
            if mode == "Z":
                # y_lo - g*rho <= b <= y_hi + g*rho
                rows.append((zero,) * n + (-rho_c, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-rho_c, -one))
                rhs.append(-y_lo)
            elif mode == "S":
                # K(p*q)_ch >= g*S  and  y_lo - g*rho <= g*S + b <= y_hi + g*rho
                rows.append(tuple(-v for v in a_row) + (model.s_max, zero))
                rhs.append(zero)
                rows.append((zero,) * n + (model.s_max - rho_c, one))
                rhs.append(y_hi)
                rows.append((zero,) * n + (-model.s_max - rho_c, -one))
                rhs.append(-y_lo)
            elif mode == "L":
                # K(p*q)_ch <= g*S  and  y_lo - g*rho <= K(p*q)_ch + b <= y_hi + g*rho
                rows.append(a_row + (-model.s_max, zero))
                rhs.append(zero)
                rows.append(a_row + (-rho_c, one))
                rhs.append(y_hi)
                rows.append(tuple(-v for v in a_row) + (-rho_c, -one))
                rhs.append(-y_lo)
            else:
                raise ValueError(f"Unknown reparam saturation mode: {mode!r}")

    return ExactLinearSystem(
        rows=tuple(rows),
        rhs=tuple(rhs),
        lower=lower,
        upper=upper,
    )


def verify_reparam_drift_k1_enclosure(
    model: DriftArrayModel,
    history: Sequence[DriftObservation],
    k1_lo: Fraction,
    k1_hi: Fraction,
    mode_proofs: Sequence[ReparamModeProof],
) -> tuple[VerificationReport, tuple[Fraction, Fraction] | None]:
    """Independently verify exact k_1 in [k1_lo, k1_hi] in (q, g, b) coordinates.

    For every saturation mode in ``enumerate_drift_sat_modes(model, history)``:
    - Either proves the mode infeasible via Neumaier-Shcherbina Farkas ``U(lambda) < 0``, OR
    - Proves ``max (k1_lo * q_1 - g) <= 0`` (so ``k_1 = g/q_1 >= k1_lo``) AND
      ``max (g - k1_hi * q_1) <= 0`` (so ``k_1 = g/q_1 <= k1_hi``) in exact ``Fraction``.
    """
    k1_lo_f = to_fraction(k1_lo)
    k1_hi_f = to_fraction(k1_hi)
    if k1_lo_f <= 0 or k1_hi_f < k1_lo_f:
        return (
            VerificationReport(
                status=CertStatus.UNRESOLVED,
                reason=f"Invalid proposed k1 bounds [{k1_lo_f}, {k1_hi_f}]",
            ),
            None,
        )

    req_modes = enumerate_drift_sat_modes(model, history)
    proof_map = {p.sat_modes: p for p in mode_proofs}

    n = model.dim
    zero = Fraction(0)
    one = Fraction(1)
    zero_vec = (zero,) * (n + 2)
    obj_lo = (k1_lo_f,) + (zero,) * (n - 1) + (-one, zero)  # k1_lo * q_1 - g <= 0
    obj_hi = (-k1_hi_f,) + (zero,) * (n - 1) + (one, zero)  # g - k1_hi * q_1 <= 0

    pruned = 0
    for modes in req_modes:
        if modes not in proof_map:
            return (
                VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Missing ReparamModeProof for modes={modes}",
                ),
                None,
            )
        p = proof_map[modes]
        sys_m = build_reparam_drift_mode_system_exact(model, history, modes)
        if p.infeasibility_proof is not None:
            ok, bnd, msg = evaluate_neumaier_dual_bound_exact(
                sys_m, zero_vec, p.infeasibility_proof
            )
            if not ok or bnd is None or bnd >= 0:
                return (
                    VerificationReport(
                        status=CertStatus.UNRESOLVED,
                        reason=f"Reparam infeasibility proof failed on {modes}: {msg}, bound={bnd}",
                    ),
                    None,
                )
            pruned += 1
            continue

        if p.k1_lower_proof is None or p.k1_upper_proof is None:
            return (
                VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Missing k1_lower/k1_upper dual proof on feasible mode {modes}",
                ),
                None,
            )

        ok_l, bnd_l, msg_l = evaluate_neumaier_dual_bound_exact(sys_m, obj_lo, p.k1_lower_proof)
        if not ok_l or bnd_l is None or bnd_l > 0:
            return (
                VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Reparam k1_lo proof failed on {modes}: {msg_l}, bound={bnd_l} > 0",
                ),
                None,
            )

        ok_u, bnd_u, msg_u = evaluate_neumaier_dual_bound_exact(sys_m, obj_hi, p.k1_upper_proof)
        if not ok_u or bnd_u is None or bnd_u > 0:
            return (
                VerificationReport(
                    status=CertStatus.UNRESOLVED,
                    reason=f"Reparam k1_hi proof failed on {modes}: {msg_u}, bound={bnd_u} > 0",
                ),
                None,
            )

    if pruned == len(req_modes):
        return (
            VerificationReport(
                status=CertStatus.SEPARATED,
                reason=f"All {len(req_modes)} reparameterized modes proven infeasible (empty feasible set)",
                branches_checked=len(req_modes),
                branches_infeasible=pruned,
            ),
            None,
        )

    width = k1_hi_f - k1_lo_f
    status = CertStatus.SEPARATED if width <= model.two_tau else CertStatus.UNRESOLVED
    return (
        VerificationReport(
            status=status,
            reason=(
                f"Exact Fraction (q,g,b) verification certified k1 in [{k1_lo_f}, {k1_hi_f}] "
                f"(width={width}, 2*tau={model.two_tau}) across {len(req_modes)} modes ({pruned} pruned)"
            ),
            exact_max_dual_bound=width,
            branches_checked=len(req_modes),
            branches_infeasible=pruned,
            details={
                "k1_interval": [str(k1_lo_f), str(k1_hi_f)],
                "k1_interval_float": [float(k1_lo_f), float(k1_hi_f)],
                "k1_width": str(width),
                "k1_width_float": float(width),
            },
        ),
        (k1_lo_f, k1_hi_f),
    )
