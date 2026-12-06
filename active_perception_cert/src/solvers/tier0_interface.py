"""Tier 0 closed-form analytic baseline implementing AP-T-01 and AP-T-02.

GOVERNANCE RULE (Zero Float):
    All calculations in ``tier0_analytic_baseline`` use strictly exact
    ``fractions.Fraction`` arithmetic. No ``float`` conversions or tolerances
    are permitted in Tier-0 analytic adjudication.

AP-T Closed-Form Formulas (2-taxel symmetric press u_0 = (F_0, 1/2), k1_abs,
row-stochastic coupling K(c), hard saturation [0, S], uniform noise delta,
half-threshold tau so dangerous gap is > 2*tau):
    F0_crit    = 2*S / ((1 - c) / (k_min + 2*tau) + c / k_min)
    s1_sat_min = max(1 / k_max, (2*S / F0 - c / k_min) / (1 - c))
    k_sat      = 1 / s1_sat_min
    F1_low     = delta * k_sat * (k_sat - 2*tau) / ((1 - c) * tau)
    F1_high    = (S - 2*delta) * (k_min + 2*tau) / (1 - c)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Sequence

from src.models import (
    Action2Taxel,
    DriftArrayModel,
    Observation2Taxel,
    State2Taxel,
    Taxel2PressModel,
    to_fraction,
)
from src.verify import CertStatus, CollisionWitness


class Tier0Status(str, Enum):
    """Verdict returned by Tier-0 analytic baselines (Stage 1 & Stage 2)."""

    SEPARATED = "SEPARATED"
    COLLISION = "COLLISION"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INCONSISTENT = "INCONSISTENT"


@dataclass(frozen=True)
class Tier0AnalyticResult:
    """Structured pure-Fraction output from AP-T-01 / AP-T-02 Tier-0 baseline."""

    analytic_verdict: Tier0Status
    formula_id: str
    f0_crit: Fraction | None = None
    s1_sat_min: Fraction | None = None
    k_sat: Fraction | None = None
    f1_low: Fraction | None = None
    f1_high: Fraction | None = None
    f2_sat_no_go: Fraction | None = None
    optimal_action: Action2Taxel | None = None
    no_go_witness: CollisionWitness | None = None
    lower_bound_task_gap: Fraction | None = None
    upper_bound_task_gap: Fraction | None = None
    notes: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        def _f(v: Fraction | None) -> str | None:
            return str(v) if v is not None else None

        return {
            "analytic_verdict": self.analytic_verdict.value,
            "formula_id": self.formula_id,
            "f0_crit": _f(self.f0_crit),
            "s1_sat_min": _f(self.s1_sat_min),
            "k_sat": _f(self.k_sat),
            "f1_low": _f(self.f1_low),
            "f1_high": _f(self.f1_high),
            "f2_sat_no_go": _f(self.f2_sat_no_go),
            "optimal_action": (
                {
                    "force": str(self.optimal_action.force),
                    "alpha": str(self.optimal_action.alpha),
                }
                if self.optimal_action is not None
                else None
            ),
            "no_go_witness": (
                {
                    "state_a": {
                        "k1": str(self.no_go_witness.state_a.k1),
                        "k2": str(self.no_go_witness.state_a.k2),
                    },
                    "state_b": {
                        "k1": str(self.no_go_witness.state_b.k1),
                        "k2": str(self.no_go_witness.state_b.k2),
                    },
                }
                if self.no_go_witness is not None
                else None
            ),
            "lower_bound_task_gap": _f(self.lower_bound_task_gap),
            "upper_bound_task_gap": _f(self.upper_bound_task_gap),
            "notes": self.notes,
            "metadata": self.metadata,
        }


def tier0_analytic_baseline(
    model: Taxel2PressModel,
    history: Sequence[Observation2Taxel] = (),
    planned_actions: Sequence[Action2Taxel] = (),
    u0: Action2Taxel | None = None,
) -> Tier0AnalyticResult:
    """Exact pure-Fraction implementation of AP-T-01 & AP-T-02 closed-form bounds.

    Parameters
    ----------
    model:
        Exact ``Taxel2PressModel`` specification.
    history:
        Observed action-measurement pairs. If ``u0`` is not explicitly provided
        and ``len(history) == 1``, ``u0`` is inferred as ``history[0].action``.
    planned_actions:
        Optional planned actions (used for trivial blind-sensor fallback).
    u0:
        Initial static pressing action ``u_0 = (F_0, alpha_0)`` for AP-T-01/02.

    Returns
    -------
    Tier0AnalyticResult with three-state ``analytic_verdict``:
    - ``SEPARATED``: Static deadlock is breakable via main channel; ``optimal_action``
      gives exact minimum-force action ``u_1* = (max(F_min, F1_low), 1)``.
    - ``COLLISION``: Active No-Go (provably unbreakable over entire action box)
      or trivially blinded sensor (``2*delta >= S``).
    - ``NOT_APPLICABLE``: Preconditions not met, static full-saturation deadlock
      not triggered (``F_0 <= F0_crit``), or parameters fall in the channel-2
      relief slit where Tier-0 abstains to the LP/CEG solver.
    """
    span = model.saturation.s_max - model.saturation.s_min
    if all(2 * e >= span for e in model.noise.eps) and not history:
        k_lo = (model.domain.k1_min, model.domain.k2_min)
        k_hi = (model.domain.k1_max, model.domain.k2_max)
        if model.task.metric in ("stiffness_linf", "k1_abs"):
            lb = (
                k_hi[0] - k_lo[0]
                if model.task.metric == "k1_abs"
                else max(k_hi[0] - k_lo[0], k_hi[1] - k_lo[1])
            )
            verdict = (
                Tier0Status.COLLISION if lb > model.task.delta else Tier0Status.SEPARATED
            )
            return Tier0AnalyticResult(
                analytic_verdict=verdict,
                formula_id="AP-T-00_TRIVIAL_BLIND_SENSOR",
                lower_bound_task_gap=lb,
                upper_bound_task_gap=lb,
                notes="2*delta >= S_max - S_min: sensor completely blinded by noise box",
            )

    init_action = u0
    if init_action is None and len(history) == 1:
        init_action = history[0].action

    # Check AP-T-01 / AP-T-02 structural preconditions (pure Fraction)
    if (
        init_action is None
        or model.task.metric != "k1_abs"
        or model.coupling.mode != "row_stochastic"
        or model.saturation.mode != "hard"
        or model.saturation.s_min != Fraction(0)
        or model.domain.k1_min != model.domain.k2_min
        or model.domain.k1_max != model.domain.k2_max
        or model.noise.eps[0] != model.noise.eps[1]
        or init_action.alpha != Fraction(1, 2)
    ):
        return Tier0AnalyticResult(
            analytic_verdict=Tier0Status.NOT_APPLICABLE,
            formula_id="AP-T-01/02_PRECONDITION_NOT_MET",
            notes=(
                "AP-T-01/02 closed-form baseline requires metric='k1_abs', "
                "row_stochastic coupling, hard saturation [0, S], symmetric domain, "
                "uniform noise, and symmetric initial action u0=(F0, 1/2)."
            ),
            metadata={
                "metric": model.task.metric,
                "num_history_steps": len(history),
                "num_planned_actions": len(planned_actions),
            },
        )

    k_min = model.domain.k1_min
    k_max = model.domain.k1_max
    c = model.coupling.c
    one_minus_c = Fraction(1) - c
    s_sat = model.saturation.s_max
    delta_noise = model.noise.eps[0]
    two_tau = model.task.delta
    tau = two_tau / Fraction(2)
    f0 = init_action.force

    # AP-T-01: Static full-saturation deadlock critical force
    denom_f0 = (one_minus_c / (k_min + two_tau)) + (c / k_min)
    f0_crit = (Fraction(2) * s_sat) / denom_f0

    if f0 <= f0_crit:
        return Tier0AnalyticResult(
            analytic_verdict=Tier0Status.NOT_APPLICABLE,
            formula_id="AP-T-01_NO_STATIC_DEADLOCK",
            f0_crit=f0_crit,
            notes=f"Initial force F0={f0} <= F0_crit={f0_crit}: full-saturation deadlock not triggered",
        )

    # AP-T-01: Plateau projection upper bound k_sat
    s1_sat_raw = ((Fraction(2) * s_sat) / f0 - (c / k_min)) / one_minus_c
    s1_sat_min = max(Fraction(1) / k_max, s1_sat_raw)
    k_sat = Fraction(1) / s1_sat_min

    if k_sat <= k_min + two_tau:
        return Tier0AnalyticResult(
            analytic_verdict=Tier0Status.NOT_APPLICABLE,
            formula_id="AP-T-01_PLATEAU_WIDTH_SAFE",
            f0_crit=f0_crit,
            s1_sat_min=s1_sat_min,
            k_sat=k_sat,
            notes=f"k_sat={k_sat} <= k_min + 2*tau={k_min + two_tau}: plateau has no dangerous gap",
        )

    # AP-T-02: Main-channel deadlock-breaking force window [F1_low, F1_high]
    f1_low = (delta_noise * k_sat * (k_sat - two_tau)) / (one_minus_c * tau)
    f1_high = ((s_sat - Fraction(2) * delta_noise) * (k_min + two_tau)) / one_minus_c

    # Active No-Go threshold: when F_min > F2_sat_no_go (with c > 0), even channel 2
    # saturates into [S - 2*delta, S] for a witness pair (k_min, k_min) vs (k1', k_min)
    # with k1' > k_min + 2*tau across ALL admissible (F, alpha) in [F_min, F_max] x [0, 1].
    f2_sat_no_go: Fraction | None = None
    if c > 0 and s_sat > Fraction(2) * delta_noise:
        f2_sat_no_go = ((s_sat - Fraction(2) * delta_noise) * (k_min + two_tau)) / c

    f_min = model.action_bounds.f_min
    f_max = model.action_bounds.f_max
    alpha_max = model.action_bounds.alpha_max

    # Case 1: Main-channel separation feasible within admissible action box
    f_lo_eff = max(f_min, f1_low)
    f_hi_eff = min(f_max, f1_high)
    if alpha_max == Fraction(1) and f_lo_eff <= f_hi_eff:
        u1_star = Action2Taxel(force=f_lo_eff, alpha=Fraction(1))
        return Tier0AnalyticResult(
            analytic_verdict=Tier0Status.SEPARATED,
            formula_id="AP-T-01/02_MAIN_CHANNEL_SEPARABLE",
            f0_crit=f0_crit,
            s1_sat_min=s1_sat_min,
            k_sat=k_sat,
            f1_low=f1_low,
            f1_high=f1_high,
            f2_sat_no_go=f2_sat_no_go,
            optimal_action=u1_star,
            upper_bound_task_gap=two_tau,
            notes=(
                f"Static deadlock (F0={f0} > F0_crit={f0_crit}, k_sat={k_sat}) "
                f"breakable via main channel in [{f_lo_eff}, {f_hi_eff}]; "
                f"minimum-force optimal action u1*=({f_lo_eff}, 1)."
            ),
        )

    # Case 2: Active No-Go — both channels forced into [S - 2*delta, S] over all (F, alpha)
    if f2_sat_no_go is not None and f_min > f2_sat_no_go:
        # Construct canonical exact rational witness (k_min, k_min) vs (k1', k_min)
        k1_upper = min(k_sat, (c * f_min) / (s_sat - Fraction(2) * delta_noise))
        k1_prime = (k_min + two_tau + k1_upper) / Fraction(2)
        witness = CollisionWitness(
            state_a=State2Taxel(k1=k_min, k2=k_min),
            state_b=State2Taxel(k1=k1_prime, k2=k_min),
        )
        return Tier0AnalyticResult(
            analytic_verdict=Tier0Status.COLLISION,
            formula_id="AP-T-02_ACTIVE_NO_GO",
            f0_crit=f0_crit,
            s1_sat_min=s1_sat_min,
            k_sat=k_sat,
            f1_low=f1_low,
            f1_high=f1_high,
            f2_sat_no_go=f2_sat_no_go,
            no_go_witness=witness,
            lower_bound_task_gap=k1_prime - k_min,
            notes=(
                f"ACTIVE_NO_GO: F_min={f_min} > F2_sat_no_go={f2_sat_no_go} and "
                f"main-channel window [{f1_low}, {f1_high}] infeasible in [{f_min}, {f_max}]."
            ),
        )

    # Case 3: Channel-2 relief slit or force-insufficient boundary -> NOT_APPLICABLE
    return Tier0AnalyticResult(
        analytic_verdict=Tier0Status.NOT_APPLICABLE,
        formula_id="AP-T-02_CHANNEL2_RELIEF_SLIT_OR_BOUNDARY",
        f0_crit=f0_crit,
        s1_sat_min=s1_sat_min,
        k_sat=k_sat,
        f1_low=f1_low,
        f1_high=f1_high,
        f2_sat_no_go=f2_sat_no_go,
        notes=(
            f"Main-channel window [{f1_low}, {f1_high}] does not intersect [{f_min}, {f_max}], "
            f"but F_min={f_min} <= F2_sat_no_go={f2_sat_no_go}; deferring to LP/CEG solver."
        ),
    )


def check_theory_solver_consistency(
    tier0: Tier0AnalyticResult,
    solver_verdict: CertStatus,
    solver_exact_gap: Fraction | None = None,
    solver_exact_dual_bound: Fraction | None = None,
) -> tuple[bool, str]:
    """Governance Gate: detect any conflict between Tier-0 theory bounds and solver.

    Triggers immediate ``GATE_FAIL`` (returns ``False``) if the solver contradicts
    a proven Tier-0 bound.
    """
    if tier0.analytic_verdict == Tier0Status.COLLISION and solver_verdict == CertStatus.SEPARATED:
        return (
            False,
            f"GATE_FAIL: Tier-0 ({tier0.formula_id}) proves COLLISION but solver claimed SEPARATED",
        )
    if tier0.analytic_verdict == Tier0Status.SEPARATED and solver_verdict == CertStatus.COLLISION:
        return (
            False,
            f"GATE_FAIL: Tier-0 ({tier0.formula_id}) proves SEPARATED but solver found COLLISION",
        )
    if (
        tier0.lower_bound_task_gap is not None
        and solver_exact_dual_bound is not None
        and solver_exact_dual_bound < tier0.lower_bound_task_gap
    ):
        return (
            False,
            (
                f"GATE_FAIL: Solver dual upper bound ({solver_exact_dual_bound}) < "
                f"Tier-0 theoretical lower bound ({tier0.lower_bound_task_gap})"
            ),
        )
    if (
        tier0.upper_bound_task_gap is not None
        and solver_exact_gap is not None
        and solver_exact_gap > tier0.upper_bound_task_gap
    ):
        return (
            False,
            (
                f"GATE_FAIL: Verified collision gap ({solver_exact_gap}) > "
                f"Tier-0 theoretical upper bound ({tier0.upper_bound_task_gap})"
            ),
        )
    return (True, "Consistent with Tier-0 analytic baseline")


@dataclass(frozen=True)
class Stage2Tier0Result:
    """Pure-Fraction output from ``ap_t_tier0_stage2_sat_break_check`` (AP-T-03)."""

    analytic_verdict: Tier0Status
    formula_id: str
    reason: str
    p_sat_min: Fraction
    max_action_force: Fraction
    gain_interval: tuple[Fraction, Fraction] | None = None
    delta_y: Fraction | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "analytic_verdict": self.analytic_verdict.value,
            "formula_id": self.formula_id,
            "reason": self.reason,
            "p_sat_min": str(self.p_sat_min),
            "max_action_force": str(self.max_action_force),
            "gain_interval": (
                [str(self.gain_interval[0]), str(self.gain_interval[1])]
                if self.gain_interval is not None
                else None
            ),
            "gain_interval_width": (
                str(self.gain_interval[1] - self.gain_interval[0])
                if self.gain_interval is not None
                else None
            ),
            "delta_y": str(self.delta_y) if self.delta_y is not None else None,
            "notes": self.notes,
        }


def ap_t_tier0_stage2_sat_break_check(
    model: DriftArrayModel,
    y_sat: Fraction | int | str | None = None,
    y_zero: Fraction | int | str | None = None,
    max_action_force: Fraction | int | str | None = None,
) -> Stage2Tier0Result:
    """Pure-Fraction Stage 2 Tier-0 saturation-breaking & dual-anchor gain check.

    Strictly follows master-control semantics to prevent false safety:
    1. Computes necessary minimum force to enter upper saturation:
           P_sat_min = S * k_min / kappa_bar.
    2. If ``max_action_force < P_sat_min``:
       returns ``COLLISION`` (``FORCE_BELOW_SATURATION_ACTIVE_NO_GO`` — AP-T-03
       scale-invariance blind spot).
    3. If dual-anchor observations ``(y_sat, y_zero)`` are provided:
       computes ``delta_y = y_sat - y_zero`` and exact gain enclosure
           low  = max(g_min, (delta_y - 2*delta) / S)
           high = min(g_max, (delta_y + 2*delta) / S).
       - If ``low <= high``: returns ``NOT_APPLICABLE`` with ``gain_interval=(low, high)``
         and ``reason="GAIN_BOUNDED_BY_DUAL_ANCHOR"`` (NEVER returns ``SEPARATED``;
         downstream sequential set inversion must certify ``|k_1 - k_1'| <= 2*tau``).
       - If ``low > high``: returns ``INCONSISTENT`` (contradictory observations/model).
    4. Otherwise returns ``NOT_APPLICABLE`` (saturation reachable, no dual-anchor yet).
    """
    p_sat_min = (model.s_max * model.k_min) / model.kappa_bar
    f_max = model.p_max if max_action_force is None else to_fraction(max_action_force)

    if f_max < p_sat_min:
        return Stage2Tier0Result(
            analytic_verdict=Tier0Status.COLLISION,
            formula_id="AP-T-03_FORCE_BELOW_SATURATION_ACTIVE_NO_GO",
            reason="FORCE_BELOW_SATURATION_ACTIVE_NO_GO",
            p_sat_min=p_sat_min,
            max_action_force=f_max,
            notes=(
                f"max_j p_{{t,j}} = {f_max} < P_sat_min = {p_sat_min}: "
                "cannot enter saturation; AP-T-03 scale-invariance blind spot."
            ),
        )

    if y_sat is not None and y_zero is not None:
        y_s = to_fraction(y_sat)
        y_z = to_fraction(y_zero)
        delta_y = y_s - y_z
        two_delta = Fraction(2) * model.delta_noise
        low = max(model.g_min, (delta_y - two_delta) / model.s_max)
        high = min(model.g_max, (delta_y + two_delta) / model.s_max)

        if low > high:
            return Stage2Tier0Result(
                analytic_verdict=Tier0Status.INCONSISTENT,
                formula_id="AP-T-03_DUAL_ANCHOR_INCONSISTENT",
                reason="INCONSISTENT_DUAL_ANCHOR_GAIN_INTERVAL",
                p_sat_min=p_sat_min,
                max_action_force=f_max,
                gain_interval=None,
                delta_y=delta_y,
                notes=(
                    f"Dual-anchor gain bounds empty: low={low} > high={high} "
                    f"for delta_y={delta_y}, 2*delta={two_delta}, S={model.s_max}."
                ),
            )

        return Stage2Tier0Result(
            analytic_verdict=Tier0Status.NOT_APPLICABLE,
            formula_id="AP-T-03_DUAL_ANCHOR_GAIN_BOUND",
            reason="GAIN_BOUNDED_BY_DUAL_ANCHOR",
            p_sat_min=p_sat_min,
            max_action_force=f_max,
            gain_interval=(low, high),
            delta_y=delta_y,
            notes=(
                f"Dual-anchor bounds gain to [{low}, {high}] (width={high - low}); "
                "deferring task certification |k_1 - k_1'| <= 2*tau to sequential set inversion."
            ),
        )

    return Stage2Tier0Result(
        analytic_verdict=Tier0Status.NOT_APPLICABLE,
        formula_id="AP-T-03_SATURATION_REACHABLE_DEFER",
        reason="SATURATION_REACHABLE_NO_DUAL_ANCHOR",
        p_sat_min=p_sat_min,
        max_action_force=f_max,
        notes=(
            f"max_j p_{{t,j}} = {f_max} >= P_sat_min = {p_sat_min}; "
            "saturation is reachable, deferring to sequential set inversion."
        ),
    )
