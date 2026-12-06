"""Stage 2 Counterexample-Guided Explorer (CEG-Explorer) for Unknown Static Calibration Drift.

Upgrades Stage 1 CEG-Explorer to the Stage 2 ``DriftArrayModel``:
- Inner certification: calls ``sequential_drift_set_inversion`` (LESSON-AP-02
  outer-t splitting + exact beta coupling) to obtain the certified k_1 interval
  and worst-case dual-world collision pair ((x_a, g_a, b_a), (x_b, g_b, b_b)).
- Action selection: scores admissible actions u in U by maximizing output-space
  separation on the worst-case counterexample pair(s). On empty history, also
  includes a verified scale-invariant pair from the prior domain so CEG-Explorer
  naturally prioritizes saturation-breaking actions when drift is uncalibrated.
- Independent verification: every SEPARATED / COLLISION verdict is adjudicated
  strictly by ``src.verify.certificates`` in exact ``fractions.Fraction`` arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Sequence

from src.models import (
    DriftAction,
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.verify import (
    CertStatus,
    DriftCollisionWitness,
    verify_drift_collision_witness,
)

from .seq_drift_inversion import (
    SequentialDriftInversionResult,
    sequential_drift_set_inversion,
)
from .set_inversion import LPStats


ObservationOracle = Callable[[DriftAction], DriftObservation]


@dataclass(frozen=True)
class DriftCEGStepTrace:
    """Per-step audit trace for closed-loop CEG-Explorer under calibration drift."""

    step: int
    action_taken: DriftAction | None
    observation: DriftObservation | None
    verdict: CertStatus
    k1_interval: tuple[Fraction, Fraction] | None
    worst_witness: DriftCollisionWitness | None
    chosen_action_sep_float: float | None
    lp_calls_in_step: int

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "action_taken": self.action_taken.to_dict() if self.action_taken is not None else None,
            "observation": self.observation.to_dict() if self.observation is not None else None,
            "verdict": self.verdict.value,
            "k1_interval": (
                [str(self.k1_interval[0]), str(self.k1_interval[1])]
                if self.k1_interval is not None
                else None
            ),
            "k1_interval_float": (
                [float(self.k1_interval[0]), float(self.k1_interval[1])]
                if self.k1_interval is not None
                else None
            ),
            "k1_width": (
                str(self.k1_interval[1] - self.k1_interval[0])
                if self.k1_interval is not None
                else None
            ),
            "k1_width_float": (
                float(self.k1_interval[1] - self.k1_interval[0])
                if self.k1_interval is not None
                else None
            ),
            "worst_witness": (
                self.worst_witness.to_dict() if self.worst_witness is not None else None
            ),
            "chosen_action_sep_float": (
                round(self.chosen_action_sep_float, 6)
                if self.chosen_action_sep_float is not None
                else None
            ),
            "lp_calls_in_step": self.lp_calls_in_step,
        }


@dataclass(frozen=True)
class DriftCEGResult:
    """Final verified outcome of Stage 2 CEG-Explorer closed-loop active perception."""

    final_result: SequentialDriftInversionResult
    actions_taken: tuple[DriftAction, ...]
    history: tuple[DriftObservation, ...]
    steps: tuple[DriftCEGStepTrace, ...] = field(default_factory=tuple)
    total_lp_calls: int = 0

    @property
    def status(self) -> CertStatus:
        return self.final_result.status

    @property
    def num_actions(self) -> int:
        return len(self.actions_taken)

    def to_dict(self) -> dict[str, object]:
        return {
            "final_status": self.status.value,
            "num_actions": self.num_actions,
            "total_lp_calls": self.total_lp_calls,
            "final_k1_interval": (
                [str(self.final_result.k1_interval[0]), str(self.final_result.k1_interval[1])]
                if self.final_result.k1_interval is not None
                else None
            ),
            "final_k1_width_float": (
                float(self.final_result.k1_interval[1] - self.final_result.k1_interval[0])
                if self.final_result.k1_interval is not None
                else None
            ),
            "actions_taken": [a.to_dict() for a in self.actions_taken],
            "final_report": self.final_result.report.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
        }


def build_2taxel_force_alpha_grid(
    f_min: Fraction,
    f_max: Fraction,
    num_forces: int = 6,
    num_alphas: int = 5,
    alpha_min: Fraction = Fraction(0),
    alpha_max: Fraction = Fraction(1),
) -> list[DriftAction]:
    """Build deterministic exact-rational grid for 2-taxel (F, alpha) actions:
    p = (alpha * F, (1 - alpha) * F).
    """
    forces: list[Fraction] = []
    if num_forces <= 1 or f_min == f_max:
        forces = [f_min]
    else:
        for i in range(num_forces):
            forces.append(f_min + (f_max - f_min) * Fraction(i, num_forces - 1))

    alphas: list[Fraction] = []
    if num_alphas <= 1 or alpha_min == alpha_max:
        alphas = [alpha_min]
    else:
        for j in range(num_alphas):
            alphas.append(alpha_min + (alpha_max - alpha_min) * Fraction(j, num_alphas - 1))

    grid: list[DriftAction] = []
    seen: set[DriftAction] = set()
    for f_val in forces:
        for a_val in alphas:
            act = DriftAction(forces=(a_val * f_val, (Fraction(1) - a_val) * f_val))
            if act not in seen:
                seen.add(act)
                grid.append(act)
    return grid


def _pair_output_separation_float(
    model: DriftArrayModel,
    witness: DriftCollisionWitness,
    action: DriftAction,
) -> float:
    """Fast float l_inf output separation ||y(w_a, u) - y(w_b, u)||_inf (proposal only)."""
    ya = model.forward_exact(witness.world_a, action)
    yb = model.forward_exact(witness.world_b, action)
    return max(abs(float(a) - float(b)) for a, b in zip(ya, yb))


def _build_prior_scale_invariant_witness(
    model: DriftArrayModel,
) -> DriftCollisionWitness | None:
    """Construct a verified scale-invariant collision pair in the prior domain
    (same bias b=0, k_b = lam * k_a, g_b = lam * g_a) to guide Step 0 toward
    saturation-breaking actions.
    """
    max_lam = min(model.k_max / model.k_min, model.g_max / model.g_min)
    if max_lam <= Fraction(1):
        return None
    w_a = DriftWorldState(
        stiffnesses=tuple(model.k_min for _ in range(model.dim)),
        gain=model.g_min,
        bias=Fraction(0),
    )
    w_b = DriftWorldState(
        stiffnesses=tuple(model.k_min * max_lam for _ in range(model.dim)),
        gain=model.g_min * max_lam,
        bias=Fraction(0),
    )
    cand = DriftCollisionWitness(world_a=w_a, world_b=w_b)
    rep = verify_drift_collision_witness(model, (), (), cand)
    if rep.status == CertStatus.COLLISION:
        return cand
    return None


def run_ceg_drift_explorer(
    model: DriftArrayModel,
    oracle: ObservationOracle,
    candidate_actions: Sequence[DriftAction],
    initial_history: Sequence[DriftObservation] = (),
    max_steps: int = 6,
    num_t_slices: int = 8,
    stats: LPStats | None = None,
) -> DriftCEGResult:
    """Run closed-loop counterexample-guided active perception under unknown drift (g, b).

    At each iteration:
    1. Certifies current history via ``sequential_drift_set_inversion`` (exact Fraction).
    2. Stops immediately if ``SEPARATED``.
    3. Selects next action u_{t+1} from ``candidate_actions`` maximizing output
       separation on the active counterexample witness (preferring unvisited actions),
       queries ``oracle(u_{t+1})``, appends observation, and repeats.
    """
    local_stats = stats if stats is not None else LPStats()
    start_calls = local_stats.lp_calls

    history: list[DriftObservation] = list(initial_history)
    actions_taken: list[DriftAction] = []
    traces: list[DriftCEGStepTrace] = []

    # Step 0 evaluation (before taking new actions)
    step0_lp_start = local_stats.lp_calls
    cur_res = sequential_drift_set_inversion(
        model, history, num_t_slices=num_t_slices, stats=local_stats
    )
    traces.append(
        DriftCEGStepTrace(
            step=0,
            action_taken=None,
            observation=None,
            verdict=cur_res.status,
            k1_interval=cur_res.k1_interval,
            worst_witness=cur_res.collision_witness,
            chosen_action_sep_float=None,
            lp_calls_in_step=local_stats.lp_calls - step0_lp_start,
        )
    )

    if cur_res.status == CertStatus.SEPARATED:
        return DriftCEGResult(
            final_result=cur_res,
            actions_taken=(),
            history=tuple(history),
            steps=tuple(traces),
            total_lp_calls=local_stats.lp_calls - start_calls,
        )

    prior_scale_witness = _build_prior_scale_invariant_witness(model)
    visited: set[DriftAction] = {obs.action for obs in history}

    for step_idx in range(1, max_steps + 1):
        # Choose active counterexample to separate
        if not history and prior_scale_witness is not None:
            active_witness = prior_scale_witness
        elif cur_res.collision_witness is not None:
            active_witness = cur_res.collision_witness
        else:
            active_witness = prior_scale_witness

        pool_candidates = [u for u in candidate_actions if u not in visited]
        if not pool_candidates:
            pool_candidates = list(candidate_actions)
        if not pool_candidates:
            break

        if active_witness is not None:
            scored = sorted(
                (
                    (_pair_output_separation_float(model, active_witness, u), idx, u)
                    for idx, u in enumerate(pool_candidates)
                ),
                key=lambda item: (-item[0], item[1]),
            )
            best_sep, _, chosen_action = scored[0]
        else:
            best_sep = 0.0
            chosen_action = pool_candidates[0]

        visited.add(chosen_action)
        obs_new = oracle(chosen_action)
        history.append(obs_new)
        actions_taken.append(chosen_action)

        step_lp_start = local_stats.lp_calls
        cur_res = sequential_drift_set_inversion(
            model, history, num_t_slices=num_t_slices, stats=local_stats
        )
        traces.append(
            DriftCEGStepTrace(
                step=step_idx,
                action_taken=chosen_action,
                observation=obs_new,
                verdict=cur_res.status,
                k1_interval=cur_res.k1_interval,
                worst_witness=cur_res.collision_witness,
                chosen_action_sep_float=best_sep,
                lp_calls_in_step=local_stats.lp_calls - step_lp_start,
            )
        )

        if cur_res.status == CertStatus.SEPARATED:
            break

    return DriftCEGResult(
        final_result=cur_res,
        actions_taken=tuple(actions_taken),
        history=tuple(history),
        steps=tuple(traces),
        total_lp_calls=local_stats.lp_calls - start_calls,
    )
