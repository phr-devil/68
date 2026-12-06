"""Floating-point proposal solvers, CEG-Explorer planner, and Tier 0 analytic interface.

All proposals produced by this package are verified independently by ``src.verify``
before any ``SEPARATED`` or ``COLLISION`` verdict is emitted.
"""

from .baselines_drift import (
    StrategyName,
    StrategyTrialResult,
    run_exploration_strategy,
)
from .ceg_drift_explorer import (
    DriftCEGResult,
    DriftCEGStepTrace,
    build_2taxel_force_alpha_grid,
    run_ceg_drift_explorer,
)
from .ceg_explorer import CEGPlanResult, plan_separating_action_ceg
from .reparam_drift_inversion import (
    ReparamDriftInversionResult,
    ReparamSolverStats,
    reparam_drift_set_inversion,
)
from .seq_drift_inversion import (
    SequentialDriftInversionResult,
    sequential_drift_set_inversion,
)
from .set_inversion import (
    LPStats,
    SetInversionResult,
    certify_set_inversion,
)
from .tier0_interface import (
    Stage2Tier0Result,
    Tier0AnalyticResult,
    Tier0Status,
    ap_t_tier0_stage2_sat_break_check,
    check_theory_solver_consistency,
    tier0_analytic_baseline,
)

__all__ = [
    "CEGPlanResult",
    "DriftCEGResult",
    "DriftCEGStepTrace",
    "LPStats",
    "ReparamDriftInversionResult",
    "ReparamSolverStats",
    "SequentialDriftInversionResult",
    "SetInversionResult",
    "Stage2Tier0Result",
    "StrategyName",
    "StrategyTrialResult",
    "Tier0AnalyticResult",
    "Tier0Status",
    "ap_t_tier0_stage2_sat_break_check",
    "build_2taxel_force_alpha_grid",
    "certify_set_inversion",
    "check_theory_solver_consistency",
    "plan_separating_action_ceg",
    "reparam_drift_set_inversion",
    "run_ceg_drift_explorer",
    "run_exploration_strategy",
    "sequential_drift_set_inversion",
    "tier0_analytic_baseline",
]
