"""AP-v3.0 Core Package: Six-state semantics, unknown-S MILP, pure-Fraction verifier,
4x4 sensitivity H(c), and 3-load soft_rational closed-form inversion.
"""

from .coupling_sensitivity import (
    SensitivityMetrics4x4,
    analyze_H_sensitivity,
    build_H_matrix_exact,
)
from .semantics import (
    SatModeTrichotomy,
    V3CertStatus,
    classify_saturation_mode_no_oracle,
    to_v2_status,
)
from .soft_three_load import (
    ThreeLoadSoftResult,
    invert_three_load_soft_rational_exact,
)
from .unknown_s_inversion import (
    UnknownSInversionResult,
    V3SolverStats,
    solve_unknown_s_inversion,
)
from .v3_verifier import (
    UnknownSModeProof,
    UnknownSModelSpec,
    UnknownSWorldState,
    V3VerificationReport,
    build_unknown_s_mode_system_exact,
    enumerate_unknown_s_sat_modes,
    exact_det_4x4,
    verify_unknown_s_collision_witness,
    verify_unknown_s_gauge_nogo,
    verify_unknown_s_k1_enclosure,
)

__all__ = [
    "SatModeTrichotomy",
    "SensitivityMetrics4x4",
    "ThreeLoadSoftResult",
    "UnknownSInversionResult",
    "UnknownSModeProof",
    "UnknownSModelSpec",
    "UnknownSWorldState",
    "V3CertStatus",
    "V3SolverStats",
    "V3VerificationReport",
    "analyze_H_sensitivity",
    "build_H_matrix_exact",
    "build_unknown_s_mode_system_exact",
    "classify_saturation_mode_no_oracle",
    "enumerate_unknown_s_sat_modes",
    "exact_det_4x4",
    "invert_three_load_soft_rational_exact",
    "solve_unknown_s_inversion",
    "to_v2_status",
    "verify_unknown_s_collision_witness",
    "verify_unknown_s_gauge_nogo",
    "verify_unknown_s_k1_enclosure",
]
