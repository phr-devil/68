"""Pure standard-library exact verification & run-integrity package.

GOVERNANCE RULE (Zero False Safety):
    This package MUST NOT import numpy, scipy, or any floating-point optimizer.
    All final verdicts (SEPARATED / COLLISION / UNRESOLVED) are verified in exact
    ``fractions.Fraction`` arithmetic on the original nonlinear physical model.
"""

from .certificates import (
    BranchDualProof,
    CertStatus,
    CollisionWitness,
    DriftCollisionWitness,
    DriftTSliceProof,
    DualBoundProof,
    ExactLinearSystem,
    ReparamModeProof,
    SeparationCertificate,
    VerificationReport,
    build_drift_t_slice_system_exact,
    build_history_system_exact,
    build_pairwise_branch_system_exact,
    build_reparam_drift_mode_system_exact,
    compute_exact_beta_interval_for_t_slice,
    enumerate_branch_keys,
    enumerate_drift_sat_modes,
    evaluate_neumaier_dual_bound_exact,
    verify_collision_witness,
    verify_drift_collision_witness,
    verify_drift_t_split_k1_enclosure,
    verify_drift_universal_scale_collision,
    verify_reparam_drift_k1_enclosure,
    verify_separation_certificate,
    verify_universal_action_collision_witness,
)
from .integrity import (
    RunReceipt,
    sha256_file,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)

__all__ = [
    "BranchDualProof",
    "CertStatus",
    "CollisionWitness",
    "DriftCollisionWitness",
    "DriftTSliceProof",
    "DualBoundProof",
    "ExactLinearSystem",
    "ReparamModeProof",
    "RunReceipt",
    "SeparationCertificate",
    "VerificationReport",
    "build_drift_t_slice_system_exact",
    "build_history_system_exact",
    "build_pairwise_branch_system_exact",
    "build_reparam_drift_mode_system_exact",
    "compute_exact_beta_interval_for_t_slice",
    "enumerate_branch_keys",
    "enumerate_drift_sat_modes",
    "evaluate_neumaier_dual_bound_exact",
    "sha256_file",
    "update_sha256_manifest",
    "verify_collision_witness",
    "verify_drift_collision_witness",
    "verify_drift_t_split_k1_enclosure",
    "verify_drift_universal_scale_collision",
    "verify_reparam_drift_k1_enclosure",
    "verify_separation_certificate",
    "verify_sha256_manifest",
    "verify_universal_action_collision_witness",
    "write_receipt",
]
