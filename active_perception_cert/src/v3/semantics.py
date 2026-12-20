"""AP-v3.0 Six-State Certification Semantics & No-Oracle-Leakage Mode Trichotomy.

Pure Python standard library module.

Six-State Certification Enum (distinguishing posterior, policy, and limit quantifiers):
- POSTERIOR_CERTIFIED : Posterior-level; all worlds consistent with history H
                        satisfy d_task(x, x') <= 2*tau. (v2: SEPARATED)
- AMBIGUOUS_NOW       : Posterior-level; verified collision witness exists in
                        current feasible set F(H). (v2: COLLISION)
- POLICY_CERTIFIED    : Policy-level; exists closed-loop policy pi in Pi_CL
                        guaranteeing worst-case error <= tau. (v2: SEPARATED)
- ACTIVE_NO_GO        : Limit-level (minimax); for ALL pi in Pi_CL, an unbreakable
                        collision witness exists across action box U. (v2: COLLISION)
- MODEL_INCONSISTENT  : Feasible parameter set F(H) is empty. (v2: INCONSISTENT)
- UNRESOLVED          : Timeout, solver failure, or unverified certificate; NEVER
                        promoted to POSTERIOR_CERTIFIED / POLICY_CERTIFIED.
"""

from __future__ import annotations

from enum import Enum
from fractions import Fraction


class V3CertStatus(str, Enum):
    """Canonical six-state AP-v3.0 certification verdict."""

    POSTERIOR_CERTIFIED = "POSTERIOR_CERTIFIED"
    AMBIGUOUS_NOW = "AMBIGUOUS_NOW"
    POLICY_CERTIFIED = "POLICY_CERTIFIED"
    ACTIVE_NO_GO = "ACTIVE_NO_GO"
    MODEL_INCONSISTENT = "MODEL_INCONSISTENT"
    UNRESOLVED = "UNRESOLVED"


class SatModeTrichotomy(str, Enum):
    """No-oracle-leakage saturation mode classification from public prior only."""

    POSSIBLE_SAT = "POSSIBLE_SAT"
    GUARANTEED_SAT = "GUARANTEED_SAT"
    CERTIFIED_MODE = "CERTIFIED_MODE"


def to_v2_status(status: V3CertStatus) -> str:
    """Backward mapping from AP-v3.0 six-state semantics to v2.0 four-state labels."""
    mapping = {
        V3CertStatus.POSTERIOR_CERTIFIED: "SEPARATED",
        V3CertStatus.POLICY_CERTIFIED: "SEPARATED",
        V3CertStatus.AMBIGUOUS_NOW: "COLLISION",
        V3CertStatus.ACTIVE_NO_GO: "COLLISION",
        V3CertStatus.MODEL_INCONSISTENT: "INCONSISTENT",
        V3CertStatus.UNRESOLVED: "UNRESOLVED",
    }
    return mapping[status]


def classify_saturation_mode_no_oracle(
    q_min_prior: Fraction,
    q_max_prior: Fraction,
    s_min: Fraction,
    s_max: Fraction,
    certified_tag: str | None = None,
) -> tuple[SatModeTrichotomy, tuple[str, ...]]:
    """Classify channel saturation mode purely from public prior [q_min, q_max] and [S_min, S_max].

    NEVER inspects hidden ground-truth state x* (eliminates oracle leakage).
    Returns (trichotomy_tag, allowed_exact_mode_letters).
    """
    if certified_tag is not None:
        return (SatModeTrichotomy.CERTIFIED_MODE, (certified_tag,))
    if q_max_prior == Fraction(0):
        return (SatModeTrichotomy.CERTIFIED_MODE, ("Z",))
    if q_min_prior >= s_max:
        return (SatModeTrichotomy.GUARANTEED_SAT, ("S",))
    if q_max_prior <= s_min:
        return (SatModeTrichotomy.CERTIFIED_MODE, ("L",))
    return (SatModeTrichotomy.POSSIBLE_SAT, ("L", "S"))
