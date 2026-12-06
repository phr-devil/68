"""Stage 1 Closure & Exact AP-T Alignment Regression: ``exp02_tier0_exact_alignment``.

Verifies exact mathematical alignment between AP-T (AP-T-01 & AP-T-02) closed-form
pure-Fraction Tier-0 bounds, the independent pure-stdlib Fraction verifier, and
CEG-Explorer across two canonical benchmark cases:

- Case A (Breakable Static Deadlock):
    k in [1, 5], c = 1/5, S = 1, delta = 1/20, tau = 1/2 (2*tau = 1),
    F in [1, 5], u0 = (5, 1/2).
    * Static u0 -> COLLISION, k_sat = 4, F0_crit = 10/3.
    * Tier-0 -> SEPARATED with optimal minimum-force action u1* = (3/2, 1).
    * Independent Fraction verifier certifies SEPARATED for u1* on S_sat(u0).
    * CEG-Explorer minimum feasible separating force >= 3/2 (no false safety).

- Case B (Active No-Go Unbreakable Counterexample):
    Same physics, F in [10, 12], u0 = (10, 1/2).
    * Tier-0 -> COLLISION (AP-T-02_ACTIVE_NO_GO).
    * Independent Fraction verifier proves witness x=(1, 1), x'=(21/10, 1) is
      unbreakable across the entire continuous action box [10, 12] x [0, 1].
    * CEG-Explorer finds no legal separating action (zero false safety).
"""

from __future__ import annotations

import ast
import sys
import time
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy

from src.models import (
    Action2Taxel,
    ActionBounds,
    CouplingKernel,
    NoiseBox,
    Observation2Taxel,
    SaturationOperator,
    State2Taxel,
    StiffnessDomain,
    TaskSpec,
    Taxel2PressModel,
)
from src.solvers import (
    LPStats,
    Tier0Status,
    certify_set_inversion,
    check_theory_solver_consistency,
    plan_separating_action_ceg,
    tier0_analytic_baseline,
)
from src.verify import (
    CertStatus,
    CollisionWitness,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    verify_universal_action_collision_witness,
    write_receipt,
)


EXP_ID = "exp02_tier0_exact_alignment"
SEED = 20260402


def _audit_tier0_pure_fraction(project_root: Path) -> tuple[bool, str]:
    """AST-audit ``src/solvers/tier0_interface.py`` to guarantee zero float/numpy/scipy."""
    path = project_root / "src" / "solvers" / "tier0_interface.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden_mods = {"numpy", "scipy", "math"}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_mods:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in forbidden_mods:
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "float":
                violations.append(f"float() call at line {node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"float literal {node.value!r} at line {node.lineno}")
    if violations:
        return (False, f"Zero-float audit failed in tier0_interface.py: {violations}")
    return (True, "AST audit confirmed tier0_interface.py is 100% pure Fraction (zero float/numpy/scipy)")


def _build_apt_model(f_min: Fraction, f_max: Fraction) -> Taxel2PressModel:
    """Build unified AP-T physics model: k in [1,5], c=1/5, S=1, delta=1/20, 2*tau=1."""
    return Taxel2PressModel(
        domain=StiffnessDomain(
            k1_min=Fraction(1, 1),
            k1_max=Fraction(5, 1),
            k2_min=Fraction(1, 1),
            k2_max=Fraction(5, 1),
        ),
        action_bounds=ActionBounds(
            f_min=f_min,
            f_max=f_max,
            alpha_min=Fraction(0, 1),
            alpha_max=Fraction(1, 1),
        ),
        coupling=CouplingKernel(c=Fraction(1, 5), mode="row_stochastic"),
        saturation=SaturationOperator(s_min=Fraction(0), s_max=Fraction(1, 1), mode="hard"),
        noise=NoiseBox.uniform(dim=2, eps=Fraction(1, 20)),
        task=TaskSpec(delta=Fraction(1, 1), metric="k1_abs"),  # 2*tau = 1
    )


def _plateau_history(u0: Action2Taxel, s_sat: Fraction) -> tuple[Observation2Taxel, ...]:
    """Exact full-saturation plateau S_sat(u0) = {k : T(k, u0) = (S, S)}."""
    return (
        Observation2Taxel(
            action=u0,
            y=(s_sat, s_sat),
            eps_override=NoiseBox.uniform(dim=2, eps=Fraction(0)),
        ),
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    lp_stats = LPStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # Governance Gate: Tier-0 pure Fraction audit (zero float)
    t0_iso_ok, t0_iso_msg = _audit_tier0_pure_fraction(PROJECT_ROOT)
    record_gate("tier0_pure_fraction_audit", t0_iso_ok, t0_iso_msg)

    # ==================================================================
    # Case A: Static deadlock breakable by active action
    # ==================================================================
    model_a = _build_apt_model(f_min=Fraction(1, 1), f_max=Fraction(5, 1))
    u0_a = Action2Taxel(force=Fraction(5, 1), alpha=Fraction(1, 2))
    hist_a = _plateau_history(u0_a, s_sat=Fraction(1, 1))

    # A1: Static u0 certification + Tier-0 k_sat = 4
    static_a = certify_set_inversion(model_a, hist_a, planned_actions=(), stats=lp_stats)
    tier0_a = tier0_analytic_baseline(model_a, history=hist_a, u0=u0_a)

    record_gate(
        "caseA_1_static_collision_and_ksat_eq_4",
        static_a.status == CertStatus.COLLISION
        and tier0_a.k_sat == Fraction(4, 1)
        and tier0_a.f0_crit == Fraction(10, 3),
        f"static={static_a.status.value} (gap={static_a.report.exact_task_gap}), "
        f"k_sat={tier0_a.k_sat}, F0_crit={tier0_a.f0_crit}",
    )

    # A2: Tier-0 outputs u1* = (3/2, 1)
    expected_u1_star = Action2Taxel(force=Fraction(3, 2), alpha=Fraction(1, 1))
    record_gate(
        "caseA_2_tier0_optimal_u1_star",
        tier0_a.analytic_verdict == Tier0Status.SEPARATED
        and tier0_a.optimal_action == expected_u1_star
        and tier0_a.f1_low == Fraction(3, 2)
        and tier0_a.f1_high == Fraction(9, 4),
        f"verdict={tier0_a.analytic_verdict.value}, u1*={tier0_a.optimal_action}, "
        f"window=[{tier0_a.f1_low}, {tier0_a.f1_high}]",
    )

    # A3: Independent Fraction verifier confirms u1* = (3/2, 1) on S_sat(u0) -> SEPARATED
    u1_star_res = certify_set_inversion(
        model_a, hist_a, planned_actions=(expected_u1_star,), stats=lp_stats
    )
    cons_a_ok, cons_a_msg = check_theory_solver_consistency(
        tier0_a,
        u1_star_res.status,
        solver_exact_gap=u1_star_res.report.exact_task_gap,
        solver_exact_dual_bound=u1_star_res.report.exact_max_dual_bound,
    )
    record_gate(
        "caseA_3_verify_u1_star_separated",
        u1_star_res.status == CertStatus.SEPARATED and cons_a_ok,
        f"u1* verdict={u1_star_res.status.value}, "
        f"exact_max_dual_bound={u1_star_res.report.exact_max_dual_bound}, {cons_a_msg}",
    )

    # A4: CEG-Explorer min-force search on [1, 5] x [0, 1] -> feasible min force >= 3/2
    # Also explicitly probe sub-threshold force (5/4, 1) to confirm NO false safety below 3/2.
    sub_thresh_action = Action2Taxel(force=Fraction(5, 4), alpha=Fraction(1, 1))
    sub_thresh_res = certify_set_inversion(
        model_a, hist_a, planned_actions=(sub_thresh_action,), stats=lp_stats
    )
    ceg_a = plan_separating_action_ceg(
        model=model_a,
        history=hist_a,
        max_iterations=24,
        num_forces=17,  # step = 1/4: 1, 5/4, 3/2, 7/4, 2, ...
        num_alphas=9,   # step = 1/8: 0, 1/8, ..., 1
        prefer_min_force=True,
        stats=lp_stats,
    )
    ceg_a_force = ceg_a.selected_action.force if ceg_a.selected_action is not None else None
    record_gate(
        "caseA_4_ceg_min_force_ge_3_over_2",
        ceg_a.status == CertStatus.SEPARATED
        and ceg_a_force is not None
        and ceg_a_force >= Fraction(3, 2)
        and sub_thresh_res.status == CertStatus.COLLISION,
        f"CEG verdict={ceg_a.status.value}, action={ceg_a.selected_action}, "
        f"sub-threshold (5/4, 1) verdict={sub_thresh_res.status.value} "
        f"(gap={sub_thresh_res.report.exact_task_gap})",
    )

    # ==================================================================
    # Case B: Active No-Go unbreakable counterexample
    # ==================================================================
    model_b = _build_apt_model(f_min=Fraction(10, 1), f_max=Fraction(12, 1))
    u0_b = Action2Taxel(force=Fraction(10, 1), alpha=Fraction(1, 2))
    hist_b = _plateau_history(u0_b, s_sat=Fraction(1, 1))

    # B1: Tier-0 -> COLLISION (ACTIVE_NO_GO)
    tier0_b = tier0_analytic_baseline(model_b, history=hist_b, u0=u0_b)
    record_gate(
        "caseB_1_tier0_active_no_go",
        tier0_b.analytic_verdict == Tier0Status.COLLISION
        and tier0_b.formula_id == "AP-T-02_ACTIVE_NO_GO",
        f"verdict={tier0_b.analytic_verdict.value}, formula={tier0_b.formula_id}, "
        f"F2_sat_no_go={tier0_b.f2_sat_no_go}",
    )

    # B2: Independent Fraction verifier proves witness x=(1,1), x'=(21/10,1) unbreakable
    witness_b = CollisionWitness(
        state_a=State2Taxel(k1=Fraction(1, 1), k2=Fraction(1, 1)),
        state_b=State2Taxel(k1=Fraction(21, 10), k2=Fraction(1, 1)),
    )
    nogo_rep_b = verify_universal_action_collision_witness(model_b, hist_b, witness_b)
    record_gate(
        "caseB_2_verify_unbreakable_witness",
        nogo_rep_b.status == CertStatus.COLLISION
        and nogo_rep_b.exact_task_gap == Fraction(11, 10),
        f"verdict={nogo_rep_b.status.value}, gap={nogo_rep_b.exact_task_gap}, "
        f"reason={nogo_rep_b.reason}",
    )

    # B3: CEG-Explorer cannot find any legal separating action (no false safety)
    ceg_b = plan_separating_action_ceg(
        model=model_b,
        history=hist_b,
        max_iterations=12,
        num_forces=5,
        num_alphas=9,
        stats=lp_stats,
    )
    cons_b_ok, cons_b_msg = check_theory_solver_consistency(
        tier0_b,
        ceg_b.status,
        solver_exact_gap=ceg_b.final_result.report.exact_task_gap,
        solver_exact_dual_bound=ceg_b.final_result.report.exact_max_dual_bound,
    )
    record_gate(
        "caseB_3_ceg_no_false_safety",
        ceg_b.status == CertStatus.COLLISION and cons_b_ok,
        f"CEG verdict={ceg_b.status.value}, iters={len(ceg_b.iterations)}, {cons_b_msg}",
    )

    # ==================================================================
    # Sanity check: Tier-0 NOT_APPLICABLE on non-deadlock & ch2 relief slit
    # ==================================================================
    u0_no_deadlock = Action2Taxel(force=Fraction(3, 1), alpha=Fraction(1, 2))
    tier0_no_dl = tier0_analytic_baseline(model_a, u0=u0_no_deadlock)
    model_slit = _build_apt_model(f_min=Fraction(3, 1), f_max=Fraction(5, 1))
    tier0_slit = tier0_analytic_baseline(model_slit, u0=u0_a)
    record_gate(
        "tier0_not_applicable_branches",
        tier0_no_dl.analytic_verdict == Tier0Status.NOT_APPLICABLE
        and tier0_slit.analytic_verdict == Tier0Status.NOT_APPLICABLE,
        f"no_deadlock={tier0_no_dl.analytic_verdict.value} ({tier0_no_dl.formula_id}), "
        f"ch2_slit={tier0_slit.analytic_verdict.value} ({tier0_slit.formula_id})",
    )

    elapsed = time.perf_counter() - t0
    all_passed = all(bool(g["passed"]) for g in gate_checks)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_passed else "FAIL",
        seed=SEED,
        solver_versions={
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "lp_backend": "scipy.optimize.linprog(method='highs')",
            "verifier": "pure_stdlib_fractions.Fraction",
            "tier0": "pure_stdlib_fractions.Fraction (AP-T-01/AP-T-02)",
        },
        lp_calls=lp_stats.lp_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "unified_physics": {
                "k_min": "1",
                "k_max": "5",
                "c": "1/5",
                "S": "1",
                "delta": "1/20",
                "tau": "1/2",
                "two_tau": "1",
                "metric": "k1_abs",
            },
            "caseA": {"F_bounds": ["1", "5"], "u0": u0_a.to_dict()},
            "caseB": {
                "F_bounds": ["10", "12"],
                "u0": u0_b.to_dict(),
                "witness": witness_b.to_dict(),
            },
        },
        results={
            "caseA": {
                "tier0": tier0_a.to_dict(),
                "static_verification": static_a.report.to_dict(),
                "u1_star_verification": u1_star_res.report.to_dict(),
                "sub_threshold_probe": {
                    "action": sub_thresh_action.to_dict(),
                    "report": sub_thresh_res.report.to_dict(),
                },
                "ceg_explorer": ceg_a.to_dict(),
                "alignment_deviation": {
                    "k_sat_deviation": str(tier0_a.k_sat - Fraction(4, 1))
                    if tier0_a.k_sat is not None
                    else None,
                    "u1_star_force_deviation": str(
                        tier0_a.optimal_action.force - Fraction(3, 2)
                    )
                    if tier0_a.optimal_action is not None
                    else None,
                    "ceg_force_minus_f1_low": str(ceg_a_force - Fraction(3, 2))
                    if ceg_a_force is not None
                    else None,
                },
            },
            "caseB": {
                "tier0": tier0_b.to_dict(),
                "universal_witness_verification": nogo_rep_b.to_dict(),
                "ceg_explorer": ceg_b.to_dict(),
            },
            "tier0_not_applicable_checks": {
                "no_deadlock": tier0_no_dl.to_dict(),
                "channel2_relief_slit": tier0_slit.to_dict(),
            },
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "models" / "operators.py",
        PROJECT_ROOT / "src" / "models" / "taxel2_press.py",
        PROJECT_ROOT / "src" / "verify" / "certificates.py",
        PROJECT_ROOT / "src" / "verify" / "integrity.py",
        PROJECT_ROOT / "src" / "solvers" / "set_inversion.py",
        PROJECT_ROOT / "src" / "solvers" / "ceg_explorer.py",
        PROJECT_ROOT / "src" / "solvers" / "tier0_interface.py",
        Path(__file__).resolve(),
        receipt_path,
    ]
    manifest_path = update_sha256_manifest(PROJECT_ROOT, tracked)
    ok_manifest, manifest_errs = verify_sha256_manifest(PROJECT_ROOT, manifest_path)
    if not ok_manifest:
        raise RuntimeError(f"Manifest verification failed: {manifest_errs}")

    return (receipt, receipt_path, manifest_path)


def main() -> int:
    receipt, receipt_path, manifest_path = run_benchmark()
    print(
        f"[{receipt.exp_id}] GATE={receipt.gate_status} | "
        f"LP calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s"
    )
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
