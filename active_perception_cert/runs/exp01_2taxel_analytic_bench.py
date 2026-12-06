"""Stage 1 Regression & Smoke Benchmark: 2-Taxel Coupled Hard-Saturation Active Pressing.

Demonstrates:
1. Single-step static collision detection (saturation-induced indistinguishability).
2. Two-step active separation optimization via CEG-Explorer.
3. Strict Zero-False-Safety verification isolation (pure-stdlib Fraction verifier
   + tamper resistance test + AST import isolation check).
4. ``tier0_analytic_baseline()`` alignment hook & theory-solver consistency gate.
5. Structured ``runs/exp01_2taxel_analytic_bench/receipt.json`` and
   ``manifests/SHA256SUMS.json`` generation.
"""

from __future__ import annotations

import ast
import sys
import time
from fractions import Fraction
from pathlib import Path

# Ensure project root is importable regardless of current working directory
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
    certify_set_inversion,
    check_theory_solver_consistency,
    plan_separating_action_ceg,
    tier0_analytic_baseline,
)
from src.verify import (
    BranchDualProof,
    CertStatus,
    CollisionWitness,
    DualBoundProof,
    RunReceipt,
    SeparationCertificate,
    enumerate_branch_keys,
    update_sha256_manifest,
    verify_collision_witness,
    verify_separation_certificate,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp01_2taxel_analytic_bench"
SEED = 20260401


def _check_verify_module_isolation(project_root: Path) -> tuple[bool, str]:
    """AST-audit ``src/verify/*.py`` to guarantee zero numpy/scipy/solver imports."""
    forbidden = {"numpy", "scipy", "cvxpy", "pulp", "ortools", "gurobipy", "src.solvers"}
    verify_dir = project_root / "src" / "verify"
    violations: list[str] = []
    for py_file in sorted(verify_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in forbidden or alias.name in forbidden:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root_mod = mod.split(".")[0]
                if root_mod in forbidden or mod in forbidden:
                    violations.append(f"{py_file.name}: from {mod} import ...")
    if violations:
        return (False, f"Forbidden imports in src/verify: {violations}")
    return (True, "AST audit confirmed src/verify imports pure stdlib + src.models only")


def build_stage1_model() -> Taxel2PressModel:
    """Construct the canonical Stage 1 2-taxel coupled hard-saturation pressing model."""
    return Taxel2PressModel(
        domain=StiffnessDomain(
            k1_min=Fraction(1, 1),
            k1_max=Fraction(4, 1),
            k2_min=Fraction(1, 1),
            k2_max=Fraction(4, 1),
        ),
        action_bounds=ActionBounds(
            f_min=Fraction(1, 2),
            f_max=Fraction(6, 1),
            alpha_min=Fraction(0, 1),
            alpha_max=Fraction(1, 1),
        ),
        coupling=CouplingKernel(c=Fraction(1, 5), mode="row_stochastic"),
        saturation=SaturationOperator(s_min=Fraction(0), s_max=Fraction(2, 1), mode="hard"),
        noise=NoiseBox.uniform(dim=2, eps=Fraction(1, 50)),
        task=TaskSpec(delta=Fraction(1, 2), metric="stiffness_linf"),
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    lp_stats = LPStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # Gate 0: Strict verification isolation (AST audit)
    iso_ok, iso_msg = _check_verify_module_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    # ------------------------------------------------------------------
    # Case 1: Single-step saturated COLLISION -> 2-step active SEPARATED
    # ------------------------------------------------------------------
    model = build_stage1_model()
    k_true = State2Taxel(k1=Fraction(6, 5), k2=Fraction(5, 2))  # (1.2, 2.5)
    u1 = Action2Taxel(force=Fraction(6, 1), alpha=Fraction(5, 6))  # Heavy load on taxel 1
    y1 = model.forward_exact(k_true, u1)  # Exact noiseless observation in noise box
    history = (Observation2Taxel(action=u1, y=y1),)

    # Tier 0 analytic baseline check on static step
    tier0_static = tier0_analytic_baseline(model, history, planned_actions=())

    # Run CEG-Explorer (static certification + 2-step active separation optimization)
    ceg_res = plan_separating_action_ceg(
        model=model,
        history=history,
        max_iterations=12,
        num_forces=9,
        num_alphas=9,
        stats=lp_stats,
    )

    # Re-check theory-solver consistency on static and planned steps
    cons_static_ok, cons_static_msg = check_theory_solver_consistency(
        tier0_static,
        ceg_res.static_result.status,
        solver_exact_gap=ceg_res.static_result.report.exact_task_gap,
        solver_exact_dual_bound=ceg_res.static_result.report.exact_max_dual_bound,
    )
    record_gate("tier0_consistency_static", cons_static_ok, cons_static_msg)

    planned_tuple = (ceg_res.selected_action,) if ceg_res.selected_action is not None else ()
    tier0_step2 = tier0_analytic_baseline(model, history, planned_actions=planned_tuple)
    cons_step2_ok, cons_step2_msg = check_theory_solver_consistency(
        tier0_step2,
        ceg_res.final_result.status,
        solver_exact_gap=ceg_res.final_result.report.exact_task_gap,
        solver_exact_dual_bound=ceg_res.final_result.report.exact_max_dual_bound,
    )
    record_gate("tier0_consistency_step2", cons_step2_ok, cons_step2_msg)

    record_gate(
        "case1_static_collision_detected",
        ceg_res.static_result.status == CertStatus.COLLISION,
        f"Static verdict={ceg_res.static_result.status.value}, "
        f"exact_gap={ceg_res.static_result.report.exact_task_gap}",
    )
    record_gate(
        "case1_active_step2_separated",
        ceg_res.final_result.status == CertStatus.SEPARATED and ceg_res.selected_action is not None,
        f"Step2 verdict={ceg_res.final_result.status.value}, "
        f"action={ceg_res.selected_action}, "
        f"exact_max_dual_bound={ceg_res.final_result.report.exact_max_dual_bound}",
    )

    # ------------------------------------------------------------------
    # Case 2: Zero-False-Safety tamper resistance self-test
    # ------------------------------------------------------------------
    # 2a) Forged collision witness (identical states -> gap = 0 < delta)
    forged_witness = CollisionWitness(state_a=k_true, state_b=k_true)
    forged_w_rep = verify_collision_witness(model, history, (), forged_witness)
    record_gate(
        "case2a_reject_forged_collision_witness",
        forged_w_rep.status == CertStatus.UNRESOLVED,
        f"Forged witness verdict={forged_w_rep.status.value} ({forged_w_rep.reason})",
    )

    # 2b) Forged separation certificate on static colliding history (all-zero duals)
    static_branches = enumerate_branch_keys(model, ())
    forged_cert = SeparationCertificate(
        branch_proofs=tuple(
            BranchDualProof(
                branch_key=bk,
                objective_proofs={
                    name: DualBoundProof(lambdas=())
                    for name in ("s1_a_minus_b", "s1_b_minus_a", "s2_a_minus_b", "s2_b_minus_a")
                },
            )
            for bk in static_branches
        )
    )
    forged_s_rep = verify_separation_certificate(model, history, (), forged_cert)
    record_gate(
        "case2b_reject_forged_separation_cert",
        forged_s_rep.status == CertStatus.UNRESOLVED,
        f"Forged separation cert verdict={forged_s_rep.status.value} ({forged_s_rep.reason})",
    )

    # ------------------------------------------------------------------
    # Case 3: Blind-sensor Tier 0 alignment check (2*eps >= S_max - S_min)
    # ------------------------------------------------------------------
    blind_model = Taxel2PressModel(
        domain=model.domain,
        action_bounds=model.action_bounds,
        coupling=model.coupling,
        saturation=model.saturation,
        noise=NoiseBox.uniform(dim=2, eps=Fraction(1, 1)),  # 2*eps = 2 >= S_max = 2
        task=model.task,
    )
    tier0_blind = tier0_analytic_baseline(blind_model, history=(), planned_actions=(u1,))
    blind_solver_res = certify_set_inversion(
        blind_model, history=(), planned_actions=(u1,), stats=lp_stats
    )
    blind_cons_ok, blind_cons_msg = check_theory_solver_consistency(
        tier0_blind,
        blind_solver_res.status,
        solver_exact_gap=blind_solver_res.report.exact_task_gap,
        solver_exact_dual_bound=blind_solver_res.report.exact_max_dual_bound,
    )
    record_gate(
        "case3_blind_sensor_tier0_alignment",
        blind_cons_ok
        and tier0_blind.analytic_verdict == CertStatus.COLLISION
        and blind_solver_res.status == CertStatus.COLLISION,
        f"Tier0={tier0_blind.analytic_verdict.value}, Solver={blind_solver_res.status.value}, {blind_cons_msg}",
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
        },
        lp_calls=lp_stats.lp_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "model": model.to_dict(),
            "case1_true_state": k_true.to_dict(),
            "case1_step1_observation": history[0].to_dict(),
            "ceg_config": {"max_iterations": 12, "num_forces": 9, "num_alphas": 9},
        },
        results={
            "case1_ceg_explorer": ceg_res.to_dict(),
            "case1_tier0_static": tier0_static.to_dict(),
            "case1_tier0_step2": tier0_step2.to_dict(),
            "case2_tamper_resistance": {
                "forged_collision_witness": forged_w_rep.to_dict(),
                "forged_separation_certificate": forged_s_rep.to_dict(),
            },
            "case3_blind_sensor_alignment": {
                "tier0": tier0_blind.to_dict(),
                "solver": blind_solver_res.report.to_dict(),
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
    print(f"[{receipt.exp_id}] GATE={receipt.gate_status} | LP calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s")
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
