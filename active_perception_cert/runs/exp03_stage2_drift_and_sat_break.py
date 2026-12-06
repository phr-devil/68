"""Stage 2 Regression Benchmark: ``exp03_stage2_drift_and_sat_break``.

Verifies Stage 2 unknown static calibration drift (g, b), AP-T-03 saturation-breaking
Tier-0 check, and LESSON-AP-02 outer-t sequential set inversion on unified exact
rational parameters:
    N = 2, K = [[4/5, 1/5], [1/5, 4/5]], k in [1, 6]^2, g in [1, 4],
    B = 2, S = 1, delta = 1/10, tau = 1/2 (2*tau = 1).

Cases:
- Case D1 (Force-limited Active No-Go, max_j p_{t,j} <= 9/10):
    * Tier-0 -> COLLISION (FORCE_BELOW_SATURATION_ACTIVE_NO_GO, P_sat_min = 1).
    * Independent Fraction verifier proves scale-invariant witness
      x=(1, 2), g=1, b=0 vs x'=(3, 6), g'=3, b'=0 is unbreakable across [0, 9/10]^2.
    * Sequential drift inversion after a linear press never falsely certifies SEPARATED.

- Case D2 (Dual-anchor gain tightening + outer-t sequential set inversion):
    * Dual-anchor y_sat = 13/5, y_zero = -3/10 -> Tier-0 returns NOT_APPLICABLE
      (reason=GAIN_BOUNDED_BY_DUAL_ANCHOR, NEVER SEPARATED) with exact
      g in [27/10, 31/10] (width = 2/5).
    * Contradictory dual-anchor returns INCONSISTENT.
    * Outer-t sequential set inversion (LESSON-AP-02):
      - Dual-anchor alone leaves k1 in [1, 6] (width 5, COLLISION).
      - Adding 1 linear-regime press p_2 = (5/4, 0) shrinks certified k1 interval
        to width <= 1 = 2*tau and achieves exact Fraction-verified SEPARATED.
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
    DriftAction,
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.solvers import (
    LPStats,
    Tier0Status,
    ap_t_tier0_stage2_sat_break_check,
    sequential_drift_set_inversion,
)
from src.verify import (
    CertStatus,
    DriftCollisionWitness,
    RunReceipt,
    update_sha256_manifest,
    verify_drift_universal_scale_collision,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp03_stage2_drift_and_sat_break"
SEED = 20260403


def _audit_isolation(project_root: Path) -> tuple[bool, str]:
    """AST-audit src/verify/*.py (no numpy/scipy/solvers) and tier0_interface.py (no float)."""
    verify_dir = project_root / "src" / "verify"
    forbidden_verify = {"numpy", "scipy", "cvxpy", "pulp", "ortools", "gurobipy", "src.solvers"}
    violations: list[str] = []
    for py_file in sorted(verify_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden_verify or alias.name in forbidden_verify:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".")[0] in forbidden_verify or mod in forbidden_verify:
                    violations.append(f"{py_file.name}: from {mod} import ...")

    tier0_path = project_root / "src" / "solvers" / "tier0_interface.py"
    tier0_tree = ast.parse(tier0_path.read_text(encoding="utf-8"), filename=str(tier0_path))
    for node in ast.walk(tier0_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"numpy", "scipy", "math"}:
                    violations.append(f"tier0_interface.py: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in {"numpy", "scipy", "math"}:
                violations.append(f"tier0_interface.py: from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            violations.append(f"tier0_interface.py: float() at line {node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"tier0_interface.py: float literal {node.value!r} at line {node.lineno}")

    if violations:
        return (False, f"Isolation/Zero-float audit failed: {violations}")
    return (True, "AST audit confirmed src/verify pure stdlib and tier0_interface pure Fraction")


def _build_stage2_model(p_max: Fraction) -> DriftArrayModel:
    return DriftArrayModel(
        coupling_matrix=(
            (Fraction(4, 5), Fraction(1, 5)),
            (Fraction(1, 5), Fraction(4, 5)),
        ),
        k_min=Fraction(1, 1),
        k_max=Fraction(6, 1),
        g_min=Fraction(1, 1),
        g_max=Fraction(4, 1),
        bias_bound=Fraction(2, 1),
        s_max=Fraction(1, 1),
        delta_noise=Fraction(1, 10),
        two_tau=Fraction(1, 1),  # tau = 1/2 -> 2*tau = 1
        p_max=p_max,
        task_metric="k1_abs",
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    lp_stats = LPStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # Governance Gate: AST isolation + pure-Fraction Tier-0
    iso_ok, iso_msg = _audit_isolation(PROJECT_ROOT)
    record_gate("isolation_and_zero_float_audit", iso_ok, iso_msg)

    # ==================================================================
    # Case D1: Force-limited Active No-Go (max_j p_{t,j} <= 9/10)
    # ==================================================================
    model_d1 = _build_stage2_model(p_max=Fraction(9, 10))
    tier0_d1 = ap_t_tier0_stage2_sat_break_check(model_d1)
    record_gate(
        "caseD1_1_tier0_active_no_go",
        tier0_d1.analytic_verdict == Tier0Status.COLLISION
        and tier0_d1.reason == "FORCE_BELOW_SATURATION_ACTIVE_NO_GO"
        and tier0_d1.p_sat_min == Fraction(1, 1),
        f"verdict={tier0_d1.analytic_verdict.value}, reason={tier0_d1.reason}, P_sat_min={tier0_d1.p_sat_min}",
    )

    # Scale-invariant dual-world collision witness: x=(1,2), g=1, b=0 vs x'=(3,6), g'=3, b'=0
    w_d1_a = DriftWorldState(
        stiffnesses=(Fraction(1, 1), Fraction(2, 1)),
        gain=Fraction(1, 1),
        bias=Fraction(0, 1),
    )
    w_d1_b = DriftWorldState(
        stiffnesses=(Fraction(3, 1), Fraction(6, 1)),
        gain=Fraction(3, 1),
        bias=Fraction(0, 1),
    )
    witness_d1 = DriftCollisionWitness(world_a=w_d1_a, world_b=w_d1_b)
    d1_univ_rep = verify_drift_universal_scale_collision(model_d1, witness_d1)
    record_gate(
        "caseD1_2_verify_universal_scale_collision",
        d1_univ_rep.status == CertStatus.COLLISION
        and d1_univ_rep.exact_task_gap == Fraction(2, 1),
        f"verdict={d1_univ_rep.status.value}, gap={d1_univ_rep.exact_task_gap}, reason={d1_univ_rep.reason}",
    )

    # Verify outer-t inversion on a linear-regime trajectory under p_max=9/10 never falsely separates
    p_d1_0 = DriftAction(forces=(Fraction(0), Fraction(0)))
    p_d1_1 = DriftAction(forces=(Fraction(9, 10), Fraction(9, 10)))
    hist_d1 = (
        DriftObservation(action=p_d1_0, y=model_d1.forward_exact(w_d1_a, p_d1_0)),
        DriftObservation(action=p_d1_1, y=model_d1.forward_exact(w_d1_a, p_d1_1)),
    )
    inv_d1 = sequential_drift_set_inversion(
        model_d1, hist_d1, num_t_slices=6, stats=lp_stats
    )
    record_gate(
        "caseD1_3_seq_inversion_no_false_safety",
        inv_d1.status == CertStatus.COLLISION,
        f"seq_inversion verdict={inv_d1.status.value}, k1_interval={inv_d1.k1_interval}",
    )

    # ==================================================================
    # Case D2: Dual-anchor gain tightening + outer-t sequential inversion
    # ==================================================================
    model_d2 = _build_stage2_model(p_max=Fraction(6, 1))
    y_sat_obs = Fraction(13, 5)
    y_zero_obs = Fraction(-3, 10)

    tier0_d2 = ap_t_tier0_stage2_sat_break_check(
        model_d2, y_sat=y_sat_obs, y_zero=y_zero_obs
    )
    expected_g_int = (Fraction(27, 10), Fraction(31, 10))
    record_gate(
        "caseD2_1_tier0_dual_anchor_gain_interval",
        tier0_d2.analytic_verdict == Tier0Status.NOT_APPLICABLE
        and tier0_d2.reason == "GAIN_BOUNDED_BY_DUAL_ANCHOR"
        and tier0_d2.gain_interval == expected_g_int,
        f"verdict={tier0_d2.analytic_verdict.value}, reason={tier0_d2.reason}, "
        f"gain_interval={tier0_d2.gain_interval} (width={Fraction(31,10)-Fraction(27,10)})",
    )

    # Inconsistent dual-anchor check -> INCONSISTENT
    tier0_inconsistent = ap_t_tier0_stage2_sat_break_check(
        model_d2, y_sat=Fraction(1, 1), y_zero=Fraction(1, 1)
    )
    record_gate(
        "caseD2_2_tier0_inconsistent_check",
        tier0_inconsistent.analytic_verdict == Tier0Status.INCONSISTENT,
        f"verdict={tier0_inconsistent.analytic_verdict.value}, reason={tier0_inconsistent.reason}",
    )

    # Ground-truth world consistent with y_zero=-3/10, y_sat=13/5:
    # g* = 29/10, b* = -3/10, k* = (2, 3)
    w_true = DriftWorldState(
        stiffnesses=(Fraction(2, 1), Fraction(3, 1)),
        gain=Fraction(29, 10),
        bias=Fraction(-3, 10),
    )
    p_zero = DriftAction(forces=(Fraction(0), Fraction(0)))
    p_sat = DriftAction(forces=(Fraction(6, 1), Fraction(6, 1)))
    p_lin = DriftAction(forces=(Fraction(5, 4), Fraction(0)))  # Guaranteed linear: q1 <= 1

    obs_zero = DriftObservation(action=p_zero, y=model_d2.forward_exact(w_true, p_zero))
    obs_sat = DriftObservation(action=p_sat, y=model_d2.forward_exact(w_true, p_sat))
    obs_lin = DriftObservation(action=p_lin, y=model_d2.forward_exact(w_true, p_lin))

    # Sanity check: exact noiseless anchor values match prompt y_zero=-3/10, y_sat=13/5
    assert obs_zero.y == (y_zero_obs, y_zero_obs)
    assert obs_sat.y == (y_sat_obs, y_sat_obs)

    # D2.3a: Dual-anchor only (no linear-regime press yet) -> k1 uncontracted [1, 6], COLLISION
    inv_d2_anchors_only = sequential_drift_set_inversion(
        model_d2,
        history=(obs_zero, obs_sat),
        num_t_slices=8,
        gain_hint=tier0_d2.gain_interval,
        stats=lp_stats,
    )
    anchors_width = (
        inv_d2_anchors_only.k1_interval[1] - inv_d2_anchors_only.k1_interval[0]
        if inv_d2_anchors_only.k1_interval is not None
        else None
    )
    record_gate(
        "caseD2_3_anchors_only_not_separated",
        inv_d2_anchors_only.status == CertStatus.COLLISION
        and anchors_width == Fraction(5, 1),
        f"anchors_only verdict={inv_d2_anchors_only.status.value}, "
        f"k1_interval={inv_d2_anchors_only.k1_interval}, width={anchors_width}",
    )

    # D2.3b: Dual-anchor + 1 linear-regime press p_lin=(5/4, 0) -> sharp k1 contraction & SEPARATED
    inv_d2_after_press = sequential_drift_set_inversion(
        model_d2,
        history=(obs_zero, obs_sat, obs_lin),
        num_t_slices=8,
        gain_hint=tier0_d2.gain_interval,
        stats=lp_stats,
    )
    after_width = (
        inv_d2_after_press.k1_interval[1] - inv_d2_after_press.k1_interval[0]
        if inv_d2_after_press.k1_interval is not None
        else None
    )
    record_gate(
        "caseD2_4_after_linear_press_k1_contracted_and_separated",
        inv_d2_after_press.status == CertStatus.SEPARATED
        and after_width is not None
        and after_width <= model_d2.two_tau
        and inv_d2_after_press.k1_interval is not None
        and inv_d2_after_press.k1_interval[0] <= w_true.stiffnesses[0] <= inv_d2_after_press.k1_interval[1],
        f"after_press verdict={inv_d2_after_press.status.value}, "
        f"k1_interval={[float(v) for v in inv_d2_after_press.k1_interval] if inv_d2_after_press.k1_interval else None}, "
        f"width={float(after_width) if after_width is not None else None:.6f} <= 1.0, "
        f"beta_pruned={inv_d2_after_press.t_slices_beta_pruned}/{inv_d2_after_press.t_slices_total}",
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
            "tier0": "pure_stdlib_fractions.Fraction (AP-T-03 Stage 2)",
            "inversion": "LESSON-AP-02 outer-t splitting + exact beta coupling",
        },
        lp_calls=lp_stats.lp_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "caseD1_model": model_d1.to_dict(),
            "caseD1_witness": witness_d1.to_dict(),
            "caseD2_model": model_d2.to_dict(),
            "caseD2_true_world": w_true.to_dict(),
            "caseD2_observations": [obs_zero.to_dict(), obs_sat.to_dict(), obs_lin.to_dict()],
        },
        results={
            "caseD1": {
                "tier0": tier0_d1.to_dict(),
                "universal_scale_collision": d1_univ_rep.to_dict(),
                "seq_inversion_linear_traj": inv_d1.to_dict(),
            },
            "caseD2": {
                "tier0_dual_anchor": tier0_d2.to_dict(),
                "tier0_inconsistent_check": tier0_inconsistent.to_dict(),
                "seq_inversion_anchors_only": inv_d2_anchors_only.to_dict(),
                "seq_inversion_after_linear_press": inv_d2_after_press.to_dict(),
                "contraction_ratio": (
                    float(after_width / anchors_width)
                    if (after_width is not None and anchors_width is not None and anchors_width > 0)
                    else None
                ),
            },
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "models" / "drift_array.py",
        PROJECT_ROOT / "src" / "models" / "operators.py",
        PROJECT_ROOT / "src" / "models" / "taxel2_press.py",
        PROJECT_ROOT / "src" / "verify" / "certificates.py",
        PROJECT_ROOT / "src" / "verify" / "integrity.py",
        PROJECT_ROOT / "src" / "solvers" / "set_inversion.py",
        PROJECT_ROOT / "src" / "solvers" / "ceg_explorer.py",
        PROJECT_ROOT / "src" / "solvers" / "tier0_interface.py",
        PROJECT_ROOT / "src" / "solvers" / "seq_drift_inversion.py",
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
