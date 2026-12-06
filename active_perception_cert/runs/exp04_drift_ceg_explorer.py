"""Stage 2.5 Numerical Probe & Drift CEG-Explorer Benchmark: ``exp04_drift_ceg_explorer``.

Unified parameters:
    N = 2, K = [[3/4, 1/4], [1/4, 3/4]] (c = 1/4), k in [1, 6]^2, g in [1, 3],
    B = 2, S = 1, tau = 1/2 (2*tau = 1), F in [1, 6], alpha in [0, 1].
    Note: F_min = 1 > 0 (no zero-force anchor) and B = 2 > (S/2)*(g_max - g_min) = 1.

Probes:
- Probe 1 (Noiseless delta = 0, 2-step coupled-attenuator break-in):
    * True world: k* = (2, 5), g* = 2, b* = 3/2.
    * Actions: u_0 = (6, 1) -> p_0 = (6, 0) (ch1 saturated, ch2 coupled linear 3/4 < 1),
               u_1 = (1, 1) -> p_1 = (1, 0) (ch1 linear 3/8 < 1).
    * Verifies outer-t sequential inversion contracts k_1 precisely to 2 and certifies
      SEPARATED in exact Fraction arithmetic (empirically refuting "B > 1 => Active No-Go").

- Probe 2 (Noisy delta = 1/50, closed-loop CEG-Explorer from empty history):
    * Runs ``run_ceg_drift_explorer`` with deterministic rational bounded noise
      e_t in [-1/50, 1/50]^2, recording action sequence, total steps T, per-step
      k_1 contraction trajectory, LP calls, and elapsed time.
"""

from __future__ import annotations

import ast
import random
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
    build_2taxel_force_alpha_grid,
    run_ceg_drift_explorer,
    sequential_drift_set_inversion,
)
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp04_drift_ceg_explorer"
SEED = 20260404


def _audit_verify_isolation(project_root: Path) -> tuple[bool, str]:
    verify_dir = project_root / "src" / "verify"
    forbidden = {"numpy", "scipy", "cvxpy", "pulp", "ortools", "gurobipy", "src.solvers"}
    violations: list[str] = []
    for py_file in sorted(verify_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden or alias.name in forbidden:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".")[0] in forbidden or mod in forbidden:
                    violations.append(f"{py_file.name}: from {mod} import ...")
    if violations:
        return (False, f"Verify isolation violated: {violations}")
    return (True, "AST audit confirmed src/verify imports pure stdlib + src.models only")


def _build_probe_model(delta_noise: Fraction) -> DriftArrayModel:
    return DriftArrayModel(
        coupling_matrix=(
            (Fraction(3, 4), Fraction(1, 4)),
            (Fraction(1, 4), Fraction(3, 4)),
        ),
        k_min=Fraction(1, 1),
        k_max=Fraction(6, 1),
        g_min=Fraction(1, 1),
        g_max=Fraction(3, 1),
        bias_bound=Fraction(2, 1),
        s_max=Fraction(1, 1),
        delta_noise=delta_noise,
        two_tau=Fraction(1, 1),  # tau = 1/2 -> 2*tau = 1
        p_max=Fraction(6, 1),
        task_metric="k1_abs",
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    lp_stats = LPStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    w_true = DriftWorldState(
        stiffnesses=(Fraction(2, 1), Fraction(5, 1)),
        gain=Fraction(2, 1),
        bias=Fraction(3, 2),
    )

    # ==================================================================
    # Probe 1: Noiseless (delta = 0) 2-step coupled-attenuator break-in
    # ==================================================================
    t_p1 = time.perf_counter()
    model_p1 = _build_probe_model(delta_noise=Fraction(0))
    u0 = DriftAction(forces=(Fraction(6, 1), Fraction(0)))  # (F=6, alpha=1)
    u1 = DriftAction(forces=(Fraction(1, 1), Fraction(0)))  # (F=1, alpha=1)

    q0_true = model_p1.pre_saturation_exact(w_true.stiffnesses, u0)
    q1_true = model_p1.pre_saturation_exact(w_true.stiffnesses, u1)
    obs0 = DriftObservation(action=u0, y=model_p1.forward_exact(w_true, u0))
    obs1 = DriftObservation(action=u1, y=model_p1.forward_exact(w_true, u1))

    # Step 0 alone (1 step)
    p1_step0 = sequential_drift_set_inversion(
        model_p1, history=(obs0,), num_t_slices=8, stats=lp_stats
    )
    # Step 0 + Step 1 (2 steps)
    p1_step1 = sequential_drift_set_inversion(
        model_p1, history=(obs0, obs1), num_t_slices=8, stats=lp_stats
    )
    elapsed_p1 = time.perf_counter() - t_p1

    p1_k1_int = p1_step1.k1_interval
    p1_width = (p1_k1_int[1] - p1_k1_int[0]) if p1_k1_int is not None else None
    record_gate(
        "probe1_regime_check",
        q0_true == (Fraction(9, 4), Fraction(3, 4))
        and q1_true == (Fraction(3, 8), Fraction(1, 8)),
        f"q0={q0_true} (ch1 saturated, ch2=3/4<1), q1={q1_true} (ch1=3/8<1)",
    )
    record_gate(
        "probe1_2step_exact_break_in_separated",
        p1_step1.status == CertStatus.SEPARATED
        and p1_k1_int is not None
        and p1_k1_int[0] <= Fraction(2, 1) <= p1_k1_int[1]
        and p1_width is not None
        and p1_width <= Fraction(1, 100),  # exact contraction to k1 = 2
        f"status={p1_step1.status.value}, k1_interval={p1_k1_int}, "
        f"width={p1_width}, step0_status={p1_step0.status.value}",
    )

    # ==================================================================
    # Probe 2: Noisy (delta = 1/50) closed-loop CEG-Explorer auto-planning
    # ==================================================================
    t_p2 = time.perf_counter()
    model_p2 = _build_probe_model(delta_noise=Fraction(1, 50))
    rng = random.Random(SEED)
    noise_log: list[dict[str, object]] = []

    def noisy_oracle(act: DriftAction) -> DriftObservation:
        y_clean = model_p2.forward_exact(w_true, act)
        # Deterministic exact rational noise in [-1/50, 1/50] (multiples of 1/200 in [-4, 4])
        e = tuple(Fraction(rng.randint(-4, 4), 200) for _ in range(model_p2.dim))
        y_noisy = tuple(yc + ec for yc, ec in zip(y_clean, e))
        noise_log.append(
            {
                "action": act.to_dict(),
                "noise": [str(ec) for ec in e],
                "y_clean": [str(yc) for yc in y_clean],
                "y_noisy": [str(yn) for yn in y_noisy],
            }
        )
        return DriftObservation(action=act, y=y_noisy)

    action_grid = build_2taxel_force_alpha_grid(
        f_min=Fraction(1, 1),
        f_max=Fraction(6, 1),
        num_forces=6,   # F in {1, 2, 3, 4, 5, 6}
        num_alphas=5,   # alpha in {0, 1/4, 1/2, 3/4, 1}
    )

    ceg_p2 = run_ceg_drift_explorer(
        model=model_p2,
        oracle=noisy_oracle,
        candidate_actions=action_grid,
        initial_history=(),
        max_steps=6,
        num_t_slices=8,
        stats=lp_stats,
    )
    elapsed_p2 = time.perf_counter() - t_p2

    p2_k1_int = ceg_p2.final_result.k1_interval
    p2_width = (p2_k1_int[1] - p2_k1_int[0]) if p2_k1_int is not None else None
    record_gate(
        "probe2_ceg_auto_separated_and_sound",
        ceg_p2.status == CertStatus.SEPARATED
        and p2_k1_int is not None
        and p2_k1_int[0] <= w_true.stiffnesses[0] <= p2_k1_int[1]
        and p2_width is not None
        and p2_width <= model_p2.two_tau,
        f"status={ceg_p2.status.value}, T={ceg_p2.num_actions}, "
        f"k1_interval={[round(float(v), 6) for v in p2_k1_int] if p2_k1_int else None}, "
        f"width={float(p2_width) if p2_width is not None else None:.6f} <= 1.0, "
        f"LP_calls={ceg_p2.total_lp_calls}",
    )

    elapsed_total = time.perf_counter() - t0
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
            "inversion": "LESSON-AP-02 outer-t splitting + exact beta coupling",
            "planner": "Stage 2.5 CEG-Drift-Explorer",
        },
        lp_calls=lp_stats.lp_calls,
        elapsed_seconds=elapsed_total,
        gate_checks=gate_checks,
        inputs={
            "unified_physics": {
                "dim": 2,
                "c": "1/4",
                "k_bounds": ["1", "6"],
                "g_bounds": ["1", "3"],
                "B": "2",
                "S": "1",
                "tau": "1/2",
                "two_tau": "1",
                "F_bounds": ["1", "6"],
                "alpha_bounds": ["0", "1"],
            },
            "true_world": w_true.to_dict(),
            "probe1_actions": [u0.to_dict(), u1.to_dict()],
            "probe2_delta_noise": "1/50",
            "probe2_grid_size": len(action_grid),
        },
        results={
            "probe1_noiseless_2step": {
                "elapsed_seconds": round(elapsed_p1, 6),
                "q0_true": [str(v) for v in q0_true],
                "q1_true": [str(v) for v in q1_true],
                "obs0": obs0.to_dict(),
                "obs1": obs1.to_dict(),
                "after_step0": p1_step0.to_dict(),
                "after_step1": p1_step1.to_dict(),
            },
            "probe2_noisy_ceg_explorer": {
                "elapsed_seconds": round(elapsed_p2, 6),
                "noise_log": noise_log,
                "ceg_result": ceg_p2.to_dict(),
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
        PROJECT_ROOT / "src" / "solvers" / "ceg_drift_explorer.py",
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
