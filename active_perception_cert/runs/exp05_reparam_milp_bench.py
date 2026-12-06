"""Stage 2.6 A/B Attribution Benchmark: ``exp05_reparam_milp_bench``.

Compares:
- Baseline (A): ``sequential_drift_set_inversion`` (LESSON-AP-02 outer-t splitting, 8 slices)
- Candidate (B): ``reparam_drift_set_inversion`` (q_i = g / k_i piecewise-linear MILP
  + exact Fraction Neumaier-Shcherbina mode dual verification, zero outer t-grid)

Under identical action histories, noise boxes, and pure-stdlib Fraction verification
across:
1. ``exp03_D2`` (N=2, dual-anchor + linear press, delta=1/10)
2. ``exp04_probe1`` (N=2, coupled-attenuator 2-step break-in, delta=0)
3. ``exp04_probe2`` (N=2, noisy 2-step break-in, delta=1/50)
4. ``N4_dual_anchor`` (N=4 coupled array, dual-anchor + linear press, delta=1/25)
5. ``N4_coupled_attenuator`` (N=4 coupled array, no zero-force anchor, 2-step break-in, delta=1/50)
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
    ReparamSolverStats,
    reparam_drift_set_inversion,
    sequential_drift_set_inversion,
)
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp05_reparam_milp_bench"
SEED = 20260405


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


def _build_n4_tridiag_coupling() -> tuple[tuple[Fraction, ...], ...]:
    """Row-stochastic 4x4 1D-chain coupling kernel (c=1/5 per neighbor)."""
    z = Fraction(0)
    c = Fraction(1, 5)
    return (
        (Fraction(4, 5), c, z, z),
        (c, Fraction(3, 5), c, z),
        (z, c, Fraction(3, 5), c),
        (z, z, c, Fraction(4, 5)),
    )


def _build_cases() -> list[tuple[str, DriftArrayModel, DriftWorldState, tuple[DriftObservation, ...]]]:
    cases: list[tuple[str, DriftArrayModel, DriftWorldState, tuple[DriftObservation, ...]]] = []

    # Case 1: exp03 D2 (N=2, dual-anchor + linear press, delta=1/10)
    m_d2 = DriftArrayModel(
        coupling_matrix=((Fraction(4, 5), Fraction(1, 5)), (Fraction(1, 5), Fraction(4, 5))),
        k_min=Fraction(1), k_max=Fraction(6), g_min=Fraction(1), g_max=Fraction(4),
        bias_bound=Fraction(2), s_max=Fraction(1), delta_noise=Fraction(1, 10),
        two_tau=Fraction(1), p_max=Fraction(6), task_metric="k1_abs",
    )
    w_d2 = DriftWorldState((Fraction(2), Fraction(3)), Fraction(29, 10), Fraction(-3, 10))
    h_d2 = tuple(
        DriftObservation(a, m_d2.forward_exact(w_d2, a))
        for a in (
            DriftAction((Fraction(0), Fraction(0))),
            DriftAction((Fraction(6), Fraction(6))),
            DriftAction((Fraction(5, 4), Fraction(0))),
        )
    )
    cases.append(("exp03_D2_N2", m_d2, w_d2, h_d2))

    # Case 2: exp04 Probe 1 (N=2, noiseless 2-step coupled attenuator, delta=0)
    m_p1 = DriftArrayModel(
        coupling_matrix=((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))),
        k_min=Fraction(1), k_max=Fraction(6), g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1), delta_noise=Fraction(0),
        two_tau=Fraction(1), p_max=Fraction(6), task_metric="k1_abs",
    )
    w_p1 = DriftWorldState((Fraction(2), Fraction(5)), Fraction(2), Fraction(3, 2))
    h_p1 = tuple(
        DriftObservation(a, m_p1.forward_exact(w_p1, a))
        for a in (
            DriftAction((Fraction(6), Fraction(0))),
            DriftAction((Fraction(1), Fraction(0))),
        )
    )
    cases.append(("exp04_probe1_N2_noiseless", m_p1, w_p1, h_p1))

    # Case 3: exp04 Probe 2 trajectory (N=2, noisy 2-step, delta=1/50)
    m_p2 = DriftArrayModel(
        coupling_matrix=((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))),
        k_min=Fraction(1), k_max=Fraction(6), g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1), delta_noise=Fraction(1, 50),
        two_tau=Fraction(1), p_max=Fraction(6), task_metric="k1_abs",
    )
    h_p2 = (
        DriftObservation(DriftAction((Fraction(0), Fraction(4))), (Fraction(383, 200), Fraction(269, 100))),
        DriftObservation(DriftAction((Fraction(4), Fraction(0))), (Fraction(699, 200), Fraction(251, 100))),
    )
    cases.append(("exp04_probe2_N2_noisy", m_p2, w_p1, h_p2))

    # Case 4: N=4 coupled array, dual-anchor + linear press, delta=1/25
    k4 = _build_n4_tridiag_coupling()
    m_n4_a = DriftArrayModel(
        coupling_matrix=k4,
        k_min=Fraction(1), k_max=Fraction(6), g_min=Fraction(1), g_max=Fraction(4),
        bias_bound=Fraction(2), s_max=Fraction(1), delta_noise=Fraction(1, 25),
        two_tau=Fraction(1), p_max=Fraction(6), task_metric="k1_abs",
    )
    w_n4_a = DriftWorldState(
        (Fraction(2), Fraction(4), Fraction(3), Fraction(5)),
        Fraction(5, 2),
        Fraction(1, 1),
    )
    h_n4_a = tuple(
        DriftObservation(a, m_n4_a.forward_exact(w_n4_a, a))
        for a in (
            DriftAction((Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
            DriftAction((Fraction(6), Fraction(6), Fraction(6), Fraction(6))),
            DriftAction((Fraction(5, 4), Fraction(0), Fraction(0), Fraction(0))),
        )
    )
    cases.append(("N4_dual_anchor_delta_004", m_n4_a, w_n4_a, h_n4_a))

    # Case 5: N=4 coupled array, NO zero-force anchor, 2-step coupled attenuator, delta=1/50
    m_n4_b = DriftArrayModel(
        coupling_matrix=k4,
        k_min=Fraction(1), k_max=Fraction(6), g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1), delta_noise=Fraction(1, 50),
        two_tau=Fraction(1), p_max=Fraction(6), task_metric="k1_abs",
    )
    w_n4_b = DriftWorldState(
        (Fraction(2), Fraction(5), Fraction(3), Fraction(4)),
        Fraction(2),
        Fraction(3, 2),
    )
    h_n4_b = tuple(
        DriftObservation(a, m_n4_b.forward_exact(w_n4_b, a))
        for a in (
            DriftAction((Fraction(6), Fraction(0), Fraction(0), Fraction(0))),
            DriftAction((Fraction(1), Fraction(0), Fraction(0), Fraction(0))),
        )
    )
    cases.append(("N4_coupled_attenuator_delta_002", m_n4_b, w_n4_b, h_n4_b))

    return cases


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    cases = _build_cases()
    ab_results: list[dict[str, object]] = []

    tot_a_time = 0.0
    tot_b_time = 0.0
    tot_a_calls = 0
    tot_b_calls = 0
    a_unresolved = 0
    b_unresolved = 0

    for name, model, w_true, history in cases:
        # Baseline A: Outer-t splitting (8 slices)
        lp_a = LPStats()
        ta0 = time.perf_counter()
        res_a = sequential_drift_set_inversion(model, history, num_t_slices=8, stats=lp_a)
        ta = time.perf_counter() - ta0

        # Candidate B: q_i = g / k_i reparameterized MILP + exact Fraction mode dual verification
        st_b = ReparamSolverStats()
        tb0 = time.perf_counter()
        res_b = reparam_drift_set_inversion(model, history, stats=st_b)
        tb = time.perf_counter() - tb0

        tot_a_time += ta
        tot_b_time += tb
        tot_a_calls += res_a.lp_calls
        tot_b_calls += res_b.total_solver_calls
        if res_a.status == CertStatus.UNRESOLVED:
            a_unresolved += 1
        if res_b.status == CertStatus.UNRESOLVED:
            b_unresolved += 1

        k1_true = w_true.stiffnesses[0]
        a_sound = (
            res_a.k1_interval is not None
            and res_a.k1_interval[0] <= k1_true <= res_a.k1_interval[1]
        )
        b_sound = (
            res_b.k1_interval is not None
            and res_b.k1_interval[0] <= k1_true <= res_b.k1_interval[1]
        )
        w_a = float(res_a.k1_interval[1] - res_a.k1_interval[0]) if res_a.k1_interval else None
        w_b = float(res_b.k1_interval[1] - res_b.k1_interval[0]) if res_b.k1_interval else None

        record_gate(
            f"case_{name}_sound_and_separated",
            a_sound and b_sound and res_b.status == CertStatus.SEPARATED,
            f"A(outer-t): {res_a.status.value} w={w_a:.5f} calls={res_a.lp_calls} t={ta*1000:.2f}ms | "
            f"B(reparam): {res_b.status.value} w={w_b:.5f} calls={res_b.total_solver_calls} "
            f"(milp={res_b.milp_calls}, lp={res_b.lp_calls}) t={tb*1000:.2f}ms",
        )

        ab_results.append(
            {
                "case_name": name,
                "dim": model.dim,
                "true_k1": str(k1_true),
                "baseline_outer_t": {
                    "status": res_a.status.value,
                    "k1_width_float": w_a,
                    "k1_interval": [str(v) for v in res_a.k1_interval] if res_a.k1_interval else None,
                    "lp_calls": res_a.lp_calls,
                    "elapsed_seconds": round(ta, 6),
                },
                "candidate_reparam_milp": {
                    "status": res_b.status.value,
                    "k1_width_float": w_b,
                    "k1_interval": [str(v) for v in res_b.k1_interval] if res_b.k1_interval else None,
                    "milp_calls": res_b.milp_calls,
                    "lp_calls": res_b.lp_calls,
                    "total_solver_calls": res_b.total_solver_calls,
                    "num_binary_vars": res_b.num_binary_vars,
                    "num_sat_modes": res_b.num_sat_modes,
                    "elapsed_seconds": round(tb, 6),
                },
                "speedup_time": round(ta / tb, 3) if tb > 0 else None,
                "call_reduction_ratio": round(res_a.lp_calls / res_b.total_solver_calls, 3)
                if res_b.total_solver_calls > 0
                else None,
            }
        )

    overall_speedup = tot_a_time / tot_b_time if tot_b_time > 0 else 0.0
    overall_call_ratio = tot_a_calls / tot_b_calls if tot_b_calls > 0 else 0.0

    # Utility Gate (Governance Principle #3): B must show quantifiable gain over A
    record_gate(
        "utility_gate_reparam_beats_baseline",
        overall_call_ratio > 1.5 and b_unresolved == 0,
        f"Total calls A={tot_a_calls} vs B={tot_b_calls} ({overall_call_ratio:.2f}x fewer calls), "
        f"Total time A={tot_a_time*1000:.2f}ms vs B={tot_b_time*1000:.2f}ms ({overall_speedup:.2f}x speedup), "
        f"UNRESOLVED rate A={a_unresolved}/{len(cases)}, B={b_unresolved}/{len(cases)}",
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
            "baseline_A": "seq_drift_inversion (outer-t splitting, 8 slices)",
            "candidate_B": "reparam_drift_inversion (q=g/k Dinkelbach MILP + exact Fraction mode duals)",
            "verifier": "pure_stdlib_fractions.Fraction",
        },
        lp_calls=tot_a_calls + tot_b_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={"num_cases": len(cases), "case_names": [c[0] for c in cases]},
        results={
            "ab_comparison": ab_results,
            "aggregate": {
                "baseline_total_calls": tot_a_calls,
                "candidate_total_calls": tot_b_calls,
                "call_reduction_factor": round(overall_call_ratio, 3),
                "baseline_total_seconds": round(tot_a_time, 6),
                "candidate_total_seconds": round(tot_b_time, 6),
                "time_speedup_factor": round(overall_speedup, 3),
                "baseline_unresolved_rate": a_unresolved / len(cases),
                "candidate_unresolved_rate": b_unresolved / len(cases),
            },
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "verify" / "certificates.py",
        PROJECT_ROOT / "src" / "solvers" / "reparam_drift_inversion.py",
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
        f"total_calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s"
    )
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
