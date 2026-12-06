"""Stage 7 Experiment 13: High-Dimensional Sparse Scaling (N=8, 16, 32) & Soft Saturation.

Part 1 (High-Dimensional Banded Sparse Coupling Stress Test: N = 8, 16, 32):
    Tests ``ceg_reparam_milp`` + ``reparam_drift_set_inversion`` on local banded
    nearest-neighbor arrays (bandwidth w = 1, tridiagonal row-stochastic K with
    off-diagonal c = 1/8), recording solver calls, elapsed time, k1_width,
    true-stiffness coverage, and UNRESOLVED rate across N in {8, 16, 32}.
    Includes both localized probing and multi-taxel sweep probing to honestly
    document scaling boundaries.

Part 2 (Native Smooth Soft Saturation ``soft_rational`` Survival Test):
    Tests phi_S(z) = S * z / (S + z) (no hard clipping corner) using exact
    Fraction piecewise-linear tangent+secant outer envelopes:
    - Low-force linear-like regime (p_max = 1/5): remains COLLISION (scale ambiguity).
    - Active variable-load pressing (p_0=(6,0) into curved shoulder + p_1=(1,0)):
      sharply contracts unknown (g, k_1) and achieves exact Fraction-verified SEPARATED.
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
    run_exploration_strategy,
)
from src.solvers.soft_sat_inversion import (
    forward_soft_rational_exact,
    solve_soft_rational_outer_envelope,
)
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp13_high_dim_and_soft_sat"
SEED = 20260413


def _audit_verify_isolation(project_root: Path) -> tuple[bool, str]:
    verify_dir = project_root / "src" / "verify"
    forbidden = {"numpy", "scipy", "skfem", "cvxpy", "pulp", "ortools", "gurobipy", "src.solvers"}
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


def _build_banded_w1_coupling(n: int, c: Fraction = Fraction(1, 8)) -> tuple[tuple[Fraction, ...], ...]:
    """Row-stochastic tridiagonal coupling matrix with bandwidth w = 1."""
    rows: list[tuple[Fraction, ...]] = []
    for i in range(n):
        row = [Fraction(0)] * n
        off_sum = Fraction(0)
        if i > 0:
            row[i - 1] = c
            off_sum += c
        if i + 1 < n:
            row[i + 1] = c
            off_sum += c
        row[i] = Fraction(1) - off_sum
        rows.append(tuple(row))
    return tuple(rows)


def _run_high_dim_scaling() -> tuple[list[dict[str, object]], bool]:
    dims = (8, 16, 32)
    records: list[dict[str, object]] = []
    all_ok = True

    for n in dims:
        k_mat = _build_banded_w1_coupling(n, c=Fraction(1, 8))
        model = DriftArrayModel(
            coupling_matrix=k_mat,
            k_min=Fraction(1), k_max=Fraction(6),
            g_min=Fraction(1), g_max=Fraction(3),
            bias_bound=Fraction(2), s_max=Fraction(1),
            delta_noise=Fraction(1, 50), two_tau=Fraction(1),
            p_max=Fraction(6), task_metric="k1_abs",
        )

        # True world with heterogeneous stiffnesses across all N taxels
        rng_w = random.Random(SEED + n)
        ks_true = (Fraction(2, 1),) + tuple(
            Fraction(rng_w.randint(15, 55), 10) for _ in range(n - 1)
        )
        w_true = DriftWorldState(ks_true, gain=Fraction(2, 1), bias=Fraction(3, 2))

        # Sparse localized + multi-taxel action pool (no zero-force anchor)
        z = Fraction(0)
        actions: list[DriftAction] = []
        for idx in (0, 1, n // 2, n - 1):
            for f_val in (Fraction(6), Fraction(1)):
                vec = [z] * n
                vec[idx] = f_val
                act = DriftAction(tuple(vec))
                if act not in actions:
                    actions.append(act)

        rng_n = random.Random(SEED + 100 * n)
        noise_map = {
            a: tuple(Fraction(rng_n.randint(-4, 4), 200) for _ in range(n))
            for a in actions
        }

        def make_oracle(m=model, w=w_true, nm=noise_map):
            def oracle(act: DriftAction) -> DriftObservation:
                yc = m.forward_exact(w, act)
                e = nm[act]
                return DriftObservation(act, tuple(a + b for a, b in zip(yc, e)))
            return oracle

        res = run_exploration_strategy(
            strategy="ceg_reparam_milp",
            model=model,
            oracle=make_oracle(),
            candidate_actions=actions,
            true_k1=float(w_true.stiffnesses[0]),
            max_steps=4,
            seed=SEED + n,
        )

        if not res.covers_true_k1 or res.final_status != CertStatus.SEPARATED:
            all_ok = False

        records.append({
            "N": n,
            "num_vars_qgb": n + 2,
            "status": res.final_status.value,
            "covers_true_k1": res.covers_true_k1,
            "steps_taken": res.steps_taken,
            "k1_width": round(res.k1_width_float, 5) if res.k1_width_float is not None else None,
            "solver_calls": res.solver_calls,
            "elapsed_seconds": round(res.elapsed_seconds, 5),
            "unresolved": res.final_status == CertStatus.UNRESOLVED,
        })

    return (records, all_ok)


def _run_soft_rational_test() -> tuple[dict[str, object], bool]:
    model = DriftArrayModel(
        coupling_matrix=((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))),
        k_min=Fraction(1), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1),
        delta_noise=Fraction(1, 100), two_tau=Fraction(1),
        p_max=Fraction(6), task_metric="k1_abs",
    )
    w_true = DriftWorldState((Fraction(2), Fraction(5)), Fraction(2), Fraction(3, 2))
    lp_stats = LPStats()

    # Regime A: Low-force near-linear Active No-Go (p_max = 1/5)
    p_low0 = DriftAction((Fraction(1, 5), Fraction(0)))
    p_low1 = DriftAction((Fraction(0), Fraction(1, 5)))
    h_low = (
        DriftObservation(p_low0, forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_low0.forces)),
        DriftObservation(p_low1, forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_low1.forces)),
    )
    res_low = solve_soft_rational_outer_envelope(model, h_low, num_t_slices=6, num_z_pieces=1, stats=lp_stats)

    # Regime B: Variable-load pressing (p_0=(6,0) into curved shoulder + p_1=(1,0))
    p_hi = DriftAction((Fraction(6), Fraction(0)))
    p_lo = DriftAction((Fraction(1), Fraction(0)))
    rng = random.Random(SEED + 777)
    y_hi = tuple(
        v + Fraction(rng.randint(-2, 2), 200)
        for v in forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_hi.forces)
    )
    y_lo = tuple(
        v + Fraction(rng.randint(-2, 2), 200)
        for v in forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_lo.forces)
    )
    h_active = (DriftObservation(p_hi, y_hi), DriftObservation(p_lo, y_lo))
    res_active = solve_soft_rational_outer_envelope(model, h_active, num_t_slices=16, num_z_pieces=5, num_tangents=4, stats=lp_stats)

    active_covers = (
        res_active.k1_interval is not None
        and res_active.k1_interval[0] <= w_true.stiffnesses[0] <= res_active.k1_interval[1]
    )
    ok = (
        res_low.status == CertStatus.COLLISION
        and res_active.status == CertStatus.SEPARATED
        and active_covers
        and (res_active.k1_width_float or 5.0) < 0.5 * (res_low.k1_width_float or 5.0)
    )
    return ({"low_force_regime": res_low.to_dict(), "variable_load_regime": res_active.to_dict()}, ok)


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    hd_records, hd_ok = _run_high_dim_scaling()
    summary_str = "; ".join(
        f"N={r['N']}: {r['status']} w={r['k1_width']} calls={r['solver_calls']} t={r['elapsed_seconds']}s"
        for r in hd_records
    )
    record_gate("high_dim_N8_N16_N32_sparse_scaling", hd_ok, summary_str)

    soft_res, soft_ok = _run_soft_rational_test()
    record_gate(
        "soft_rational_survival_verified",
        soft_ok,
        f"low-force={soft_res['low_force_regime']['status']} (w={soft_res['low_force_regime']['k1_width_float']}) vs "
        f"variable-load={soft_res['variable_load_regime']['status']} (w={soft_res['variable_load_regime']['k1_width_float']})",
    )

    elapsed = time.perf_counter() - t0
    total_calls = (
        sum(int(r["solver_calls"]) for r in hd_records)
        + int(soft_res["low_force_regime"]["lp_calls"])
        + int(soft_res["variable_load_regime"]["lp_calls"])
    )
    all_passed = all(bool(g["passed"]) for g in gate_checks)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_passed else "FAIL",
        seed=SEED,
        solver_versions={
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "high_dim_solver": "ceg_reparam_milp (w=1 banded sparse coupling)",
            "soft_sat_solver": "soft_sat_inversion (exact Fraction tangent+secant outer envelope)",
            "verifier": "pure_stdlib_fractions.Fraction",
        },
        lp_calls=total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={"dims": [8, 16, 32], "bandwidth": 1, "c": "1/8", "soft_sat_mode": "soft_rational"},
        results={"high_dim_scaling": hd_records, "soft_rational_test": soft_res},
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)
    tracked = [
        PROJECT_ROOT / "src" / "solvers" / "soft_sat_inversion.py",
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
    print(f"[{receipt.exp_id}] GATE={receipt.gate_status} | calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s")
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
