"""AP-v3.0 P0 Mathematical Counterexample Regressions (Pure Fraction).

1. AP-T-07 Correction: S=1, g in [1,3], delta=1/4, B=1 -> B_crit = 3/4 (not 5/4);
   at y=2, g=1 and g=3 are both feasible, giving zero contraction of [1, 3].
2. AP-T-02 Noise Overflow: c=0, S=1, k in [1,5], delta=1/20, tau=1/2, F0=5, p1=(3/8, 0).
   x=(8/5, 1) and x'=(53/20, 1) have |k1-k1'|=21/20 > 1 and |y-y'| <= 1/10 = 2*delta
   across both steps (AMBIGUOUS_NOW), proving plateau-only F1_low is not globally safe.
3. AP-T-11 Uncoupled 2-Step Full-Rank Counterexample: k in [2/5,4], g in [1,2], B=1, S=1,
   p_min=1/5, c=0, p0=(4, 1/5), p1=(3/10, 3/10). Mode is fixed (S, L, L, L) across the
   entire prior and (q1, q2, g, b) is uniquely solvable (det != 0, POSTERIOR_CERTIFIED).
"""

from __future__ import annotations

import ast
import sys
import time
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy

from src.models import DriftAction, DriftObservation
from src.v3 import (
    UnknownSModelSpec,
    UnknownSWorldState,
    V3CertStatus,
    V3SolverStats,
    enumerate_unknown_s_sat_modes,
    exact_det_4x4,
    solve_unknown_s_inversion,
    to_v2_status,
    verify_unknown_s_collision_witness,
)
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_reg_p0_counterexamples"
SEED = 20260414


def _audit_v3_verifier_isolation(project_root: Path) -> tuple[bool, str]:
    forbidden = {"numpy", "scipy", "skfem", "cvxpy", "pulp", "ortools", "gurobipy", "src.solvers"}
    v3_ver = project_root / "src" / "v3" / "v3_verifier.py"
    sem = project_root / "src" / "v3" / "semantics.py"
    violations: list[str] = []
    for pf in (v3_ver, sem):
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.split(".")[0] in forbidden or al.name in forbidden:
                        violations.append(f"{pf.name}: import {al.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".")[0] in forbidden or mod in forbidden:
                    violations.append(f"{pf.name}: from {mod} import ...")
    if violations:
        return (False, f"Isolation violated: {violations}")
    return (True, "AST audit confirmed src/v3/v3_verifier.py & semantics.py are pure stdlib")


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = V3SolverStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_v3_verifier_isolation(PROJECT_ROOT)
    record_gate("v3_verifier_isolation", iso_ok, iso_msg)

    # ------------------------------------------------------------------
    # 1. AP-T-07 Correction: B_crit = S*(g_max - g_min)/2 - delta = 3/4
    # ------------------------------------------------------------------
    s_val = Fraction(1)
    g_min, g_max = Fraction(1), Fraction(3)
    delta_t7 = Fraction(1, 4)
    b_bound_t7 = Fraction(1)
    b_crit_new = (s_val * (g_max - g_min)) / Fraction(2) - delta_t7  # 1 - 1/4 = 3/4
    b_crit_old = (s_val * (g_max - g_min)) / Fraction(2) + delta_t7  # 5/4 (erroneous)

    # Check y = 2: g=1 -> b = 2 - 1 = 1 in [-1, 1]; g=3 -> b = 2 - 3 = -1 in [-1, 1]
    y_t7 = Fraction(2)
    b_for_gmin = y_t7 - g_min * s_val
    b_for_gmax = y_t7 - g_max * s_val
    both_feasible = (-b_bound_t7 <= b_for_gmin <= b_bound_t7) and (-b_bound_t7 <= b_for_gmax <= b_bound_t7)
    record_gate(
        "p0_1_apt07_bcrit_3_over_4_zero_contraction",
        b_crit_new == Fraction(3, 4) and b_bound_t7 > b_crit_new and both_feasible,
        f"B_crit_new={b_crit_new} (old={b_crit_old}), B={b_bound_t7} > B_crit_new; "
        f"at y=2, (g=1, b={b_for_gmin}) and (g=3, b={b_for_gmax}) both valid -> [1,3] zero contraction",
    )

    # ------------------------------------------------------------------
    # 2. AP-T-02 Noise Overflow: c=0, S=1, k in [1,5], delta=1/20, F0=5, p1=(3/8, 0)
    # ------------------------------------------------------------------
    m_t2 = UnknownSModelSpec(
        coupling_matrix=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        k_min=Fraction(1), k_max=Fraction(5),
        g_min=Fraction(1), g_max=Fraction(1),
        s_min=Fraction(1), s_max=Fraction(1),
        bias_bound=Fraction(0), delta_noise=Fraction(1, 20),
        two_tau=Fraction(1), p_max=Fraction(5), p_min=Fraction(0), sat_mode="hard",
    )
    u0_t2 = DriftAction((Fraction(5, 2), Fraction(5, 2)))  # F0=5 symmetric press
    p1_t2 = DriftAction((Fraction(3, 8), Fraction(0)))
    wa_t2 = UnknownSWorldState((Fraction(8, 5), Fraction(1)), Fraction(1), Fraction(1), Fraction(0))
    wb_t2 = UnknownSWorldState((Fraction(53, 20), Fraction(1)), Fraction(1), Fraction(1), Fraction(0))

    rep_t2 = verify_unknown_s_collision_witness(m_t2, (), (u0_t2, p1_t2), wa_t2, wb_t2)
    ya_1 = m_t2.forward_exact(wa_t2, p1_t2)
    yb_1 = m_t2.forward_exact(wb_t2, p1_t2)
    # Notice k_sat = 5/2; x' = 53/20 = 2.65 > 2.5 lies outside [1, k_sat] (noise overflow!)
    record_gate(
        "p0_2_apt02_noise_overflow_ambiguous_now",
        rep_t2.status == V3CertStatus.AMBIGUOUS_NOW
        and to_v2_status(rep_t2.status) == "COLLISION"
        and rep_t2.exact_task_gap == Fraction(21, 20)
        and abs(ya_1[0] - yb_1[0]) <= Fraction(1, 10),
        f"verdict={rep_t2.status.value}, gap={rep_t2.exact_task_gap} > 1, "
        f"|y_a(p1)-y_b(p1)|={abs(ya_1[0]-yb_1[0])} <= 2*delta=1/10 (x'=53/20 overflows k_sat=5/2)",
    )

    # ------------------------------------------------------------------
    # 3. AP-T-11 Uncoupled (c=0) 2-Step Unique Solvability Counterexample
    # ------------------------------------------------------------------
    m_t11 = UnknownSModelSpec(
        coupling_matrix=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        k_min=Fraction(2, 5), k_max=Fraction(4),
        g_min=Fraction(1), g_max=Fraction(2),
        s_min=Fraction(1), s_max=Fraction(1),
        bias_bound=Fraction(1), delta_noise=Fraction(0),
        two_tau=Fraction(1), p_max=Fraction(4), p_min=Fraction(1, 5), sat_mode="hard",
    )
    p0_t11 = DriftAction((Fraction(4, 1), Fraction(1, 5)))
    p1_t11 = DriftAction((Fraction(3, 10), Fraction(3, 10)))
    w_t11 = UnknownSWorldState((Fraction(2, 1), Fraction(4, 5)), Fraction(3, 2), Fraction(1), Fraction(1, 4))
    h_t11 = (
        DriftObservation(p0_t11, m_t11.forward_exact(w_t11, p0_t11)),
        DriftObservation(p1_t11, m_t11.forward_exact(w_t11, p1_t11)),
    )
    modes_t11 = enumerate_unknown_s_sat_modes(m_t11, h_t11)
    # 4x4 system in (q1, q2, g, b) for mode ('S', 'L', 'L', 'L'):
    # y_{0,1} = g + b; y_{0,2} = (1/5)*q2 + b; y_{1,1} = (3/10)*q1 + b; y_{1,2} = (3/10)*q2 + b
    mat_t11 = (
        (Fraction(0), Fraction(0), Fraction(1), Fraction(1)),
        (Fraction(0), Fraction(1, 5), Fraction(0), Fraction(1)),
        (Fraction(3, 10), Fraction(0), Fraction(0), Fraction(1)),
        (Fraction(0), Fraction(3, 10), Fraction(0), Fraction(1)),
    )
    det_t11 = exact_det_4x4(mat_t11)
    res_t11 = solve_unknown_s_inversion(m_t11, h_t11, timeout_seconds=5.0, stats=stats)
    record_gate(
        "p0_3_apt11_c0_unique_solvability",
        modes_t11 == (("S", "L", "L", "L"),)
        and det_t11 != Fraction(0)
        and res_t11.status == V3CertStatus.POSTERIOR_CERTIFIED
        and res_t11.k1_interval == (Fraction(2, 1), Fraction(2, 1)),
        f"modes={modes_t11} (unique across full prior), det_4x4={det_t11}, "
        f"verdict={res_t11.status.value}, k1_interval={res_t11.k1_interval}",
    )

    elapsed = time.perf_counter() - t0
    all_passed = all(bool(g["passed"]) for g in gate_checks)
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_passed else "FAIL",
        seed=SEED,
        solver_versions={"scipy": scipy.__version__, "numpy": np.__version__, "verifier": "v3 pure_stdlib Fraction"},
        lp_calls=stats.total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={"seed": SEED},
        results={
            "apt07": {"b_crit_new": str(b_crit_new), "b_crit_old": str(b_crit_old), "both_feasible_at_y2": both_feasible},
            "apt02": rep_t2.to_dict(),
            "apt11": {"modes": [list(m) for m in modes_t11], "det_4x4": str(det_t11), "inversion": res_t11.to_dict()},
        },
    )

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)
    manifest_v3 = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    tracked = [
        PROJECT_ROOT / "src" / "v3" / "semantics.py",
        PROJECT_ROOT / "src" / "v3" / "v3_verifier.py",
        PROJECT_ROOT / "src" / "v3" / "unknown_s_inversion.py",
        Path(__file__).resolve(),
        receipt_path,
    ]
    update_sha256_manifest(PROJECT_ROOT, tracked, manifest_path=manifest_v3)
    ok_m, errs_m = verify_sha256_manifest(PROJECT_ROOT, manifest_path=manifest_v3)
    if not ok_m:
        raise RuntimeError(f"v3 manifest failed: {errs_m}")
    return (receipt, receipt_path, manifest_v3)


def main() -> int:
    receipt, rp, mp = run_benchmark()
    print(f"[{receipt.exp_id}] GATE={receipt.gate_status} | calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s")
    for chk in receipt.gate_checks:
        print(f"  - [{'PASS' if chk['passed'] else 'FAIL'}] {chk['check']}: {chk['detail']}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
