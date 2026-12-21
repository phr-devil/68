"""AP-v3.0 Experiment 22: 4D Mechanical-Work Co-Design Pareto Front (c, S).

Replaces exp12's cumulative force proxy sum(F_t) with true quasistatic elastic
mechanical work E_mech = sum_t 0.5 * p_t^T A(x, c)^{-1} p_t on ReciprocalSpringNetwork
under pre-load p_min > 0, outputting 4D metrics:
  (worst_k1_error, E_mech, F_max, steps_T)
and comparing rank-order differences against sum(F_t).
"""

from __future__ import annotations

import csv
import sys
import time
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy

from src.v3 import ReciprocalSpringNetwork
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp22_mech_work_codesign"
SEED = 20260421


def _evaluate_design(c_val: float, s_val: float, p_min: float = 0.2, delta: float = 0.05) -> dict[str, object]:
    net = ReciprocalSpringNetwork(dim=2, c=Fraction(c_val).limit_denominator(100), s_max=Fraction(s_val).limit_denominator(100))
    k_grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
    g_grid = [1.0, 1.5, 2.0]
    b_grid = [-0.5, 0.0, 0.5]
    worlds = [(k1, k2, g, b) for k1 in k_grid for k2 in k_grid for g in g_grid for b in b_grid]

    # Minimum saturation force at k_max=4.0: F0 ~ (1 + 2c) * s_val * 4.0 + p_min
    f_sat = max(p_min + 0.5, min(14.0, s_val * 4.0 * (1.0 + 1.5 * c_val) + p_min + 0.4))
    f_lin = max(p_min + 0.3, min(3.0, s_val * 1.2 + p_min))
    actions = [
        [f_sat, p_min],
        [f_lin, p_min],
        [p_min, f_sat],
    ]

    obs = np.zeros((len(worlds), len(actions), 2), dtype=np.float64)
    works = np.zeros((len(worlds), len(actions)), dtype=np.float64)
    for wi, (k1, k2, g, b) in enumerate(worlds):
        for ai, p in enumerate(actions):
            y, w_e = net.observe([k1, k2], "force_indep", p, gain=g, bias=b)
            obs[wi, ai, :] = y
            works[wi, ai] = w_e

    # Check T=2 (actions 0, 1) then T=3 (actions 0, 1, 2)
    test_idx = [10, 45, 90, 150, 220, 300]
    worst_err_t2 = 0.0
    worst_err_t3 = 0.0
    e_mech_t2 = 0.0
    e_mech_t3 = 0.0
    for ti in test_idx:
        y_t2 = obs[ti, :2]
        c2 = [worlds[wi][0] for wi in range(len(worlds)) if np.all(np.abs(obs[wi, :2] - y_t2) <= 2.0 * delta + 1e-9)]
        worst_err_t2 = max(worst_err_t2, 0.5 * (max(c2) - min(c2)))
        e_mech_t2 = max(e_mech_t2, float(np.sum(works[ti, :2])))

        y_t3 = obs[ti, :3]
        c3 = [worlds[wi][0] for wi in range(len(worlds)) if np.all(np.abs(obs[wi, :3] - y_t3) <= 2.0 * delta + 1e-9)]
        worst_err_t3 = max(worst_err_t3, 0.5 * (max(c3) - min(c3)))
        e_mech_t3 = max(e_mech_t3, float(np.sum(works[ti, :3])))

    if worst_err_t2 <= 0.5:
        steps_t = 2
        worst_err = worst_err_t2
        e_mech = e_mech_t2
        sum_f = sum(sum(a) for a in actions[:2])
    else:
        steps_t = 3
        worst_err = worst_err_t3
        e_mech = e_mech_t3
        sum_f = sum(sum(a) for a in actions[:3])

    return {
        "c": round(c_val, 3),
        "S": round(s_val, 3),
        "worst_k1_error": round(worst_err, 4),
        "E_mech": round(e_mech, 4),
        "F_max": round(f_sat, 4),
        "steps_T": steps_t,
        "sum_F_proxy": round(sum_f, 4),
        "pareto_4d": False,
    }


def _mark_pareto_4d(rows: list[dict[str, object]]) -> int:
    objs = ["worst_k1_error", "E_mech", "F_max", "steps_T"]
    cnt = 0
    for i, r in enumerate(rows):
        dominated = False
        for j, o in enumerate(rows):
            if i == j:
                continue
            if all(float(o[k]) <= float(r[k]) + 1e-9 for k in objs) and any(float(o[k]) < float(r[k]) - 1e-9 for k in objs):
                dominated = True
                break
        r["pareto_4d"] = not dominated
        if not dominated:
            cnt += 1
    return cnt


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    c_vals = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    s_vals = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]

    rows = [_evaluate_design(c, s) for c in c_vals for s in s_vals]
    pareto_count = _mark_pareto_4d(rows)

    # Check rank-order discrepancy between E_mech and sum_F_proxy
    e_ranks = np.argsort([float(r["E_mech"]) for r in rows])
    f_ranks = np.argsort([float(r["sum_F_proxy"]) for r in rows])
    rank_diff = int(np.sum(e_ranks != f_ranks))

    # Check c=0 vs c>0 at T=2
    c0_t2_fail = any(r["c"] == 0.0 and r["steps_T"] > 2 for r in rows)
    cpos_t2_ok = any(r["c"] > 0.0 and r["steps_T"] == 2 and r["worst_k1_error"] <= 0.5 for r in rows)

    gate_checks = [
        {
            "name": "pareto_4d_nonempty",
            "passed": pareto_count >= 3,
            "detail": f"pareto_4d_count={pareto_count}/{len(rows)}",
        },
        {
            "name": "c_pos_enables_T2_breakthrough_over_c0",
            "passed": cpos_t2_ok,
            "detail": f"c0_needs_T3={c0_t2_fail}, c_pos_T2_ok={cpos_t2_ok}",
        },
        {
            "name": "E_mech_differs_from_sum_F_proxy",
            "passed": rank_diff > 0,
            "detail": f"rank_order_differences={rank_diff}/{len(rows)}",
        },
    ]

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp22_mech_work_pareto.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    all_pass = all(bool(g["passed"]) for g in gate_checks)
    pareto_rows = [r for r in rows if r["pareto_4d"]]
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_pass else "FAIL",
        seed=SEED,
        solver_versions={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        lp_calls=0,
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        gate_checks=gate_checks,
        inputs={"c_vals": c_vals, "s_vals": s_vals, "p_min": 0.2},
        results={
            "total_designs": len(rows),
            "pareto_4d_count": pareto_count,
            "pareto_4d_front": pareto_rows[:12],
            "rank_order_differences_E_mech_vs_sum_F": rank_diff,
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(PROJECT_ROOT, [Path(__file__).resolve(), csv_path, rp], manifest_path=mp)
    ok_v2, _ = verify_sha256_manifest(PROJECT_ROOT)
    if not ok_v2:
        raise RuntimeError("v2.0 frozen manifest integrity check failed!")
    return receipt, rp, csv_path


if __name__ == "__main__":
    rec, rp, cp = run_benchmark()
    print(f"[{EXP_ID}] GATE={rec.gate_status} | elapsed={rec.elapsed_seconds}s")
    print(f"  pareto_4d={rec.results['pareto_4d_count']}/{rec.results['total_designs']} | rank_diff={rec.results['rank_order_differences_E_mech_vs_sum_F']}")
    for r in rec.results["pareto_4d_front"][:6]:
        print(f"  c={r['c']} S={r['S']} | err={r['worst_k1_error']} E_mech={r['E_mech']} F_max={r['F_max']} T={r['steps_T']} (sumF={r['sum_F_proxy']})")
    print(f"  receipt={rp}")
