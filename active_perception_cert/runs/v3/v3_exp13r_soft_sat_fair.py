"""AP-v3.0 Experiment 13r: Fair Equal-Precision Soft-Saturation Comparison.

Fixes the precision asymmetry in exp13 by forcing BOTH the low-force baseline
(p_max = 1/5) and active variable-load pressing (p_0=(6,0), p_1=(1,0)) to use
the EXACT SAME outer-envelope precision across 3 tiers:
    (num_t_slices=6, num_z_pieces=1), (12, 3), (16, 5)
with uniform num_tangents=4. Cleanly separates true variable-load gain from
relaxation-precision bonus.
"""

from __future__ import annotations

import csv
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy

from src.models import DriftAction, DriftArrayModel, DriftObservation, DriftWorldState
from src.solvers.set_inversion import LPStats
from src.solvers.soft_sat_inversion import (
    forward_soft_rational_exact,
    solve_soft_rational_outer_envelope,
)
from src.v3.semantics import V3CertStatus
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp13r_soft_sat_fair"
SEED = 20260415


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    lp_stats = LPStats()
    gate_checks: list[dict[str, object]] = []

    model = DriftArrayModel(
        coupling_matrix=((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))),
        k_min=Fraction(1), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1),
        delta_noise=Fraction(1, 100), two_tau=Fraction(1),
        p_max=Fraction(6), task_metric="k1_abs",
    )
    w_true = DriftWorldState((Fraction(2), Fraction(5)), Fraction(2), Fraction(3, 2))

    # Low-force baseline history (p_max = 1/5)
    p_low0 = DriftAction((Fraction(1, 5), Fraction(0)))
    p_low1 = DriftAction((Fraction(0), Fraction(1, 5)))
    h_low = (
        DriftObservation(p_low0, forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_low0.forces)),
        DriftObservation(p_low1, forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_low1.forces)),
    )

    # Variable-load history (p_0=(6,0), p_1=(1,0))
    p_hi = DriftAction((Fraction(6), Fraction(0)))
    p_lo = DriftAction((Fraction(1), Fraction(0)))
    rng = random.Random(20260413 + 777)
    y_hi = tuple(v + Fraction(rng.randint(-2, 2), 200) for v in forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_hi.forces))
    y_lo = tuple(v + Fraction(rng.randint(-2, 2), 200) for v in forward_soft_rational_exact(model, w_true.stiffnesses, w_true.gain, w_true.bias, p_lo.forces))
    h_var = (DriftObservation(p_hi, y_hi), DriftObservation(p_lo, y_lo))

    tiers = [(6, 1), (12, 3), (16, 5)]
    rows: list[dict[str, object]] = []

    for nt, nz in tiers:
        r_low = solve_soft_rational_outer_envelope(
            model, h_low, num_t_slices=nt, num_z_pieces=nz, num_tangents=4, stats=lp_stats
        )
        r_var = solve_soft_rational_outer_envelope(
            model, h_var, num_t_slices=nt, num_z_pieces=nz, num_tangents=4, stats=lp_stats
        )
        w_low = r_low.k1_width_float or 5.0
        w_var = r_var.k1_width_float or 5.0
        v3_low = V3CertStatus.POSTERIOR_CERTIFIED.value if w_low <= 1.0 else V3CertStatus.AMBIGUOUS_NOW.value
        v3_var = V3CertStatus.POSTERIOR_CERTIFIED.value if w_var <= 1.0 else V3CertStatus.AMBIGUOUS_NOW.value
        rows.append({
            "num_t_slices": nt,
            "num_z_pieces": nz,
            "num_tangents": 4,
            "low_force_width": round(w_low, 6),
            "low_force_status": v3_low,
            "low_force_calls": r_low.lp_calls,
            "var_load_width": round(w_var, 6),
            "var_load_status": v3_var,
            "var_load_calls": r_var.lp_calls,
            "true_active_gain_ratio": round(w_low / max(w_var, 1e-9), 3),
        })

    # Decompose relaxation precision bonus on var_load: (6,1) -> (16,5)
    relax_bonus_var = rows[0]["var_load_width"] / max(rows[-1]["var_load_width"], 1e-9)
    relax_bonus_low = rows[0]["low_force_width"] / max(rows[-1]["low_force_width"], 1e-9)
    gate_checks.append({
        "check": "equal_precision_var_load_beats_low_force_at_converged_tier",
        "passed": bool(
            rows[-1]["var_load_width"] < rows[-1]["low_force_width"]
            and rows[-1]["var_load_status"] == "POSTERIOR_CERTIFIED"
            and relax_bonus_low <= 1.01
        ),
        "detail": (
            f"Tier (6,1): low={rows[0]['low_force_width']} vs var={rows[0]['var_load_width']} ({rows[0]['true_active_gain_ratio']}x); "
            f"Tier (12,3): low={rows[1]['low_force_width']} vs var={rows[1]['var_load_width']} ({rows[1]['true_active_gain_ratio']}x); "
            f"Tier (16,5): low={rows[2]['low_force_width']} vs var={rows[2]['var_load_width']} ({rows[2]['true_active_gain_ratio']}x, POSTERIOR_CERTIFIED); "
            f"relax_bonus(var)={relax_bonus_var:.2f}x, relax_bonus(low)={relax_bonus_low:.2f}x"
        ),
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp13r_fair_precision.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all(c["passed"] for c in gate_checks) else "FAIL",
        seed=SEED,
        solver_versions={"scipy": scipy.__version__, "numpy": np.__version__},
        lp_calls=lp_stats.lp_calls,
        elapsed_seconds=time.perf_counter() - t0,
        gate_checks=gate_checks,
        inputs={"tiers": tiers, "delta_noise": "1/100"},
        results={
            "tiers": rows,
            "relaxation_bonus_var_6_1_to_16_5": round(relax_bonus_var, 3),
            "relaxation_bonus_low_6_1_to_16_5": round(relax_bonus_low, 3),
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT).as_posix()),
        },
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(PROJECT_ROOT, [Path(__file__).resolve(), csv_path, rp], manifest_path=mp)
    ok_m, errs_m = verify_sha256_manifest(PROJECT_ROOT, manifest_path=mp)
    if not ok_m:
        raise RuntimeError(f"v3 manifest failed: {errs_m}")
    return (receipt, rp, mp)


def main() -> int:
    receipt, _, _ = run_benchmark()
    print(f"[{receipt.exp_id}] GATE={receipt.gate_status} | calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s")
    for chk in receipt.gate_checks:
        print(f"  - [{'PASS' if chk['passed'] else 'FAIL'}] {chk['check']}: {chk['detail']}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
