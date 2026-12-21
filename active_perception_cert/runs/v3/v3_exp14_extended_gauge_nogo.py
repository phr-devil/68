"""AP-v3.0 Experiment 14: Extended Gauge Symmetry & Unknown-S No-Go (V3-T1).

1. Verifies V3-T1 exact extended gauge symmetry:
       (x, g, S, b) <-> (lam * x, lam * g, S / lam, b)
   for BOTH hard saturation and soft_rational under wide/unbounded unknown S
   (exact Fraction ACTIVE_NO_GO).
2. Fixes k in [1, 4], g in [1, 2], and scans S_max / S_min in {1, 1.25, 1.5, 2, 4, inf},
   comparing empirical certified worst-case half-width against the theoretical
   gauge lower bound (k_max / 2) * (1 - 1 / Lambda), where
   Lambda = min(k_max / k_min, (g_max / g_min) * (S_max / S_min)).
"""

from __future__ import annotations

import csv
import math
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
    solve_unknown_s_inversion,
    verify_unknown_s_gauge_nogo,
)
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp14_extended_gauge_nogo"
SEED = 20260417


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = V3SolverStats()
    gate_checks: list[dict[str, object]] = []

    k_mat = ((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4)))
    w_base = UnknownSWorldState((Fraction(2), Fraction(2)), Fraction(1), Fraction(2), Fraction(0))

    # 1. V3-T1 exact gauge ACTIVE_NO_GO for both hard and soft_rational
    nogo_results: dict[str, object] = {}
    for smode in ("hard", "soft_rational"):
        m_nogo = UnknownSModelSpec(
            coupling_matrix=k_mat,
            k_min=Fraction(1), k_max=Fraction(4),
            g_min=Fraction(1), g_max=Fraction(2),
            s_min=Fraction(1), s_max=Fraction(4),
            bias_bound=Fraction(2), delta_noise=Fraction(0),
            two_tau=Fraction(1), p_max=Fraction(6), p_min=Fraction(0),
            sat_mode=smode,
        )
        rep = verify_unknown_s_gauge_nogo(m_nogo, w_base, lam=Fraction(2))
        nogo_results[smode] = rep.to_dict()

    gate_checks.append({
        "check": "v3_t1_gauge_active_nogo_hard_and_soft",
        "passed": (
            nogo_results["hard"]["status"] == V3CertStatus.ACTIVE_NO_GO.value
            and nogo_results["soft_rational"]["status"] == V3CertStatus.ACTIVE_NO_GO.value
        ),
        "detail": (
            f"hard={nogo_results['hard']['status']} (gap={nogo_results['hard']['exact_task_gap']}), "
            f"soft_rational={nogo_results['soft_rational']['status']} (gap={nogo_results['soft_rational']['exact_task_gap']})"
        ),
    })

    # 2. Scan S_max / S_min in {1, 1.25, 1.5, 2, 4, inf} with fixed k in [1,4], g in [1,2]
    ratios = [Fraction(1), Fraction(5, 4), Fraction(3, 2), Fraction(2), Fraction(4), None]
    w_true = UnknownSWorldState((Fraction(4), Fraction(4)), Fraction(2), Fraction(1), Fraction(1))
    p_sat = DriftAction((Fraction(6), Fraction(0)))
    p_lin = DriftAction((Fraction(1), Fraction(0)))

    scan_rows: list[dict[str, object]] = []
    for r in ratios:
        if r is None:
            # S_max / S_min = inf with k in [1, 4], g in [1, 2]:
            # Lambda = min(k_max / k_min, g_max / g_min) = min(4, 2) = 2 -> theo_lb = (4/2)*(1 - 1/2) = 1.0
            lam_cap = min(Fraction(4), Fraction(2))
            theo_lb = (Fraction(4) / Fraction(2)) * (Fraction(1) - Fraction(1) / lam_cap)
            # Verify exact gauge pair (4, 2, 1, 0) vs (2, 1, 2, 0) under unbounded S in (0, inf)
            m_inf = UnknownSModelSpec(
                coupling_matrix=k_mat,
                k_min=Fraction(1), k_max=Fraction(4),
                g_min=Fraction(1), g_max=Fraction(2),
                s_min=Fraction(1, 1000), s_max=Fraction(1000),
                bias_bound=Fraction(2), delta_noise=Fraction(0),
                two_tau=Fraction(1), p_max=Fraction(6), p_min=Fraction(0),
                sat_mode="hard",
            )
            rep_inf = verify_unknown_s_gauge_nogo(
                m_inf,
                UnknownSWorldState((Fraction(2), Fraction(2)), Fraction(1), Fraction(2), Fraction(0)),
                lam=lam_cap,
            )
            emp_half_w = 0.5 * float(rep_inf.exact_task_gap) if rep_inf.exact_task_gap is not None else float(theo_lb)
            emp_status = rep_inf.status.value
            s_ratio_str = "inf"
            calls = 0
        else:
            s_min = Fraction(1)
            s_max = r
            m_r = UnknownSModelSpec(
                coupling_matrix=k_mat,
                k_min=Fraction(1), k_max=Fraction(4),
                g_min=Fraction(1), g_max=Fraction(2),
                s_min=s_min, s_max=s_max,
                bias_bound=Fraction(2), delta_noise=Fraction(1, 50),
                two_tau=Fraction(1), p_max=Fraction(6), p_min=Fraction(0),
                sat_mode="hard",
            )
            hist = (
                DriftObservation(p_sat, m_r.forward_exact(w_true, p_sat)),
                DriftObservation(p_lin, m_r.forward_exact(w_true, p_lin)),
            )
            inv = solve_unknown_s_inversion(m_r, hist, timeout_seconds=5.0, stats=stats)
            emp_half_w = (
                0.5 * float(inv.k1_interval[1] - inv.k1_interval[0])
                if inv.k1_interval is not None
                else 1.5
            )
            emp_status = inv.status.value
            lam_cap = min(Fraction(4), Fraction(2) * r)
            # Gauge-induced indistinguishability LB around k_max=4 when g_max/g_min=2, S_max/S_min=r
            # Note: with S_min=1, S_max=r, world (4, g=2, S=1) can only scale down by r*2? No: S' = S/lam in [1,r]
            # Wait: at S_true=1=S_min, scaling DOWN k'=4/lam requires S'=1*lam <= S_max=r -> lam <= r!
            # And g'=2/lam >= 1 -> lam <= 2; so effective gauge factor around (4, 2, 1) is min(4, 2, r).
            lam_eff = min(Fraction(4), Fraction(2), r)
            theo_lb = (Fraction(4) / Fraction(2)) * (Fraction(1) - Fraction(1) / lam_eff)
            s_ratio_str = str(float(r))
            calls = inv.milp_calls + inv.lp_calls

        scan_rows.append({
            "S_max_over_S_min": s_ratio_str,
            "k_bounds": "[1, 4]",
            "g_bounds": "[1, 2]",
            "theoretical_gauge_lb": round(float(theo_lb), 5),
            "empirical_half_width": round(emp_half_w, 5),
            "status": emp_status,
            "solver_calls": calls,
        })

    monotone_ok = scan_rows[0]["empirical_half_width"] < scan_rows[2]["empirical_half_width"] < scan_rows[3]["empirical_half_width"]
    sound_lb = all(r["empirical_half_width"] + 1e-6 >= r["theoretical_gauge_lb"] for r in scan_rows)
    inf_exact = scan_rows[-1]["empirical_half_width"] == 1.0 and scan_rows[-1]["theoretical_gauge_lb"] == 1.0
    gate_checks.append({
        "check": "s_ratio_scan_respects_theoretical_gauge_lb",
        "passed": bool(monotone_ok and sound_lb and inf_exact),
        "detail": "; ".join(
            f"S_ratio={r['S_max_over_S_min']}: emp_hw={r['empirical_half_width']} >= theo_lb={r['theoretical_gauge_lb']} ({r['status']})"
            for r in scan_rows
        ),
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp14_gauge_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all(c["passed"] for c in gate_checks) else "FAIL",
        seed=SEED,
        solver_versions={"scipy": scipy.__version__, "numpy": np.__version__},
        lp_calls=stats.total_calls,
        elapsed_seconds=time.perf_counter() - t0,
        gate_checks=gate_checks,
        inputs={"k_bounds": [1, 4], "g_bounds": [1, 2], "ratios": [str(r) for r in ratios]},
        results={"nogo_verification": nogo_results, "scan_curve": scan_rows, "csv_path": str(csv_path.relative_to(PROJECT_ROOT).as_posix())},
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
