"""AP-v3.0 Experiment 16: Actuator Coupling & Full 4x4 Sensitivity H(c) Scan (V3-T3).

1. Fairly compares 'single-actuator fixed background preload' vs 'dual-actuator
   independent loads' under identical prior (k in [2/5, 4]^2, g in [1,2], B=1, S=1, p_min=1/5)
   at c=0 vs c in (0, 0.5).
2. Fine scan c in [0.01, 0.49] reporting in one table:
   - Old endpoint formula prediction |c(F0 - p_min) - (1-c)(F1 - p_min)|,
   - |det H(c)| (verifying c=0.25 peak),
   - Normalized sigma_min(H(c)) & cond(H(c)),
   - Empirical noisy (delta=1/50) worst certified k_1 width & POSTERIOR_CERTIFIED rate.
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

from src.models import DriftAction, DriftObservation
from src.v3 import (
    UnknownSModelSpec,
    UnknownSWorldState,
    V3CertStatus,
    V3SolverStats,
    analyze_H_sensitivity,
    solve_unknown_s_inversion,
)
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp16_actuator_coupling_and_Hc"
SEED = 20260419


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = V3SolverStats()
    gate_checks: list[dict[str, object]] = []

    f0, f1, p_min, s_sat = Fraction(4), Fraction(1), Fraction(1, 5), Fraction(1)
    p0_single = DriftAction((f0 - p_min, p_min))
    p1_single = DriftAction((f1 - p_min, p_min))
    p0_dual = DriftAction((f0 - p_min, p_min))
    p1_dual = DriftAction((Fraction(3, 10), Fraction(3, 10)))  # independent dual-actuator loads

    w_a = UnknownSWorldState((Fraction(2), Fraction(2, 5)), Fraction(3, 2), s_sat, Fraction(0))
    w_b = UnknownSWorldState((Fraction(2), Fraction(4, 5)), Fraction(3, 2), s_sat, Fraction(1, 2))
    w_c = UnknownSWorldState((Fraction(3), Fraction(2)), Fraction(8, 5), s_sat, Fraction(-1, 2))

    # 1. Single-actuator vs Dual-actuator at c = 0
    m_c0 = UnknownSModelSpec(
        coupling_matrix=((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        k_min=Fraction(2, 5), k_max=Fraction(4), g_min=Fraction(1), g_max=Fraction(2),
        s_min=s_sat, s_max=s_sat, bias_bound=Fraction(1), delta_noise=Fraction(0),
        two_tau=Fraction(1), p_max=Fraction(4), p_min=p_min, sat_mode="hard",
    )
    res_single_c0 = solve_unknown_s_inversion(
        m_c0,
        (DriftObservation(p0_single, m_c0.forward_exact(w_a, p0_single)),
         DriftObservation(p1_single, m_c0.forward_exact(w_a, p1_single))),
        stats=stats,
    )
    res_dual_c0 = solve_unknown_s_inversion(
        m_c0,
        (DriftObservation(p0_dual, m_c0.forward_exact(w_a, p0_dual)),
         DriftObservation(p1_dual, m_c0.forward_exact(w_a, p1_dual))),
        stats=stats,
    )
    gate_checks.append({
        "check": "v3_t3_c0_single_vs_dual_actuator",
        "passed": (
            res_single_c0.status == V3CertStatus.AMBIGUOUS_NOW
            and res_dual_c0.status == V3CertStatus.POSTERIOR_CERTIFIED
        ),
        "detail": (
            f"c=0 single-actuator={res_single_c0.status.value} (w={float(res_single_c0.k1_interval[1]-res_single_c0.k1_interval[0]):.4f}) "
            f"vs dual-actuator={res_dual_c0.status.value} (w={float(res_dual_c0.k1_interval[1]-res_dual_c0.k1_interval[0]):.4f})"
        ),
    })

    # 2. Fine scan c in [0.01, 0.49]
    c_grid = [
        Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(3, 20),
        Fraction(1, 5), Fraction(1, 4), Fraction(3, 10), Fraction(7, 20),
        Fraction(2, 5), Fraction(9, 20), Fraction(49, 100),
    ]
    delta_noisy = Fraction(1, 50)
    eval_worlds = (w_a, w_b, w_c)
    rng = random.Random(SEED)
    noise_draws = [
        ((Fraction(rng.randint(-4, 4), 200), Fraction(rng.randint(-4, 4), 200)),
         (Fraction(rng.randint(-4, 4), 200), Fraction(rng.randint(-4, 4), 200)))
        for _ in eval_worlds
    ]

    scan_rows: list[dict[str, object]] = []
    for c_val in c_grid:
        one_m_c = Fraction(1) - c_val
        sens = analyze_H_sensitivity(c_val, f0, f1, p_min, s_sat)
        old_endpt = abs(c_val * (f0 - p_min) - one_m_c * (f1 - p_min))

        m_noisy = UnknownSModelSpec(
            coupling_matrix=((one_m_c, c_val), (c_val, one_m_c)),
            k_min=Fraction(2, 5), k_max=Fraction(4), g_min=Fraction(1), g_max=Fraction(2),
            s_min=s_sat, s_max=s_sat, bias_bound=Fraction(1), delta_noise=delta_noisy,
            two_tau=Fraction(1), p_max=Fraction(4), p_min=p_min, sat_mode="hard",
        )
        widths: list[float] = []
        cert_cnt = 0
        for w_tr, (n0, n1) in zip(eval_worlds, noise_draws):
            y0 = tuple(a + b for a, b in zip(m_noisy.forward_exact(w_tr, p0_single), n0))
            y1 = tuple(a + b for a, b in zip(m_noisy.forward_exact(w_tr, p1_single), n1))
            r_inv = solve_unknown_s_inversion(
                m_noisy, (DriftObservation(p0_single, y0), DriftObservation(p1_single, y1)), stats=stats
            )
            if r_inv.k1_interval is not None:
                widths.append(float(r_inv.k1_interval[1] - r_inv.k1_interval[0]))
            if r_inv.status == V3CertStatus.POSTERIOR_CERTIFIED:
                cert_cnt += 1

        scan_rows.append({
            "c_frac": str(c_val),
            "c_float": round(float(c_val), 4),
            "old_endpoint_metric": round(float(old_endpt), 5),
            "abs_det_H": round(sens.abs_det_float, 6),
            "sigma_min_norm": round(sens.sigma_min_normalized, 6),
            "cond_norm": round(sens.cond_normalized, 3),
            "worst_k1_width_noisy": round(max(widths), 5) if widths else None,
            "posterior_certified_rate": round(cert_cnt / len(eval_worlds), 4),
        })

    peak_det_row = max(scan_rows, key=lambda r: r["abs_det_H"])
    best_noisy_row = min(scan_rows, key=lambda r: r["worst_k1_width_noisy"] or 99.0)
    gate_checks.append({
        "check": "v3_t3_det_H_peaks_at_0_25_and_scan_complete",
        "passed": abs(peak_det_row["c_float"] - 0.25) < 1e-6,
        "detail": (
            f"|det H(c)| peaks at c={peak_det_row['c_float']} (|det|={peak_det_row['abs_det_H']}); "
            f"min cond_norm at c={min(scan_rows, key=lambda r: r['cond_norm'])['c_float']}; "
            f"best noisy worst_w={best_noisy_row['worst_k1_width_noisy']} at c={best_noisy_row['c_float']}"
        ),
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp16_hc_coupling_scan.csv"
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
        inputs={"F0": "4", "F1": "1", "p_min": "1/5", "delta_noisy": "1/50"},
        results={"c0_comparison": {"single": res_single_c0.to_dict(), "dual": res_dual_c0.to_dict()}, "hc_scan": scan_rows, "csv_path": str(csv_path.relative_to(PROJECT_ROOT).as_posix())},
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(PROJECT_ROOT, [PROJECT_ROOT / "src" / "v3" / "coupling_sensitivity.py", Path(__file__).resolve(), csv_path, rp], manifest_path=mp)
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
