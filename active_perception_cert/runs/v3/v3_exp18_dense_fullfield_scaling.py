"""AP-v3.0 Experiment 18: Full-Field L_inf Certification & Proof-Carrying B&B Scaling.

1. Small-scale equivalence check: verifies Proof-Carrying B&B DAG matches full
   leaf enumeration with zero false pruning.
2. Full-field L_inf scaling matrix:
     N in {4, 8, 16, 32}
     bandwidth w in {1, 2, 4, full}
     ambiguous saturation channel ratio in {0%, 10%, 25%, 50%, 75%, 100%}
   Logs expanded nodes vs 2^m, solve time, pure-Fraction verifier time, and
   honest UNRESOLVED rate on timeout/node-limit.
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
    enumerate_unknown_s_sat_modes,
    solve_threshold_bnb,
    solve_unknown_s_inversion,
)
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp18_dense_fullfield_scaling"
SEED = 20260419


def _banded_coupling(n: int, w: int) -> tuple[tuple[Fraction, ...], ...]:
    """Row-stochastic banded coupling matrix with half-bandwidth w."""
    rows: list[tuple[Fraction, ...]] = []
    for i in range(n):
        raw = [Fraction(0)] * n
        for j in range(n):
            if abs(i - j) <= w:
                raw[j] = Fraction(4) if i == j else Fraction(1)
        tot = sum(raw)
        rows.append(tuple(v / tot for v in raw))
    return tuple(rows)


def _make_ambiguous_case(
    n: int,
    w: int,
    ambig_ratio: float,
) -> tuple[UnknownSModelSpec, list[DriftObservation], int]:
    """Construct N-dim instance with ~ambig_ratio*N channels ambiguous between L and U."""
    k_mat = _banded_coupling(n, w)
    model = UnknownSModelSpec(
        coupling_matrix=k_mat,
        k_min=Fraction(1), k_max=Fraction(4),
        g_min=Fraction(1), g_max=Fraction(2),
        s_min=Fraction(1), s_max=Fraction(1),
        bias_bound=Fraction(1), delta_noise=Fraction(1, 50),
        two_tau=Fraction(1), p_max=Fraction(6), sat_mode="hard",
    )
    true_w = UnknownSWorldState((Fraction(2),) * n, Fraction(3, 2), Fraction(1), Fraction(0))
    m_ambig = int(round(ambig_ratio * n))
    # For ambiguous channels, p_j = 2 so z_j ~ 1.0 = S (on the L/S boundary!);
    # for non-ambiguous channels, p_j = 4 so z_j ~ 2.0 > S (strictly S).
    f0 = tuple(Fraction(2) if j < m_ambig else Fraction(4) for j in range(n))
    f1 = tuple(Fraction(3, 2) for _ in range(n))
    f2 = tuple(Fraction(0) for _ in range(n))
    obs0 = DriftObservation(DriftAction(f0), model.forward_exact(true_w, DriftAction(f0)))
    obs1 = DriftObservation(DriftAction(f1), model.forward_exact(true_w, DriftAction(f1)))
    obs2 = DriftObservation(DriftAction(f2), model.forward_exact(true_w, DriftAction(f2)))
    return model, [obs0, obs1, obs2], m_ambig


def _benchmark_fraction_vs_flint(n_dims: tuple[int, ...] = (8, 16, 32)) -> list[dict[str, object]]:
    """Compare pure stdlib Fraction vs python-flint fmpq exact rational dot-product verification."""
    try:
        from flint import fmpq
        has_flint = True
    except ImportError:
        has_flint = False

    out: list[dict[str, object]] = []
    for n in n_dims:
        m = 4 * n + 6
        cols = n + 3
        rows_frac = [[Fraction((i + j) % 7 + 1, 5) for j in range(cols)] for i in range(m)]
        lam_frac = [Fraction((i % 5) + 1, 10) for i in range(m)]
        rhs_frac = [Fraction((i % 3) + 1, 2) for i in range(m)]

        t_f0 = time.perf_counter()
        for _ in range(20):
            _ = sum((lam_frac[i] * rhs_frac[i] for i in range(m)), Fraction(0))
            _ = [sum((lam_frac[i] * rows_frac[i][j] for i in range(m)), Fraction(0)) for j in range(cols)]
        t_frac = (time.perf_counter() - t_f0) / 20.0

        if has_flint:
            rows_fl = [[fmpq(v.numerator, v.denominator) for v in r] for r in rows_frac]
            lam_fl = [fmpq(v.numerator, v.denominator) for v in lam_frac]
            rhs_fl = [fmpq(v.numerator, v.denominator) for v in rhs_frac]
            t_l0 = time.perf_counter()
            for _ in range(20):
                _ = sum((lam_fl[i] * rhs_fl[i] for i in range(m)), fmpq(0))
                _ = [sum((lam_fl[i] * rows_fl[i][j] for i in range(m)), fmpq(0)) for j in range(cols)]
            t_flint = (time.perf_counter() - t_l0) / 20.0
            speedup = round(t_frac / max(t_flint, 1e-9), 2)
        else:
            t_flint = None
            speedup = None

        out.append({
            "N": n,
            "fraction_s": round(t_frac, 6),
            "flint_s": round(t_flint, 6) if t_flint is not None else "NA",
            "speedup_x": speedup if speedup is not None else "NA",
        })
    return out


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []

    # 1. Small-scale equivalence check (N=2): B&B vs full leaf enumeration
    m_eq, hist_eq, _ = _make_ambiguous_case(2, 1, 0.5)
    res_enum = solve_unknown_s_inversion(m_eq, hist_eq, timeout_seconds=5.0)
    res_bnb_cert = solve_threshold_bnb(
        m_eq, hist_eq, target_indices=(0,),
        k_hats=(Fraction(2), Fraction(2)), tau=Fraction(1, 2),
        timeout_seconds=5.0, max_nodes=256,
    )
    m_eq_tight = UnknownSModelSpec(
        coupling_matrix=m_eq.coupling_matrix,
        k_min=m_eq.k_min, k_max=m_eq.k_max,
        g_min=m_eq.g_min, g_max=m_eq.g_max,
        s_min=m_eq.s_min, s_max=m_eq.s_max,
        bias_bound=m_eq.bias_bound, delta_noise=m_eq.delta_noise,
        two_tau=Fraction(1, 20), p_max=m_eq.p_max, sat_mode="hard",
    )
    res_enum_tight = solve_unknown_s_inversion(m_eq_tight, hist_eq, timeout_seconds=5.0)
    res_bnb_amb = solve_threshold_bnb(
        m_eq_tight, hist_eq, target_indices=(0,),
        k_hats=(Fraction(2), Fraction(2)), tau=Fraction(1, 40),
        timeout_seconds=5.0, max_nodes=256,
    )
    eq_ok = (
        res_enum.status == V3CertStatus.POSTERIOR_CERTIFIED
        and res_bnb_cert.status == V3CertStatus.POSTERIOR_CERTIFIED
        and res_enum_tight.status == V3CertStatus.AMBIGUOUS_NOW
        and res_bnb_amb.status == V3CertStatus.AMBIGUOUS_NOW
    )
    gate_checks.append({
        "name": "bnb_matches_leaf_enum_zero_false_pruning",
        "passed": eq_ok,
        "detail": (
            f"tau=0.5: enum={res_enum.status.value} bnb={res_bnb_cert.status.value}; "
            f"tau=0.025: enum={res_enum_tight.status.value} bnb={res_bnb_amb.status.value}"
        ),
    })

    # 2. Full-field L_inf scaling matrix
    rows: list[dict[str, object]] = []
    n_list = [4, 8, 16, 32]
    bw_labels = [("w1", 1), ("w2", 2), ("w4", 4), ("full", 999)]
    ratios = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]

    total_lp_calls = 0
    for n in n_list:
        for bw_name, bw_raw in bw_labels:
            w = min(bw_raw, n - 1)
            # Avoid duplicate rows when bw_raw >= n-1 except for 'full'
            if bw_name != "full" and bw_raw >= n - 1:
                continue
            for ratio in ratios:
                model, hist, m_ambig = _make_ambiguous_case(n, w, ratio)
                k_hats = tuple(Fraction(2) for _ in range(n))
                res = solve_threshold_bnb(
                    model=model,
                    history=hist,
                    target_indices=tuple(range(n)),
                    k_hats=k_hats,
                    tau=Fraction(7, 10),
                    timeout_seconds=1.5,
                    max_nodes=256,
                )
                total_lp_calls += res.lp_calls

                # Traditional leaf enumeration timing (only when theoretical leaves <= 64)
                enum_leaves = 0
                enum_time_s: float | str = "SKIPPED_EXP"
                if res.theoretical_leaf_count <= 64:
                    te0 = time.perf_counter()
                    modes = enumerate_unknown_s_sat_modes(model, hist)
                    enum_leaves = len(modes)
                    enum_time_s = round(time.perf_counter() - te0, 6)

                rows.append({
                    "N": n,
                    "bandwidth": bw_name,
                    "ambig_ratio": ratio,
                    "m_ambig_channels": m_ambig,
                    "theoretical_2m": res.theoretical_leaf_count,
                    "bnb_nodes_expanded": res.nodes_expanded,
                    "bnb_leaves_total": res.leaves_total,
                    "bnb_leaves_infeasible": res.leaves_infeasible,
                    "solve_seconds": round(res.solve_seconds, 6),
                    "verifier_seconds": round(res.verifier_seconds, 6),
                    "lp_calls": res.lp_calls,
                    "fullfield_diam": round(res.fullfield_diameter_float, 5) if res.fullfield_diameter_float is not None else "NA",
                    "status": res.status.value,
                    "timed_out": res.timed_out,
                    "enum_leaves": enum_leaves if enum_leaves else "NA",
                    "enum_seconds": enum_time_s,
                })

    cert_rows = [r for r in rows if r["status"] == "POSTERIOR_CERTIFIED"]
    ambig_rows = [r for r in rows if r["status"] == "AMBIGUOUS_NOW"]
    unres_rows = [r for r in rows if r["status"] == "UNRESOLVED"]
    avg_ver_cert = round(sum(float(r["verifier_seconds"]) for r in cert_rows) / max(len(cert_rows), 1), 6)
    avg_ver_unres = round(sum(float(r["verifier_seconds"]) for r in unres_rows) / max(len(unres_rows), 1), 6)

    # Relaxed-budget hard subset (timeout=10.0s, max_nodes=2048) on N in {8, 16, 32}
    relaxed_subset: list[dict[str, object]] = []
    for n_hard in (8, 16, 32):
        mh, hh, _ = _make_ambiguous_case(n_hard, n_hard - 1, 0.5)
        rh = solve_threshold_bnb(
            model=mh,
            history=hh,
            target_indices=tuple(range(n_hard)),
            k_hats=tuple(Fraction(2) for _ in range(n_hard)),
            tau=Fraction(7, 10),
            timeout_seconds=10.0,
            max_nodes=2048,
        )
        relaxed_subset.append({
            "N": n_hard,
            "status": rh.status.value,
            "nodes_expanded": rh.nodes_expanded,
            "solve_seconds": round(rh.solve_seconds, 6),
            "verifier_seconds": round(rh.verifier_seconds, 6),
            "timed_out": rh.timed_out,
        })

    flint_bench = _benchmark_fraction_vs_flint((8, 16, 32))

    unresolved_cnt = len(unres_rows)
    resolved_cnt = len(rows) - unresolved_cnt
    # Gate: equivalence passed, certified cases actually exercised verifier (> 0s), and honest UNRESOLVED logged
    gate_checks.append({
        "name": "scaling_matrix_completed_with_verified_certificates",
        "passed": len(rows) > 0 and len(cert_rows) > 0 and avg_ver_cert > 0.0,
        "detail": f"total={len(rows)}, cert={len(cert_rows)}, ambig={len(ambig_rows)}, unres={unresolved_cnt}, avg_ver_cert={avg_ver_cert:.6f}s, avg_ver_unres={avg_ver_unres:.6f}s",
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp18_scaling_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    all_pass = all(bool(g["passed"]) for g in gate_checks)
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_pass else "FAIL",
        seed=SEED,
        solver_versions={
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        lp_calls=total_lp_calls,
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        gate_checks=gate_checks,
        inputs={"N_list": n_list, "bandwidths": [b[0] for b in bw_labels], "ambig_ratios": ratios, "max_nodes": 256, "timeout_s": 1.5},
        results={
            "total_configs": len(rows),
            "certified_configs": len(cert_rows),
            "ambiguous_configs": len(ambig_rows),
            "resolved_configs": resolved_cnt,
            "unresolved_configs": unresolved_cnt,
            "avg_verifier_seconds_certified": avg_ver_cert,
            "avg_verifier_seconds_unresolved": avg_ver_unres,
            "relaxed_budget_hard_subset": relaxed_subset,
            "fraction_vs_flint_benchmark": flint_bench,
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(
        PROJECT_ROOT,
        [PROJECT_ROOT / "src" / "v3" / "threshold_bnb.py", PROJECT_ROOT / "src" / "v3" / "v3_verifier.py", Path(__file__).resolve(), csv_path, rp],
        manifest_path=mp,
    )
    ok_v2, _ = verify_sha256_manifest(PROJECT_ROOT)
    if not ok_v2:
        raise RuntimeError("v2.0 frozen manifest integrity check failed!")
    return receipt, rp, csv_path


if __name__ == "__main__":
    rec, rp, cp = run_benchmark()
    print(f"[{EXP_ID}] GATE={rec.gate_status} | calls={rec.lp_calls} | elapsed={rec.elapsed_seconds}s")
    print(f"  configs={rec.results['total_configs']} resolved={rec.results['resolved_configs']} unresolved={rec.results['unresolved_configs']}")
    print(f"  receipt={rp}")
    print(f"  csv={cp}")
