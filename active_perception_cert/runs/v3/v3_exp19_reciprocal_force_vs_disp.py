"""AP-v3.0 Experiment 19: Maxwell-Betti Reciprocal Control Modes & Correlated Residuals.

1. Compares 4 control/sensing modes on ReciprocalSpringNetwork (A(x,c) = diag(x) + L(c))
   at c=0 vs c>0:
     - force_indep
     - disp_no_total_f
     - disp_with_total_f
     - mixed
2. Sub-experiment: compares CorrelatedResidualEnvelope (r_t = Phi(p_t) @ xi + r_rem)
   against conservative independent box bounds on false AMBIGUOUS_NOW rate and coverage.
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
from scipy.optimize import linprog

from src.v3 import ControlMode, CorrelatedResidualEnvelope, ReciprocalSpringNetwork
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp19_reciprocal_force_vs_disp"
SEED = 20260420


def _eval_control_mode(
    mode: ControlMode,
    c_val: Fraction,
    delta: float = 0.02,
    two_tau: float = 1.0,
) -> dict[str, object]:
    net = ReciprocalSpringNetwork(dim=2, c=c_val, s_max=Fraction(1))
    # Discrete ensemble of (k1, k2, g, b) worlds
    k_grid = [1.0, 2.0, 3.0, 4.0]
    g_grid = [1.0, 2.0]
    b_grid = [-0.5, 0.0, 0.5]
    worlds = [(k1, k2, g, b) for k1 in k_grid for k2 in k_grid for g in g_grid for b in b_grid]

    if mode == "force_indep":
        cmds = [[4.5, 0.2], [1.2, 0.2], [0.2, 4.5]]
    elif mode in ("disp_no_total_f", "disp_with_total_f"):
        cmds = [[0.4], [0.8], [1.4]]
    elif mode == "mixed_unilateral":
        cmds = [[1.2, 0.2], [0.8, 0.2], [1.5, 0.3]]
    else:  # mixed_bilateral: [u_d on ch0, F on ch1] (may induce tensile p0 < 0)
        cmds = [[1.2, 0.3], [0.5, 0.3], [0.4, 3.5]]

    # Precompute observations for all worlds & commands
    obs_mode: ControlMode = "mixed" if mode in ("mixed_unilateral", "mixed_bilateral") else mode
    obs_table = np.zeros((len(worlds), len(cmds), 2 if mode != "disp_with_total_f" else 3), dtype=np.float64)
    works = np.zeros((len(worlds), len(cmds)), dtype=np.float64)
    min_reaction_force = float("inf")
    for wi, (k1, k2, g, b) in enumerate(worlds):
        for ci, cmd in enumerate(cmds):
            y, w_e = net.observe([k1, k2], obs_mode, cmd, gain=g, bias=b)
            obs_table[wi, ci, :] = y
            works[wi, ci] = w_e
            if obs_mode == "mixed":
                a_mat = net.stiffness_matrix([k1, k2])
                d0 = float(cmd[0])
                p1 = float(cmd[1])
                d1 = (p1 - a_mat[1, 0] * d0) / a_mat[1, 1]
                p0 = a_mat[0, 0] * d0 + a_mat[0, 1] * d1
                min_reaction_force = min(min_reaction_force, p0, p1)

    # Evaluate worst-case k1 ambiguity over 8 representative true worlds
    test_indices = [0, 5, 17, 29, 42, 55, 68, 81]
    certified = 0
    widths: list[float] = []
    tot_works: list[float] = []
    for ti in test_indices:
        y_true = obs_table[ti]
        compat_k1: list[float] = []
        for wi, (k1, _, _, _) in enumerate(worlds):
            if np.all(np.abs(obs_table[wi] - y_true) <= 2.0 * delta + 1e-9):
                compat_k1.append(k1)
        w_k1 = (max(compat_k1) - min(compat_k1)) if compat_k1 else 3.0
        widths.append(w_k1)
        tot_works.append(float(np.sum(works[ti])))
        if w_k1 <= two_tau + 1e-9:
            certified += 1

    cert_rate = certified / len(test_indices)
    avg_width = sum(widths) / len(widths)
    avg_work = sum(tot_works) / len(tot_works)
    status = "POSTERIOR_CERTIFIED" if cert_rate == 1.0 else ("ACTIVE_NO_GO" if cert_rate == 0.0 and avg_width >= 2.9 else "AMBIGUOUS_NOW")
    return {
        "control_mode": mode,
        "c": float(c_val),
        "unilateral_p_ge_0": bool(min_reaction_force >= -1e-9) if obs_mode == "mixed" else True,
        "certified_rate": round(cert_rate, 4),
        "avg_k1_width": round(avg_width, 4),
        "avg_E_mech": round(avg_work, 4),
        "status": status,
    }


def _eval_correlated_vs_indep_residuals(seed: int) -> dict[str, object]:
    """Compare correlated latent residual model vs conservative independent box in distinguishing regime."""
    rng = random.Random(seed)
    net = ReciprocalSpringNetwork(dim=2, c=Fraction(1, 5), s_max=Fraction(1))
    env = CorrelatedResidualEnvelope(xi_bound=2.0, delta_rem=0.005)
    cmds = [np.array([2.5, 0.2]), np.array([1.2, 0.2]), np.array([0.2, 2.5])]
    two_tau = 0.6

    n_trials = 30
    corr_cert = 0
    indep_cert = 0
    corr_cov = 0
    indep_cov = 0

    for _ in range(n_trials):
        k_true = [rng.choice([1.5, 2.0, 2.5, 3.0]), rng.choice([1.5, 2.0, 2.5, 3.0])]
        xi_true = np.array([rng.uniform(-env.xi_bound, env.xi_bound)])
        # Generate observations with correlated residual r_t = Phi(p_t) @ xi + r_rem
        ys = []
        for p in cmds:
            d, _ = net.displacement_and_work(k_true, p)
            r_t = env.phi_matrix(p) @ xi_true + np.array([rng.uniform(-env.delta_rem, env.delta_rem), rng.uniform(-env.delta_rem, env.delta_rem)])
            ys.append(d + r_t)

        # Test candidate k1 grid in [1.0, 4.0]
        k1_grid = np.linspace(1.0, 4.0, 31)
        compat_corr: list[float] = []
        compat_indep: list[float] = []
        for k1_cand in k1_grid:
            k_cand = [float(k1_cand), k_true[1]]
            # Independent box check
            ok_indep = True
            for ti, p in enumerate(cmds):
                d_cand, _ = net.displacement_and_work(k_cand, p)
                rad = env.indep_box_radius(p)
                if np.any(np.abs(ys[ti] - d_cand) > rad + 1e-9):
                    ok_indep = False
                    break
            if ok_indep:
                compat_indep.append(float(k1_cand))

            # Correlated LP feasibility check: exists xi in [-Xi, Xi] s.t. |y_t - d_cand - Phi_t xi| <= delta_rem
            a_ub = []
            b_ub = []
            for ti, p in enumerate(cmds):
                d_cand, _ = net.displacement_and_work(k_cand, p)
                phi = env.phi_matrix(p)
                res = ys[ti] - d_cand
                for ch in range(2):
                    a_ub.append(phi[ch].tolist())
                    b_ub.append(float(res[ch] + env.delta_rem))
                    a_ub.append((-phi[ch]).tolist())
                    b_ub.append(float(-res[ch] + env.delta_rem))
            lp = linprog(
                c=np.zeros(1),
                A_ub=np.array(a_ub, dtype=np.float64),
                b_ub=np.array(b_ub, dtype=np.float64),
                bounds=[(-env.xi_bound, env.xi_bound)],
                method="highs",
            )
            if lp.success:
                compat_corr.append(float(k1_cand))

        if compat_corr:
            if min(compat_corr) - 1e-6 <= k_true[0] <= max(compat_corr) + 1e-6:
                corr_cov += 1
            if max(compat_corr) - min(compat_corr) <= two_tau:
                corr_cert += 1
        if compat_indep:
            if min(compat_indep) - 1e-6 <= k_true[0] <= max(compat_indep) + 1e-6:
                indep_cov += 1
            if max(compat_indep) - min(compat_indep) <= two_tau:
                indep_cert += 1

    return {
        "n_trials": n_trials,
        "correlated_cert_rate": round(corr_cert / n_trials, 4),
        "independent_cert_rate": round(indep_cert / n_trials, 4),
        "correlated_false_ambig_rate": round(1.0 - corr_cert / n_trials, 4),
        "independent_false_ambig_rate": round(1.0 - indep_cert / n_trials, 4),
        "correlated_coverage": round(corr_cov / n_trials, 4),
        "independent_coverage": round(indep_cov / n_trials, 4),
    }


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    modes = ["force_indep", "disp_no_total_f", "disp_with_total_f", "mixed_unilateral", "mixed_bilateral"]
    for c_val in (Fraction(0), Fraction(1, 5), Fraction(2, 5)):
        for mode in modes:
            rows.append(_eval_control_mode(mode, c_val))

    corr_sub = _eval_correlated_vs_indep_residuals(SEED)

    # Gate checks:
    # 1. disp_no_total_f is blind to stiffness (ACTIVE_NO_GO / 0% certified)
    disp_no_f_rows = [r for r in rows if r["control_mode"] == "disp_no_total_f"]
    gate_checks.append({
        "name": "disp_no_total_f_is_blind_active_nogo",
        "passed": all(r["certified_rate"] == 0.0 for r in disp_no_f_rows),
        "detail": str([r["status"] for r in disp_no_f_rows]),
    })
    # 2. force_indep and mixed_unilateral achieve certification & p >= 0
    force_c_pos = [r for r in rows if r["control_mode"] == "force_indep" and r["c"] > 0]
    mixed_uni_ok = all(r["unilateral_p_ge_0"] for r in rows if r["control_mode"] == "mixed_unilateral")
    gate_checks.append({
        "name": "force_indep_and_mixed_unilateral_valid",
        "passed": all(r["certified_rate"] >= 0.75 for r in force_c_pos) and mixed_uni_ok,
        "detail": f"mixed_unilateral_p_ge_0={mixed_uni_ok}",
    })
    # 3. Correlated residual envelope preserves 100% coverage and strictly reduces false AMBIGUOUS_NOW vs independent box
    gate_checks.append({
        "name": "correlated_envelope_reduces_false_ambig_with_full_coverage",
        "passed": (
            corr_sub["correlated_coverage"] == 1.0
            and corr_sub["correlated_false_ambig_rate"] < corr_sub["independent_false_ambig_rate"]
        ),
        "detail": str(corr_sub),
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp19_reciprocal_modes.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    all_pass = all(bool(g["passed"]) for g in gate_checks)
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_pass else "FAIL",
        seed=SEED,
        solver_versions={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        lp_calls=corr_sub["n_trials"] * 31,
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        gate_checks=gate_checks,
        inputs={"c_values": [0.0, 0.2, 0.4], "modes": modes},
        results={
            "mode_phase_rows": rows,
            "correlated_vs_independent_residuals": corr_sub,
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(
        PROJECT_ROOT,
        [PROJECT_ROOT / "src" / "v3" / "reciprocal_model.py", Path(__file__).resolve(), csv_path, rp],
        manifest_path=mp,
    )
    ok_v2, _ = verify_sha256_manifest(PROJECT_ROOT)
    if not ok_v2:
        raise RuntimeError("v2.0 frozen manifest integrity check failed!")
    return receipt, rp, csv_path


if __name__ == "__main__":
    rec, rp, cp = run_benchmark()
    print(f"[{EXP_ID}] GATE={rec.gate_status} | elapsed={rec.elapsed_seconds}s")
    for r in rec.results["mode_phase_rows"]:
        print(f"  c={r['c']:<4} {r['control_mode']:18s} | cert={r['certified_rate']} width={r['avg_k1_width']} E_mech={r['avg_E_mech']} ({r['status']})")
    print("  Correlated vs Indep:", rec.results["correlated_vs_independent_residuals"])
    print(f"  receipt={rp}")
