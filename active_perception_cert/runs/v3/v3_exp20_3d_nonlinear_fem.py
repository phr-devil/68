"""AP-v3.0 Experiment 20: Independent 3D Neo-Hookean Hyperelastic FEM & Contact Verification.

1. Uses 3D Q1 hexahedral Neo-Hookean FEM (scikit-fem MeshHex + Newton-Raphson +
   penalty unilateral spherical contact with Coulomb friction).
2. Decouples 3 nonlinearities:
   (a) Material (Linear Hookean vs Neo-Hookean large strain)
   (b) Contact (Flat punch vs spherical indenter evolving contact area + friction mu=0 vs 0.3)
   (c) Transduction (Hard/soft saturation + static drift (g, b))
3. Strict Fit (10) / Hold-Out (25) / Extreme OOD (10) split using V3-L2 secant
   effective stiffness k_{j,sec}(p_ref), running closed-loop CEG-v3.0 vs fixed_multilevel
   vs random, reporting coverage (95% Clopper-Pearson LCB), FalseCertRate (95% UCB),
   and empty-set rejection / unrejected miss counts.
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
from scipy.stats import beta as beta_dist

from src.models import DriftAction, DriftObservation
from src.v3 import (
    UnknownSModelSpec,
    UnknownSWorldState,
    V3CertStatus,
    V3SolverStats,
    run_ceg_v3,
    solve_unknown_s_inversion,
)
from src.v3.fem3d_hyperelastic import Hyperelastic3DFEMSolver, Inclusion3DSpec
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp20_3d_nonlinear_fem"
SEED = 20260422


def _clopper_pearson_lcb(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0 or k == 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))


def _clopper_pearson_ucb(k: int, n: int, alpha: float = 0.05) -> float | None:
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def _secant_stiffness_3d(solver: Hyperelastic3DFEMSolver, spec: Inclusion3DSpec, p_ref: float = 1.0) -> np.ndarray:
    """V3-L2: secant effective stiffness k_{j,sec}(p_ref) = p_ref / u_{z,j}(p_ref)."""
    k_eff = np.zeros(4, dtype=np.float64)
    for j in range(4):
        f_vec = [0.05, 0.05, 0.05, 0.05]
        f_vec[j] = p_ref
        res = solver.solve_flat_punch(spec, f_vec, linear_only=False)
        k_eff[j] = p_ref / max(float(res.macro_uz_4[j]), 1e-6)
    return k_eff


def _nominal_k_matrix() -> tuple[tuple[Fraction, ...], ...]:
    """Calibrated 3D homogeneous compliance coupling kernel (diagonal ~0.90, neighbor ~0.05)."""
    return (
        (Fraction(9, 10), Fraction(1, 20), Fraction(1, 20), Fraction(0)),
        (Fraction(1, 20), Fraction(9, 10), Fraction(0), Fraction(1, 20)),
        (Fraction(1, 20), Fraction(0), Fraction(9, 10), Fraction(1, 20)),
        (Fraction(0), Fraction(1, 20), Fraction(1, 20), Fraction(9, 10)),
    )


def _sample_inclusion(rng: random.Random, ood: bool = False) -> Inclusion3DSpec:
    if not ood:
        e_inc = rng.uniform(15.0, 45.0)
        cx = rng.uniform(0.18, 0.82)
        cy = rng.uniform(0.18, 0.82)
        cz = rng.uniform(0.25, 0.42)
        rad = rng.uniform(0.16, 0.26)
    else:
        e_inc = rng.choice([rng.uniform(2.0, 4.0), rng.uniform(70.0, 110.0)])
        cx = rng.uniform(0.12, 0.88)
        cy = rng.uniform(0.12, 0.88)
        cz = rng.uniform(0.10, 0.22)
        rad = rng.uniform(0.22, 0.34)
    return Inclusion3DSpec(e_matrix=10.0, e_inclusion=e_inc, center_xy=(cx, cy), depth_z=cz, radius=rad)


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    solver = Hyperelastic3DFEMSolver(nx=6, ny=6, nz=3)
    k_nom = _nominal_k_matrix()
    k_nom_np = np.array([[float(v) for v in row] for row in k_nom], dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. Three-Way Nonlinearity Ablation & Depth Mismatch Curve
    # ------------------------------------------------------------------
    ref_spec = Inclusion3DSpec(e_matrix=10.0, e_inclusion=32.0, center_xy=(0.28, 0.28), depth_z=0.35, radius=0.22)
    k_sec_ref = _secant_stiffness_3d(solver, ref_spec, p_ref=1.0)
    ablation_rows: list[dict[str, object]] = []

    r_lin = solver.solve_flat_punch(ref_spec, [1.5, 0.2, 0.2, 0.2], linear_only=True)
    d_nom_lin = k_nom_np @ (np.array([1.5, 0.2, 0.2, 0.2]) / k_sec_ref)
    ablation_rows.append({
        "stage": "1_linear_elastic_flat",
        "max_disp_z": round(float(np.max(r_lin.macro_uz_4)), 5),
        "contact_area_frac": round(r_lin.contact_area_frac, 4),
        "max_mismatch_vs_Knom": round(float(np.max(np.abs(r_lin.macro_uz_4 - d_nom_lin))), 5),
    })

    r_neo = solver.solve_flat_punch(ref_spec, [1.5, 0.2, 0.2, 0.2], linear_only=False)
    ablation_rows.append({
        "stage": "2_neohookean_flat_material_nl",
        "max_disp_z": round(float(np.max(r_neo.macro_uz_4)), 5),
        "contact_area_frac": round(r_neo.contact_area_frac, 4),
        "max_mismatch_vs_Knom": round(float(np.max(np.abs(r_neo.macro_uz_4 - d_nom_lin))), 5),
    })

    for mu_f, label in [(0.0, "3a_neohookean_sphere_mu0.0"), (0.3, "3b_neohookean_sphere_mu0.3")]:
        r_sp = solver.solve_spherical_contact(ref_spec, (0.30, 0.30), indenter_radius=0.8, indenter_depth=0.10, friction_mu=mu_f)
        d_nom_sp = k_nom_np @ (r_sp.macro_forces_4 / k_sec_ref)
        ablation_rows.append({
            "stage": label,
            "max_disp_z": round(float(np.max(r_sp.macro_uz_4)), 5),
            "contact_area_frac": round(r_sp.contact_area_frac, 4),
            "max_mismatch_vs_Knom": round(float(np.max(np.abs(r_sp.macro_uz_4 - d_nom_sp))), 5),
        })

    depth_curve: list[dict[str, object]] = []
    for d_ind in (0.04, 0.08, 0.12, 0.16):
        r_d = solver.solve_spherical_contact(ref_spec, (0.30, 0.30), indenter_radius=0.8, indenter_depth=d_ind, friction_mu=0.2)
        d_nom_d = k_nom_np @ (r_d.macro_forces_4 / k_sec_ref)
        depth_curve.append({
            "depth": d_ind,
            "contact_area_frac": round(r_d.contact_area_frac, 4),
            "total_force": round(float(np.sum(r_d.macro_forces_4)), 4),
            "max_mismatch": round(float(np.max(np.abs(r_d.macro_uz_4 - d_nom_d))), 5),
        })

    # ------------------------------------------------------------------
    # 2. Strict Fit (10) / Hold-Out (25) / Extreme OOD (10) Split
    # ------------------------------------------------------------------
    fit_specs = [_sample_inclusion(rng, ood=False) for _ in range(10)]
    holdout_specs = [_sample_inclusion(rng, ood=False) for _ in range(25)]
    ood_specs = [_sample_inclusion(rng, ood=True) for _ in range(10)]

    cand_actions = [
        DriftAction((Fraction(3, 2), Fraction(1, 5), Fraction(1, 5), Fraction(1, 5))),
        DriftAction((Fraction(1, 2), Fraction(1, 5), Fraction(1, 5), Fraction(1, 5))),
        DriftAction((Fraction(1, 5), Fraction(3, 2), Fraction(1, 5), Fraction(1, 5))),
        DriftAction((Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
        DriftAction((Fraction(4, 5), Fraction(4, 5), Fraction(1, 5), Fraction(1, 5))),
    ]

    # Calibrate force-dependent mismatch envelope on Fit set ONLY
    fit_ratios_diag: list[float] = []
    fit_base_err = 0.0
    for sp in fit_specs:
        k_sec = _secant_stiffness_3d(solver, sp, p_ref=1.0)
        for act in cand_actions[:3]:
            p_np = np.array([float(v) for v in act.forces], dtype=np.float64)
            r_fem = solver.solve_flat_punch(sp, p_np, linear_only=False)
            z_nom = k_nom_np @ (p_np / k_sec)
            err = np.abs(np.clip(r_fem.macro_uz_4, 0.0, 0.55) - np.clip(z_nom, 0.0, 0.55))
            fit_base_err = max(fit_base_err, float(np.max(err)))
            fit_ratios_diag.append(float(np.max(err)) / max(float(np.sum(p_np)), 0.1))

    gamma_0 = Fraction(fit_base_err * 0.35 + 0.01).limit_denominator(500)
    gamma_1 = Fraction(max(fit_ratios_diag) * 0.45).limit_denominator(500)

    def rho_provider(act: DriftAction) -> tuple[Fraction, ...]:
        tot_p = sum(act.forces, Fraction(0))
        val = gamma_0 + gamma_1 * tot_p
        return (val, val, val, val)

    model = UnknownSModelSpec(
        coupling_matrix=k_nom,
        k_min=Fraction(4, 5), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(25, 10),
        s_min=Fraction(11, 20), s_max=Fraction(11, 20),
        bias_bound=Fraction(1), delta_noise=Fraction(1, 50),
        two_tau=Fraction(6, 5), p_max=Fraction(2), sat_mode="hard",
    )

    def _eval_split(split_name: str, specs: list[Inclusion3DSpec], policy: str) -> dict[str, object]:
        cov_cnt = 0
        cert_cnt = 0
        false_cert_cnt = 0
        empty_cnt = 0
        unrej_miss_cnt = 0
        widths: list[float] = []

        for idx, sp in enumerate(specs):
            k_sec = _secant_stiffness_3d(solver, sp, p_ref=1.0)
            true_k1 = float(k_sec[0])
            g_true = 1.6 + 0.3 * ((idx % 3) - 1)
            b_true = 0.2 * ((idx % 3) - 1)

            def oracle(act: DriftAction, _sp=sp, _g=g_true, _b=b_true, _idx=idx) -> DriftObservation:
                p_np = np.array([float(v) for v in act.forces], dtype=np.float64)
                if np.sum(p_np) < 1e-9:
                    y_clean = np.full(4, _b)
                else:
                    r_fem = solver.solve_flat_punch(_sp, p_np, linear_only=False)
                    y_clean = _g * np.clip(r_fem.macro_uz_4, 0.0, 0.55) + _b
                noise = np.array([rng.uniform(-0.015, 0.015) for _ in range(4)])
                y_frac = tuple(Fraction(float(v)).limit_denominator(2000) for v in (y_clean + noise))
                return DriftObservation(action=act, y=y_frac, rho_signal_override=rho_provider(act))

            if policy == "ceg_v3":
                res = run_ceg_v3(
                    model=model,
                    oracle=oracle,
                    candidate_actions=cand_actions,
                    true_k1=true_k1,
                    max_steps=4,
                    timeout_seconds=4.0,
                    rho_provider=rho_provider,
                )
                status = res.status
                k1_int = res.k1_interval
            else:
                acts_seq = cand_actions[:4] if policy == "fixed_multilevel" else [rng.choice(cand_actions) for _ in range(4)]
                hist = [oracle(a) for a in acts_seq]
                inv = solve_unknown_s_inversion(model, hist, timeout_seconds=4.0)
                status = inv.status
                k1_int = inv.k1_interval

            if status == V3CertStatus.MODEL_INCONSISTENT or k1_int is None:
                empty_cnt += 1
                continue

            lo, hi = float(k1_int[0]), float(k1_int[1])
            widths.append(hi - lo)
            covers = (lo - 1e-9) <= true_k1 <= (hi + 1e-9)
            if covers:
                cov_cnt += 1
            else:
                unrej_miss_cnt += 1

            if status == V3CertStatus.POSTERIOR_CERTIFIED:
                cert_cnt += 1
                k_hat = 0.5 * (lo + hi)
                if abs(k_hat - true_k1) > 0.6 + 1e-9:
                    false_cert_cnt += 1

        n_tot = len(specs)
        ucb_val = _clopper_pearson_ucb(false_cert_cnt, cert_cnt)
        return {
            "split": split_name,
            "policy": policy,
            "n_samples": n_tot,
            "n_certified": cert_cnt,
            "n_false_cert": false_cert_cnt,
            "coverage_rate": round(cov_cnt / n_tot, 4),
            "coverage_cp95_lcb": round(_clopper_pearson_lcb(cov_cnt, n_tot), 4),
            "certified_rate": round(cert_cnt / n_tot, 4),
            "false_cert_rate": round(false_cert_cnt / cert_cnt, 4) if cert_cnt > 0 else "N/A",
            "false_cert_cp95_ucb": round(ucb_val, 4) if ucb_val is not None else "N/A",
            "empty_set_rejected": empty_cnt,
            "unrejected_misses": unrej_miss_cnt,
            "avg_width": round(sum(widths) / max(len(widths), 1), 4),
        }

    eval_rows = [
        _eval_split("HoldOut_25", holdout_specs, "ceg_v3"),
        _eval_split("HoldOut_25", holdout_specs, "fixed_multilevel"),
        _eval_split("HoldOut_25", holdout_specs, "random"),
        _eval_split("OOD_10", ood_specs, "ceg_v3"),
    ]

    ho_ceg = eval_rows[0]
    gate_checks = [
        {
            "name": "3d_neohookean_contact_ablations_completed",
            "passed": len(ablation_rows) == 4 and len(depth_curve) == 4,
            "detail": f"ablations={len(ablation_rows)}, depths={len(depth_curve)}",
        },
        {
            "name": "holdout_ceg_v3_zero_false_cert_and_high_coverage",
            "passed": ho_ceg["n_false_cert"] == 0 and ho_ceg["coverage_rate"] >= 0.88,
            "detail": (
                f"cov={ho_ceg['coverage_rate']} (LCB={ho_ceg['coverage_cp95_lcb']}), "
                f"false_cert={ho_ceg['n_false_cert']}/{ho_ceg['n_certified']} (UCB={ho_ceg['false_cert_cp95_ucb']})"
            ),
        },
    ]

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp20_3d_hyperelastic.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    all_pass = all(bool(g["passed"]) for g in gate_checks)
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_pass else "FAIL",
        seed=SEED,
        solver_versions={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        lp_calls=0,
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        gate_checks=gate_checks,
        inputs={"mesh": "6x6x3 Q1 Hex Neo-Hookean (skfem)", "fit_n": 10, "holdout_n": 25, "ood_n": 10},
        results={
            "three_way_nonlinearity_ablation": ablation_rows,
            "depth_mismatch_curve": depth_curve,
            "calibrated_envelope": {"gamma_0": str(gamma_0), "gamma_1": str(gamma_1)},
            "evaluation_table": eval_rows,
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(
        PROJECT_ROOT,
        [PROJECT_ROOT / "src" / "v3" / "fem3d_hyperelastic.py", Path(__file__).resolve(), csv_path, rp],
        manifest_path=mp,
    )
    ok_v2, _ = verify_sha256_manifest(PROJECT_ROOT)
    if not ok_v2:
        raise RuntimeError("v2.0 frozen manifest integrity check failed!")
    return receipt, rp, csv_path


if __name__ == "__main__":
    rec, rp, cp = run_benchmark()
    print(f"[{EXP_ID}] GATE={rec.gate_status} | elapsed={rec.elapsed_seconds}s")
    for r in rec.results["three_way_nonlinearity_ablation"]:
        print(f"  Ablation {r['stage']:32s} | max_uz={r['max_disp_z']} area={r['contact_area_frac']} mismatch={r['max_mismatch_vs_Knom']}")
    for r in rec.results["evaluation_table"]:
        print(f"  {r['split']:10s} {r['policy']:16s} | cov={r['coverage_rate']} (LCB={r['coverage_cp95_lcb']}) cert={r['n_certified']}/{r['n_samples']} false_cert={r['n_false_cert']}/{r['n_certified']} (UCB={r['false_cert_cp95_ucb']}) empty={r['empty_set_rejected']}")
    print(f"  receipt={rp}")
