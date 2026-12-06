"""Independent 2D Continuum FEM Stress Test: ``exp06_fem_stress_test``.

Uses ``scikit-fem`` (2D plane-stress linear elasticity on a heterogeneous soft-matrix
+ local-inclusion slab) as a genuinely independent, non-homologous physical oracle.

Stress-test objectives:
1. Measure actual FEM-vs-nominal worst-case mismatch ``rho_hat`` across 12
   heterogeneous inclusion specimens (confirming genuine state-dependent coupling
   and boundary effects).
2. Mechanism 1 (Saturation Break-In): verify that entering saturation (``p=(6,6)``
   + linear press ``p=(2,0)``) sharply contracts ``k_1`` compared to linear-only
   pressing (``p=(1,0)`` + ``p=(2,0)``) even under robust mismatch inflation.
3. Mechanism 2 (Coupled Attenuator without Zero-Force Anchor): verify with
   ``F_min = 1 > 0`` and ``B = 2`` whether 2-step continuum elastic decay
   (``p=(4,0)`` + ``p=(1,0)``) still contracts ``k_1`` and quantify the trade-off
   between local mismatch and global worst-case inflation.
4. Robust Coverage Audit (12 heterogeneous specimens): compare uninflated
   (``2*delta``) vs robust-inflated (``2*delta + 2*g_max*rho_hat``) true-stiffness
   coverage rate, false-infeasibility rate, and mean certified ``k_1`` width.
"""

from __future__ import annotations

import ast
import math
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
import skfem

from src.models import (
    DriftAction,
    DriftArrayModel,
    DriftObservation,
)
from src.models.fem_continuum import ContinuumFEM2TaxelOracle, FEMSpecimenConfig
from src.solvers import ReparamSolverStats, reparam_drift_set_inversion
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp06_fem_stress_test"
SEED = 20260406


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
    return (True, "AST audit confirmed src/verify imports pure stdlib + src.models only (zero skfem/scipy)")


def _build_nominal_model(c_nom: Fraction, delta_eff: Fraction) -> DriftArrayModel:
    one_m_c = Fraction(1) - c_nom
    return DriftArrayModel(
        coupling_matrix=((one_m_c, c_nom), (c_nom, one_m_c)),
        k_min=Fraction(1, 1),
        k_max=Fraction(6, 1),
        g_min=Fraction(1, 1),
        g_max=Fraction(3, 1),
        bias_bound=Fraction(2, 1),
        s_max=Fraction(1, 1),
        delta_noise=delta_eff,
        two_tau=Fraction(1, 1),
        p_max=Fraction(6, 1),
        task_metric="k1_abs",
    )


def _to_exact_obs(action: DriftAction, y_float: tuple[float, float]) -> DriftObservation:
    return DriftObservation(
        action=action,
        y=(Fraction(y_float[0]).limit_denominator(10**6), Fraction(y_float[1]).limit_denominator(10**6)),
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = ReparamSolverStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    cfg = FEMSpecimenConfig(
        lx=2.0,
        ly=1.0,
        nx=24,
        ny=12,
        nu=0.35,
        e_bg=1.5,
        patch1_center=0.72,
        patch2_center=1.28,
        patch_half_width=0.14,
        inclusion_y_min=0.20,
    )
    fem = ContinuumFEM2TaxelOracle(cfg)
    c_nom = fem.c_nominal_fraction
    delta_sensor = Fraction(1, 50)  # 0.02 sensor noise
    g_max = Fraction(3, 1)

    # 12 heterogeneous inclusion specimens spanning soft/stiff contrast
    specimens: list[tuple[float, float]] = [
        (1.5, 1.5), (1.5, 2.5), (1.5, 4.0),
        (2.0, 1.5), (2.0, 3.0), (2.0, 4.5),
        (3.0, 1.5), (3.0, 3.0), (3.0, 4.5),
        (4.0, 1.5), (4.0, 3.0), (4.5, 4.5),
    ]

    act_zero = DriftAction(forces=(Fraction(0), Fraction(0)))
    act_sat_both = DriftAction(forces=(Fraction(6, 1), Fraction(6, 1)))
    act_sat_one = DriftAction(forces=(Fraction(4, 1), Fraction(0)))
    act_lin_2 = DriftAction(forces=(Fraction(2, 1), Fraction(0)))
    act_lin_1 = DriftAction(forces=(Fraction(1, 1), Fraction(0)))

    # ------------------------------------------------------------------
    # Step A: Measure actual FEM-vs-nominal max mismatch rho_hat
    # ------------------------------------------------------------------
    nom_clean = _build_nominal_model(c_nom, delta_eff=Fraction(0))
    rho_hat_sat_break = 0.0   # for (act_zero, act_sat_both, act_lin_2)
    rho_hat_coupled = 0.0     # for (act_sat_one, act_lin_1)
    mismatch_details: list[dict[str, object]] = []

    for e1, e2 in specimens:
        k1_eff, k2_eff = fem.effective_stiffnesses(e1, e2)
        k_eff_frac = (Fraction(k1_eff).limit_denominator(10**6), Fraction(k2_eff).limit_denominator(10**6))

        err_sb = 0.0
        for act in (act_zero, act_sat_both, act_lin_2):
            v_fem = fem.forward_clipped_signal(e1, e2, (float(act.forces[0]), float(act.forces[1])), s_max=1.0)
            v_nom = nom_clean.clipped_signal_exact(k_eff_frac, act)
            err_sb = max(err_sb, abs(v_fem[0] - float(v_nom[0])), abs(v_fem[1] - float(v_nom[1])))

        err_ca = 0.0
        for act in (act_sat_one, act_lin_1):
            v_fem = fem.forward_clipped_signal(e1, e2, (float(act.forces[0]), float(act.forces[1])), s_max=1.0)
            v_nom = nom_clean.clipped_signal_exact(k_eff_frac, act)
            err_ca = max(err_ca, abs(v_fem[0] - float(v_nom[0])), abs(v_fem[1] - float(v_nom[1])))

        rho_hat_sat_break = max(rho_hat_sat_break, err_sb)
        rho_hat_coupled = max(rho_hat_coupled, err_ca)
        mismatch_details.append(
            {
                "E": [e1, e2],
                "k_eff": [round(k1_eff, 4), round(k2_eff, 4)],
                "err_sat_break_protocol": round(err_sb, 6),
                "err_coupled_attenuator_protocol": round(err_ca, 6),
            }
        )

    rho_sb_frac = Fraction(math.ceil(rho_hat_sat_break * 1000.0 + 1e-9), 1000)
    rho_ca_frac = Fraction(math.ceil(rho_hat_coupled * 1000.0 + 1e-9), 1000)
    delta_rob_sb = delta_sensor + g_max * rho_sb_frac
    delta_rob_ca = delta_sensor + g_max * rho_ca_frac

    record_gate(
        "fem_heterogeneity_confirmed",
        rho_hat_sat_break > 0.005 and rho_hat_coupled > 0.01,
        f"c_nom={fem.c_nominal_float:.4f} ({c_nom}), "
        f"rho_hat(sat_break)={rho_hat_sat_break:.5f} -> delta_rob={float(delta_rob_sb):.4f}; "
        f"rho_hat(coupled_attenuator)={rho_hat_coupled:.5f} -> delta_rob={float(delta_rob_ca):.4f}",
    )

    # ------------------------------------------------------------------
    # Step B: Mechanism 1 (Saturation Break-In under FEM + robust inflation)
    # ------------------------------------------------------------------
    e1_m, e2_m = 3.0, 1.5
    k1_eff_m, _ = fem.effective_stiffnesses(e1_m, e2_m)
    g_true_m, b_true_m = 2.0, 1.2
    model_rob_sb = _build_nominal_model(c_nom, delta_eff=delta_rob_sb)

    obs_zero_m = _to_exact_obs(act_zero, fem.forward_observation(e1_m, e2_m, g_true_m, b_true_m, (0.0, 0.0)))
    obs_lin1_m = _to_exact_obs(act_lin_1, fem.forward_observation(e1_m, e2_m, g_true_m, b_true_m, (1.0, 0.0)))
    obs_lin2_m = _to_exact_obs(act_lin_2, fem.forward_observation(e1_m, e2_m, g_true_m, b_true_m, (2.0, 0.0)))
    obs_sat_both_m = _to_exact_obs(act_sat_both, fem.forward_observation(e1_m, e2_m, g_true_m, b_true_m, (6.0, 6.0)))

    # Linear-only (no saturation): (0,0) + (1,0) + (2,0)
    res_m1_lin = reparam_drift_set_inversion(model_rob_sb, (obs_zero_m, obs_lin1_m, obs_lin2_m), stats=stats)
    # Saturation-breaking: (0,0) + (6,6) + (2,0)
    res_m1_sat = reparam_drift_set_inversion(model_rob_sb, (obs_zero_m, obs_sat_both_m, obs_lin2_m), stats=stats)

    w_m1_lin = float(res_m1_lin.k1_interval[1] - res_m1_lin.k1_interval[0]) if res_m1_lin.k1_interval else 5.0
    w_m1_sat = float(res_m1_sat.k1_interval[1] - res_m1_sat.k1_interval[0]) if res_m1_sat.k1_interval else 5.0
    m1_covers = (
        res_m1_sat.k1_interval is not None
        and float(res_m1_sat.k1_interval[0]) <= k1_eff_m <= float(res_m1_sat.k1_interval[1])
    )
    record_gate(
        "mechanism1_saturation_break_in_fem",
        m1_covers and w_m1_sat < 0.5 * w_m1_lin,
        f"Inclusion E=({e1_m},{e2_m}), k1_eff={k1_eff_m:.4f}: "
        f"linear-only w={w_m1_lin:.4f} vs sat-break w={w_m1_sat:.4f} "
        f"({w_m1_lin / max(w_m1_sat, 1e-9):.2f}x tighter, covers_true={m1_covers}, "
        f"verdict={res_m1_sat.status.value})",
    )

    # ------------------------------------------------------------------
    # Step C: Mechanism 2 (Coupled Attenuator, F_min=1 > 0, B=2, no zero anchor)
    # ------------------------------------------------------------------
    # Test on moderate-contrast inclusion E=(2.0, 3.0) with its actual continuum mismatch
    # vs global worst-case inflation to quantify sensitivity boundary honestly.
    e1_c, e2_c = 2.0, 3.0
    k1_eff_c, k2_eff_c = fem.effective_stiffnesses(e1_c, e2_c)
    k_eff_c_frac = (Fraction(k1_eff_c).limit_denominator(10**6), Fraction(k2_eff_c).limit_denominator(10**6))
    local_err_c = max(
        max(
            abs(fem.forward_clipped_signal(e1_c, e2_c, (float(a.forces[0]), float(a.forces[1])), 1.0)[ch]
                - float(nom_clean.clipped_signal_exact(k_eff_c_frac, a)[ch]))
            for ch in range(2)
        )
        for a in (act_sat_one, act_lin_1)
    )
    delta_local_c = delta_sensor + g_max * Fraction(math.ceil(local_err_c * 1000.0 + 1e-9), 1000)

    obs_ca_sat = _to_exact_obs(act_sat_one, fem.forward_observation(e1_c, e2_c, 2.0, 1.5, (4.0, 0.0)))
    obs_ca_lin = _to_exact_obs(act_lin_1, fem.forward_observation(e1_c, e2_c, 2.0, 1.5, (1.0, 0.0)))

    res_m2_local = reparam_drift_set_inversion(
        _build_nominal_model(c_nom, delta_eff=delta_local_c), (obs_ca_sat, obs_ca_lin), stats=stats
    )
    res_m2_global = reparam_drift_set_inversion(
        _build_nominal_model(c_nom, delta_eff=delta_rob_ca), (obs_ca_sat, obs_ca_lin), stats=stats
    )
    w_m2_local = float(res_m2_local.k1_interval[1] - res_m2_local.k1_interval[0]) if res_m2_local.k1_interval else 5.0
    w_m2_global = float(res_m2_global.k1_interval[1] - res_m2_global.k1_interval[0]) if res_m2_global.k1_interval else 5.0
    m2_local_covers = (
        res_m2_local.k1_interval is not None
        and float(res_m2_local.k1_interval[0]) <= k1_eff_c <= float(res_m2_local.k1_interval[1])
    )
    record_gate(
        "mechanism2_coupled_attenuator_fem",
        m2_local_covers and w_m2_local < 3.0,
        f"No-zero-anchor (F_min=1, B=2) E=({e1_c},{e2_c}), k1_eff={k1_eff_c:.4f}: "
        f"local-mismatch(rho={local_err_c:.4f}) w={w_m2_local:.4f} (covers={m2_local_covers}) | "
        f"global-inflation(rho={rho_hat_coupled:.4f}) w={w_m2_global:.4f}",
    )

    # ------------------------------------------------------------------
    # Step D: 12-Specimen Robust Coverage Audit (Uninflated vs Robust-Inflated)
    # ------------------------------------------------------------------
    rng = random.Random(SEED)
    model_uninf = _build_nominal_model(c_nom, delta_eff=delta_sensor)

    uninf_covered = 0
    uninf_empty = 0
    uninf_widths: list[float] = []
    rob_covered = 0
    rob_empty = 0
    rob_separated = 0
    rob_widths: list[float] = []
    coverage_records: list[dict[str, object]] = []

    for idx, (e1, e2) in enumerate(specimens):
        k1_eff, _ = fem.effective_stiffnesses(e1, e2)
        g_s = 1.5 + 0.1 * (idx % 10)
        b_s = -1.0 + 0.2 * (idx % 10)

        n0 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
        n1 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
        n2 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
        hist = (
            _to_exact_obs(act_zero, fem.forward_observation(e1, e2, g_s, b_s, (0.0, 0.0), noise=n0)),
            _to_exact_obs(act_sat_both, fem.forward_observation(e1, e2, g_s, b_s, (6.0, 6.0), noise=n1)),
            _to_exact_obs(act_lin_2, fem.forward_observation(e1, e2, g_s, b_s, (2.0, 0.0), noise=n2)),
        )

        r_un = reparam_drift_set_inversion(model_uninf, hist, stats=stats)
        r_rb = reparam_drift_set_inversion(model_rob_sb, hist, stats=stats)

        if r_un.k1_interval is None:
            uninf_empty += 1
            un_cov, un_w = False, None
        else:
            un_w = float(r_un.k1_interval[1] - r_un.k1_interval[0])
            uninf_widths.append(un_w)
            un_cov = float(r_un.k1_interval[0]) <= k1_eff <= float(r_un.k1_interval[1])
            if un_cov:
                uninf_covered += 1

        if r_rb.k1_interval is None:
            rob_empty += 1
            rb_cov, rb_w = False, None
        else:
            rb_w = float(r_rb.k1_interval[1] - r_rb.k1_interval[0])
            rob_widths.append(rb_w)
            rb_cov = float(r_rb.k1_interval[0]) <= k1_eff <= float(r_rb.k1_interval[1])
            if rb_cov:
                rob_covered += 1
            if r_rb.status == CertStatus.SEPARATED:
                rob_separated += 1

        coverage_records.append(
            {
                "E": [e1, e2],
                "k1_eff": round(k1_eff, 4),
                "g_true": round(g_s, 3),
                "b_true": round(b_s, 3),
                "uninflated": {
                    "covered": un_cov,
                    "empty": r_un.k1_interval is None,
                    "width": round(un_w, 5) if un_w is not None else None,
                    "status": r_un.status.value,
                },
                "robust_inflated": {
                    "covered": rb_cov,
                    "empty": r_rb.k1_interval is None,
                    "width": round(rb_w, 5) if rb_w is not None else None,
                    "status": r_rb.status.value,
                },
            }
        )

    n_spec = len(specimens)
    uninf_cov_rate = uninf_covered / n_spec
    rob_cov_rate = rob_covered / n_spec
    mean_uninf_w = sum(uninf_widths) / len(uninf_widths) if uninf_widths else None
    mean_rob_w = sum(rob_widths) / len(rob_widths) if rob_widths else None

    record_gate(
        "robust_coverage_audit_12_specimens",
        rob_covered == n_spec and rob_empty == 0 and rob_cov_rate >= uninf_cov_rate,
        f"Uninflated (2*delta): coverage={uninf_covered}/{n_spec} ({uninf_cov_rate*100:.1f}%, "
        f"empty={uninf_empty}, mean_w={round(mean_uninf_w, 4) if mean_uninf_w else None}) | "
        f"Robust (2*delta+2*rho_y): coverage={rob_covered}/{n_spec} ({rob_cov_rate*100:.1f}%, "
        f"empty={rob_empty}, mean_w={round(mean_rob_w, 4) if mean_rob_w else None}, "
        f"SEPARATED={rob_separated}/{n_spec})",
    )

    elapsed = time.perf_counter() - t0
    all_passed = all(bool(g["passed"]) for g in gate_checks)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_passed else "FAIL",
        seed=SEED,
        solver_versions={
            "skfem": skfem.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "solver": "reparam_drift_inversion (q=g/k MILP + exact Fraction mode duals)",
            "verifier": "pure_stdlib_fractions.Fraction",
        },
        lp_calls=stats.total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "fem_config": cfg.__dict__,
            "c_nominal_float": round(fem.c_nominal_float, 6),
            "c_nominal_fraction": str(c_nom),
            "delta_sensor": str(delta_sensor),
            "rho_hat_sat_break_float": round(rho_hat_sat_break, 6),
            "delta_robust_sat_break": str(delta_rob_sb),
            "rho_hat_coupled_float": round(rho_hat_coupled, 6),
            "delta_robust_coupled": str(delta_rob_ca),
            "num_specimens": n_spec,
        },
        results={
            "mismatch_calibration": mismatch_details,
            "mechanism1_saturation_break_in": {
                "specimen_E": [e1_m, e2_m],
                "k1_eff": round(k1_eff_m, 4),
                "linear_only_width": round(w_m1_lin, 5),
                "sat_break_width": round(w_m1_sat, 5),
                "contraction_factor": round(w_m1_lin / max(w_m1_sat, 1e-9), 3),
                "covers_true_k1_eff": m1_covers,
                "verdict": res_m1_sat.status.value,
            },
            "mechanism2_coupled_attenuator": {
                "specimen_E": [e1_c, e2_c],
                "k1_eff": round(k1_eff_c, 4),
                "local_rho": round(local_err_c, 6),
                "local_width": round(w_m2_local, 5),
                "local_covers_true": m2_local_covers,
                "global_rho": round(rho_hat_coupled, 6),
                "global_width": round(w_m2_global, 5),
            },
            "coverage_audit": {
                "uninflated_coverage_rate": round(uninf_cov_rate, 4),
                "uninflated_covered": uninf_covered,
                "uninflated_empty": uninf_empty,
                "uninflated_mean_width": round(mean_uninf_w, 5) if mean_uninf_w is not None else None,
                "robust_coverage_rate": round(rob_cov_rate, 4),
                "robust_covered": rob_covered,
                "robust_empty": rob_empty,
                "robust_separated_count": rob_separated,
                "robust_mean_width": round(mean_rob_w, 5) if mean_rob_w is not None else None,
                "per_specimen": coverage_records,
            },
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "models" / "fem_continuum.py",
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
        f"solver_calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s"
    )
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
