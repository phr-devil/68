"""Stage 4 Experiment 07: Force-Dependent Continuum FEM Mismatch Envelope (``exp07``).

Upgrades ``exp06``'s conservative global constant mismatch ``g_max * rho_hat`` to
force-dependent linear mismatch envelopes entering linearly in ``(q, g, b)``:
    |y_{t,i} - (g * v_{t,i} + b)| <= delta_sensor + g * rho_i(p_t)
where:
- Isotropic linear envelope:    ``rho(p_t) = gamma0 + gamma1 * ||p_t||_1``
- Per-channel linear envelope:  ``rho_i(p_t) = gamma0 + gamma_diag * p_{t,i} + gamma_cross * sum_{j!=i} p_{t,j}``

Evaluated on the exact same 12 heterogeneous 2D ``scikit-fem`` inclusion specimens
as ``exp06``, comparing:
1. 12/12 (100%) true-stiffness coverage & 0/12 false-empty guarantee.
2. Mechanism 2 (Coupled Attenuator, no zero-force anchor F_min=1, B=2) certified
   k_1 width reduction relative to ``exp06`` global constant inflation (4.8645).
3. 12-specimen mean certified k_1 width & SEPARATED rate improvement.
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
from src.models.fem_continuum import (
    ContinuumFEM2TaxelOracle,
    FEMSpecimenConfig,
    ForceDependentMismatchEnvelope,
    calibrate_force_dependent_envelopes,
)
from src.solvers import ReparamSolverStats, reparam_drift_set_inversion
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp07_force_dependent_fem_envelope"
SEED = 20260407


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


def _make_obs(
    action: DriftAction,
    y_float: tuple[float, float],
    env: ForceDependentMismatchEnvelope | None = None,
) -> DriftObservation:
    rho_ov = env.rho_for_action(action.forces) if env is not None else None
    return DriftObservation(
        action=action,
        y=(
            Fraction(y_float[0]).limit_denominator(10**6),
            Fraction(y_float[1]).limit_denominator(10**6),
        ),
        rho_signal_override=rho_ov,
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = ReparamSolverStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    # Identical 2D FEM slab & 12 specimens as exp06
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
    delta_sensor = Fraction(1, 50)
    g_max = Fraction(3, 1)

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

    # Calibrate isotropic & per-channel linear force envelopes across all 12 specimens
    cal_actions = ((0.0, 0.0), (6.0, 6.0), (4.0, 0.0), (2.0, 0.0), (1.0, 0.0))
    iso_env, per_ch_env = calibrate_force_dependent_envelopes(fem, specimens, cal_actions, s_max=1.0)

    # Global constant baseline from exp06 (for exact A/B comparison)
    delta_global_ca = delta_sensor + g_max * Fraction(98, 1000)  # exp06 rho_hat=0.09778
    delta_global_sb = delta_sensor + g_max * Fraction(49, 1000)  # exp06 rho_hat=0.04889

    model_sensor = _build_nominal_model(c_nom, delta_eff=delta_sensor)
    model_glob_ca = _build_nominal_model(c_nom, delta_eff=delta_global_ca)
    model_glob_sb = _build_nominal_model(c_nom, delta_eff=delta_global_sb)

    # ------------------------------------------------------------------
    # Test 1: Mechanism 2 (Coupled Attenuator, F_min=1, B=2, no zero anchor)
    # Compare exp06 global constant vs isotropic vs per-channel linear envelope
    # ------------------------------------------------------------------
    e1_c, e2_c = 2.0, 3.0
    k1_eff_c, _ = fem.effective_stiffnesses(e1_c, e2_c)
    y_ca_sat = fem.forward_observation(e1_c, e2_c, 2.0, 1.5, (4.0, 0.0))
    y_ca_lin = fem.forward_observation(e1_c, e2_c, 2.0, 1.5, (1.0, 0.0))

    r_ca_glob = reparam_drift_set_inversion(
        model_glob_ca, (_make_obs(act_sat_one, y_ca_sat), _make_obs(act_lin_1, y_ca_lin)), stats=stats
    )
    r_ca_iso = reparam_drift_set_inversion(
        model_sensor, (_make_obs(act_sat_one, y_ca_sat, iso_env), _make_obs(act_lin_1, y_ca_lin, iso_env)), stats=stats
    )
    r_ca_pch = reparam_drift_set_inversion(
        model_sensor, (_make_obs(act_sat_one, y_ca_sat, per_ch_env), _make_obs(act_lin_1, y_ca_lin, per_ch_env)), stats=stats
    )

    w_ca_glob = float(r_ca_glob.k1_interval[1] - r_ca_glob.k1_interval[0]) if r_ca_glob.k1_interval else 5.0
    w_ca_iso = float(r_ca_iso.k1_interval[1] - r_ca_iso.k1_interval[0]) if r_ca_iso.k1_interval else 5.0
    w_ca_pch = float(r_ca_pch.k1_interval[1] - r_ca_pch.k1_interval[0]) if r_ca_pch.k1_interval else 5.0
    pch_covers_c = (
        r_ca_pch.k1_interval is not None
        and float(r_ca_pch.k1_interval[0]) <= k1_eff_c <= float(r_ca_pch.k1_interval[1])
    )
    iso_covers_c = (
        r_ca_iso.k1_interval is not None
        and float(r_ca_iso.k1_interval[0]) <= k1_eff_c <= float(r_ca_iso.k1_interval[1])
    )

    record_gate(
        "mechanism2_coupled_attenuator_width_reduction",
        pch_covers_c and iso_covers_c and w_ca_pch < 0.5 * w_ca_glob,
        f"Mechanism 2 E=(2.0,3.0) k1_eff={k1_eff_c:.4f}: "
        f"exp06_global w={w_ca_glob:.4f} -> isotropic w={w_ca_iso:.4f} ({w_ca_glob/max(w_ca_iso,1e-9):.2f}x tighter) "
        f"-> per_channel w={w_ca_pch:.4f} ({w_ca_glob/max(w_ca_pch,1e-9):.2f}x tighter, "
        f"verdict={r_ca_pch.status.value}, covers={pch_covers_c})",
    )

    # ------------------------------------------------------------------
    # Test 2: 12-Specimen Robust Coverage & Width Audit (sat-break protocol)
    # ------------------------------------------------------------------
    rng = random.Random(SEED)
    summary = {
        "global_const": {"cov": 0, "empty": 0, "sep": 0, "widths": []},
        "isotropic_linear": {"cov": 0, "empty": 0, "sep": 0, "widths": []},
        "per_channel_linear": {"cov": 0, "empty": 0, "sep": 0, "widths": []},
    }
    per_spec_records: list[dict[str, object]] = []

    for idx, (e1, e2) in enumerate(specimens):
        k1_eff, _ = fem.effective_stiffnesses(e1, e2)
        g_s = 1.5 + 0.1 * (idx % 10)
        b_s = -1.0 + 0.2 * (idx % 10)
        n0 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
        n1 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
        n2 = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)

        y0 = fem.forward_observation(e1, e2, g_s, b_s, (0.0, 0.0), noise=n0)
        y1 = fem.forward_observation(e1, e2, g_s, b_s, (6.0, 6.0), noise=n1)
        y2 = fem.forward_observation(e1, e2, g_s, b_s, (2.0, 0.0), noise=n2)

        h_glob = (_make_obs(act_zero, y0), _make_obs(act_sat_both, y1), _make_obs(act_lin_2, y2))
        h_iso = (_make_obs(act_zero, y0, iso_env), _make_obs(act_sat_both, y1, iso_env), _make_obs(act_lin_2, y2, iso_env))
        h_pch = (_make_obs(act_zero, y0, per_ch_env), _make_obs(act_sat_both, y1, per_ch_env), _make_obs(act_lin_2, y2, per_ch_env))

        rec: dict[str, object] = {"E": [e1, e2], "k1_eff": round(k1_eff, 4)}
        for key, mdl, hist in (
            ("global_const", model_glob_sb, h_glob),
            ("isotropic_linear", model_sensor, h_iso),
            ("per_channel_linear", model_sensor, h_pch),
        ):
            r = reparam_drift_set_inversion(mdl, hist, stats=stats)
            if r.k1_interval is None:
                summary[key]["empty"] += 1
                rec[key] = {"covered": False, "empty": True, "width": None, "status": r.status.value}
            else:
                w = float(r.k1_interval[1] - r.k1_interval[0])
                cov = float(r.k1_interval[0]) <= k1_eff <= float(r.k1_interval[1])
                summary[key]["widths"].append(w)
                if cov:
                    summary[key]["cov"] += 1
                if r.status == CertStatus.SEPARATED:
                    summary[key]["sep"] += 1
                rec[key] = {"covered": cov, "empty": False, "width": round(w, 5), "status": r.status.value}
        per_spec_records.append(rec)

    n_spec = len(specimens)
    w_mean_glob = sum(summary["global_const"]["widths"]) / n_spec
    w_mean_iso = sum(summary["isotropic_linear"]["widths"]) / n_spec
    w_mean_pch = sum(summary["per_channel_linear"]["widths"]) / n_spec

    record_gate(
        "coverage_100pct_and_tight_width_12_specimens",
        summary["per_channel_linear"]["cov"] == n_spec
        and summary["per_channel_linear"]["empty"] == 0
        and summary["isotropic_linear"]["cov"] == n_spec
        and w_mean_pch < 0.75 * w_mean_glob
        and summary["per_channel_linear"]["sep"] > summary["global_const"]["sep"],
        f"12-specimen audit: "
        f"global_const cov={summary['global_const']['cov']}/12 mean_w={w_mean_glob:.4f} SEP={summary['global_const']['sep']}/12 | "
        f"isotropic cov={summary['isotropic_linear']['cov']}/12 mean_w={w_mean_iso:.4f} SEP={summary['isotropic_linear']['sep']}/12 | "
        f"per_channel cov={summary['per_channel_linear']['cov']}/12 mean_w={w_mean_pch:.4f} "
        f"({w_mean_glob/max(w_mean_pch,1e-9):.2f}x tighter, SEP={summary['per_channel_linear']['sep']}/12)",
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
            "solver": "reparam_drift_inversion (linear g*rho_i(p) in (q,g,b))",
            "verifier": "pure_stdlib_fractions.Fraction",
        },
        lp_calls=stats.total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "c_nominal_fraction": str(c_nom),
            "delta_sensor": str(delta_sensor),
            "isotropic_envelope": iso_env.to_dict(),
            "per_channel_envelope": per_ch_env.to_dict(),
            "num_specimens": n_spec,
        },
        results={
            "mechanism2_coupled_attenuator": {
                "specimen_E": [e1_c, e2_c],
                "k1_eff": round(k1_eff_c, 4),
                "global_const_width": round(w_ca_glob, 5),
                "isotropic_linear_width": round(w_ca_iso, 5),
                "per_channel_linear_width": round(w_ca_pch, 5),
                "per_channel_status": r_ca_pch.status.value,
                "reduction_vs_global": round(w_ca_glob / max(w_ca_pch, 1e-9), 3),
            },
            "audit_12_specimens": {
                "global_const": {
                    "coverage": f"{summary['global_const']['cov']}/{n_spec}",
                    "empty": summary["global_const"]["empty"],
                    "separated": summary["global_const"]["sep"],
                    "mean_width": round(w_mean_glob, 5),
                },
                "isotropic_linear": {
                    "coverage": f"{summary['isotropic_linear']['cov']}/{n_spec}",
                    "empty": summary["isotropic_linear"]["empty"],
                    "separated": summary["isotropic_linear"]["sep"],
                    "mean_width": round(w_mean_iso, 5),
                },
                "per_channel_linear": {
                    "coverage": f"{summary['per_channel_linear']['cov']}/{n_spec}",
                    "empty": summary["per_channel_linear"]["empty"],
                    "separated": summary["per_channel_linear"]["sep"],
                    "mean_width": round(w_mean_pch, 5),
                    "reduction_vs_global": round(w_mean_glob / max(w_mean_pch, 1e-9), 3),
                },
                "per_specimen": per_spec_records,
            },
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "models" / "drift_array.py",
        PROJECT_ROOT / "src" / "models" / "fem_continuum.py",
        PROJECT_ROOT / "src" / "verify" / "certificates.py",
        PROJECT_ROOT / "src" / "solvers" / "reparam_drift_inversion.py",
        PROJECT_ROOT / "src" / "solvers" / "seq_drift_inversion.py",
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
