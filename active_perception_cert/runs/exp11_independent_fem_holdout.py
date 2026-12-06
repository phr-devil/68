"""Stage 6 Experiment 11: Independent 3-Split 2D Continuum FEM Hold-Out & OOD Stress Test.

Eliminates circular validation via strict zero-leakage 3-way data splitting:
1. Fit Set (20 specimens): ONLY used to calibrate per-channel linear force
   envelope (gamma0, gamma_diag, gamma_cross). Excluded from all test metrics.
2. Independent Hold-Out Test Set (60 unseen inclusions): unseen inclusion
   locations, widths, depths, and stiffness combinations within the nominal
   domain. Fixed calibrated envelope; reports empirical k1_eff coverage rate,
   one-sided 95% exact Clopper-Pearson lower confidence bound, empty rate,
   SEPARATED rate, and mean k_1 width.
3. Out-of-Distribution (OOD) Challenge Set (20 extreme specimens): stiffness
   contrasts and bridging/surface-flush geometries beyond the fit distribution,
   honestly reporting coverage degradation and empty/abstention rate.

Explicit Ground-Truth Extraction Definition:
    2D plane-stress Navier-Cauchy PDE on [0, 2] x [0, 1] (nu=0.35, E_bg=1.5),
    bottom boundary y=0 clamped, lateral sides free, uniform vertical traction
    over contact patches [x_c - hw, x_c + hw] (x_c1=0.72, x_c2=1.28, hw=0.14).
    Normalized compliance C_norm = C_FEM / norm_scale (norm_scale calibrated at
    homogeneous E=E_bg). Ground-truth effective stiffness:
        k_{j,eff} = (1 - c_nom) / C_norm_{jj}.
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
import scipy.stats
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
    InclusionBox,
    compliance_matrix_with_inclusions,
    effective_stiffnesses_from_c_norm,
    forward_observation_from_c_norm,
)
from src.solvers import ReparamSolverStats, reparam_drift_set_inversion
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp11_independent_fem_holdout"
SEED = 20260411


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


def _clopper_pearson_one_sided_lower_95(k: int, n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson lower confidence bound for Binomial(n, p)."""
    if k <= 0:
        return 0.0
    if k >= n:
        return float(0.05 ** (1.0 / n))
    return float(scipy.stats.beta.ppf(0.05, k, n - k + 1))


def _sample_in_dist_specimens(
    count: int, seed: int
) -> list[tuple[tuple[InclusionBox, ...], float, float]]:
    """Sample diverse 2-region rectangular inclusions within nominal domain."""
    rng = random.Random(seed)
    out: list[tuple[tuple[InclusionBox, ...], float, float]] = []
    for _ in range(count):
        # Region 1 inclusion under/near patch1 (center 0.72)
        c1 = rng.uniform(0.58, 0.86)
        hw1 = rng.uniform(0.20, 0.36)
        ymin1 = rng.uniform(0.18, 0.45)
        e1 = rng.uniform(1.5, 4.2)

        # Region 2 inclusion under/near patch2 (center 1.28)
        c2 = rng.uniform(1.14, 1.42)
        hw2 = rng.uniform(0.20, 0.36)
        ymin2 = rng.uniform(0.18, 0.45)
        e2 = rng.uniform(1.5, 4.2)

        inc1 = InclusionBox(max(0.15, c1 - hw1), min(0.98, c1 + hw1), ymin1, 1.0, e1)
        inc2 = InclusionBox(max(1.02, c2 - hw2), min(1.85, c2 + hw2), ymin2, 1.0, e2)
        g = rng.uniform(1.4, 2.8)
        b = rng.uniform(-1.5, 1.5)
        out.append(((inc1, inc2), g, b))
    return out


def _sample_ood_specimens(
    count: int, seed: int
) -> list[tuple[tuple[InclusionBox, ...], float, float]]:
    """Sample extreme OOD specimens: high stiffness contrast (E in [6, 12]),
    shallow/deep bridging inclusions crossing x=1.0 or touching bottom y=0.
    """
    rng = random.Random(seed)
    out: list[tuple[tuple[InclusionBox, ...], float, float]] = []
    for i in range(count):
        if i % 2 == 0:
            # Extreme stiffness contrast + bridging inclusion across patches
            e_bridge = rng.uniform(6.5, 11.0)
            inc_bridge = InclusionBox(0.35, 1.65, rng.uniform(0.0, 0.25), 1.0, e_bridge)
            incs: tuple[InclusionBox, ...] = (inc_bridge,)
        else:
            # Asymmetric extreme contrast + very soft void-like patch vs rigid block
            inc1 = InclusionBox(0.25, 0.95, 0.0, 1.0, rng.uniform(0.55, 0.85))
            inc2 = InclusionBox(1.05, 1.85, 0.0, 1.0, rng.uniform(7.0, 12.0))
            incs = (inc1, inc2)
        g = rng.uniform(1.2, 2.9)
        b = rng.uniform(-1.8, 1.8)
        out.append((incs, g, b))
    return out


def _fit_per_channel_envelope_on_fit_set(
    fem: ContinuumFEM2TaxelOracle,
    fit_specs: list[tuple[tuple[InclusionBox, ...], float, float]],
    actions: list[DriftAction],
) -> ForceDependentMismatchEnvelope:
    """Calibrate per-channel linear mismatch envelope ONLY on the 20-specimen Fit Set."""
    c_nom = float(fem.c_nominal_fraction)
    max_zero_err = 0.0
    max_diag_slope = 0.0
    max_cross_slope = 0.0

    for incs, _, _ in fit_specs:
        c_norm = compliance_matrix_with_inclusions(fem, incs)
        k1_eff, k2_eff = effective_stiffnesses_from_c_norm(fem, c_norm)
        for act in actions:
            p1, p2 = float(act.forces[0]), float(act.forces[1])
            f_sum = p1 + p2
            w = c_norm @ np.array([p1, p2], dtype=np.float64)
            v_fem = (float(np.clip(w[0], 0.0, 1.0)), float(np.clip(w[1], 0.0, 1.0)))
            v_nom = (
                min(1.0, (1.0 - c_nom) * p1 / k1_eff + c_nom * p2 / k2_eff),
                min(1.0, c_nom * p1 / k1_eff + (1.0 - c_nom) * p2 / k2_eff),
            )
            e0 = abs(v_fem[0] - v_nom[0])
            e1 = abs(v_fem[1] - v_nom[1])
            if f_sum == 0.0:
                max_zero_err = max(max_zero_err, e0, e1)
            elif p1 > 0.0 and p2 == 0.0:
                max_diag_slope = max(max_diag_slope, e0 / p1)
                max_cross_slope = max(max_cross_slope, e1 / p1)
            elif p2 > 0.0 and p1 == 0.0:
                max_diag_slope = max(max_diag_slope, e1 / p2)
                max_cross_slope = max(max_cross_slope, e0 / p2)
            else:
                max_cross_slope = max(max_cross_slope, e0 / max(p2, 1e-9), e1 / max(p1, 1e-9))

    def ceil_f(v: float, d: int = 1000) -> Fraction:
        return Fraction(0) if v <= 1e-12 else Fraction(math.ceil(v * d + 1e-9), d)

    return ForceDependentMismatchEnvelope(
        gamma0=ceil_f(max_zero_err, 10000),
        gamma1_diag=ceil_f(max_diag_slope, 1000),
        gamma1_cross=ceil_f(max_cross_slope, 1000),
        mode="per_channel",
    )


def _evaluate_split(
    fem: ContinuumFEM2TaxelOracle,
    model_nominal: DriftArrayModel,
    specs: list[tuple[tuple[InclusionBox, ...], float, float]],
    actions: list[DriftAction],
    env: ForceDependentMismatchEnvelope,
    seed: int,
    stats: ReparamSolverStats,
) -> dict[str, object]:
    rng = random.Random(seed)
    n = len(specs)
    covered = 0
    empty = 0
    separated = 0
    unresolved = 0
    widths: list[float] = []
    math_verified_cert = 0  # Level 1: Fraction verifier completed without internal failure

    for incs, g_s, b_s in specs:
        c_norm = compliance_matrix_with_inclusions(fem, incs)
        k1_eff, _ = effective_stiffnesses_from_c_norm(fem, c_norm)

        obs_list: list[DriftObservation] = []
        for act in actions:
            noise = (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
            yf = forward_observation_from_c_norm(
                c_norm, g_s, b_s, (float(act.forces[0]), float(act.forces[1])), s_max=1.0, noise=noise
            )
            obs_list.append(
                DriftObservation(
                    action=act,
                    y=(Fraction(yf[0]).limit_denominator(10**6), Fraction(yf[1]).limit_denominator(10**6)),
                    rho_signal_override=env.rho_for_action(act.forces),
                )
            )

        res = reparam_drift_set_inversion(model_nominal, tuple(obs_list), stats=stats)
        if res.status in (CertStatus.SEPARATED, CertStatus.COLLISION):
            math_verified_cert += 1
        elif res.status == CertStatus.UNRESOLVED:
            unresolved += 1

        if res.k1_interval is None:
            empty += 1
        else:
            w = float(res.k1_interval[1] - res.k1_interval[0])
            widths.append(w)
            if float(res.k1_interval[0]) <= k1_eff <= float(res.k1_interval[1]):
                covered += 1
            if res.status == CertStatus.SEPARATED:
                separated += 1

    cov_rate = covered / n
    lcb95 = _clopper_pearson_one_sided_lower_95(covered, n)
    return {
        "n_specimens": n,
        "covered": covered,
        "empirical_coverage_rate": round(cov_rate, 4),
        "clopper_pearson_95_lower_bound": round(lcb95, 4),
        "empty_infeasible": empty,
        "empty_rate": round(empty / n, 4),
        "separated": separated,
        "separated_rate": round(separated / n, 4),
        "unresolved": unresolved,
        "math_verifier_decided_rate": round(math_verified_cert / n, 4),
        "mean_k1_width": round(sum(widths) / len(widths), 5) if widths else None,
        "max_k1_width": round(max(widths), 5) if widths else None,
    }


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = ReparamSolverStats()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    cfg = FEMSpecimenConfig(
        lx=2.0, ly=1.0, nx=24, ny=12, nu=0.35, e_bg=1.5,
        patch1_center=0.72, patch2_center=1.28, patch_half_width=0.14, inclusion_y_min=0.20,
    )
    fem = ContinuumFEM2TaxelOracle(cfg)
    c_nom = fem.c_nominal_fraction
    model_nominal = DriftArrayModel(
        coupling_matrix=((Fraction(1) - c_nom, c_nom), (c_nom, Fraction(1) - c_nom)),
        k_min=Fraction(1), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1),
        delta_noise=Fraction(1, 50), two_tau=Fraction(1),
        p_max=Fraction(6), task_metric="k1_abs",
    )

    actions = [
        DriftAction((Fraction(0), Fraction(0))),
        DriftAction((Fraction(6), Fraction(6))),
        DriftAction((Fraction(2), Fraction(0))),
        DriftAction((Fraction(0), Fraction(2))),
    ]

    # Strict 3-way split (independent seeds, zero overlap)
    fit_specs = _sample_in_dist_specimens(20, seed=SEED + 1)
    holdout_specs = _sample_in_dist_specimens(60, seed=SEED + 200)
    ood_specs = _sample_ood_specimens(20, seed=SEED + 900)

    # Calibrate ONLY on the 20 Fit specimens
    fitted_env = _fit_per_channel_envelope_on_fit_set(fem, fit_specs, actions)

    # Evaluate on 60 Hold-out specimens and 20 OOD specimens (never refitting!)
    holdout_metrics = _evaluate_split(fem, model_nominal, holdout_specs, actions, fitted_env, SEED + 300, stats)
    ood_metrics = _evaluate_split(fem, model_nominal, ood_specs, actions, fitted_env, SEED + 700, stats)

    record_gate(
        "holdout_60_high_coverage_and_95pct_lcb",
        holdout_metrics["empirical_coverage_rate"] >= 0.95
        and holdout_metrics["clopper_pearson_95_lower_bound"] >= 0.90
        and holdout_metrics["empty_infeasible"] == 0,
        f"Hold-out (n=60 unseen): coverage={holdout_metrics['covered']}/60 "
        f"({holdout_metrics['empirical_coverage_rate']*100:.1f}%), "
        f"95%_LCB={holdout_metrics['clopper_pearson_95_lower_bound']*100:.2f}%, "
        f"empty={holdout_metrics['empty_infeasible']}/60, "
        f"SEPARATED={holdout_metrics['separated']}/60, mean_w={holdout_metrics['mean_k1_width']}",
    )

    record_gate(
        "ood_20_honest_boundary_reported",
        ood_metrics["empirical_coverage_rate"] < holdout_metrics["empirical_coverage_rate"]
        or ood_metrics["empty_infeasible"] > 0,
        f"OOD (n=20 extreme): coverage={ood_metrics['covered']}/20 "
        f"({ood_metrics['empirical_coverage_rate']*100:.1f}%), "
        f"95%_LCB={ood_metrics['clopper_pearson_95_lower_bound']*100:.2f}%, "
        f"empty/abstention={ood_metrics['empty_infeasible']}/20, "
        f"mean_w={ood_metrics['mean_k1_width']}",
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
            "certifier": "reparam_drift_inversion + pure_stdlib_fractions.Fraction",
        },
        lp_calls=stats.total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "split_sizes": {"fit": 20, "holdout": 60, "ood": 20},
            "c_nominal_fraction": str(c_nom),
            "calibrated_envelope_from_fit_only": fitted_env.to_dict(),
            "ground_truth_definition": {
                "pde": "2D plane-stress Navier-Cauchy -div(sigma(u))=0 on [0,2]x[0,1], nu=0.35, E_bg=1.5",
                "boundary_conditions": "bottom y=0 clamped, sides free, top uniform patch tractions at x=0.72,1.28 (hw=0.14)",
                "normalization": "C_norm = C_FEM / norm_scale calibrated at homogeneous E1=E2=E_bg",
                "effective_stiffness_formula": "k_{j,eff} = (1 - c_nom) / C_norm_{jj}",
            },
        },
        results={
            "level1_nominal_math_cert": {
                "holdout_decided_rate": holdout_metrics["math_verifier_decided_rate"],
                "ood_decided_rate": ood_metrics["math_verifier_decided_rate"],
            },
            "level2_holdout_test_set_60": holdout_metrics,
            "level3_ood_challenge_set_20": ood_metrics,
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
    print(f"[{receipt.exp_id}] GATE={receipt.gate_status} | calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s")
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print(f"Receipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
