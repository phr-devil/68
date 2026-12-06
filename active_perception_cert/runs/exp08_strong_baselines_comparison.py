"""Stage 4 Experiment 08: Fair Comparison Against Strong Baselines (``exp08``).

Compares 4 active exploration strategies under IDENTICAL action space U,
step budget T_max = 4, noise/mismatch bounds, and independent pure-stdlib
Fraction certification:
1. ``random_uniform``        (Seeded uniform random sampling)
2. ``bayesian_eig_bald``     (Particle-posterior BALD / EIG maximization)
3. ``worst_case_diameter``   (Greedy minimax posterior k_1 diameter minimization)
4. ``ceg_reparam_milp``      (Ours: CEG-Explorer + q=g/k Reparam MILP)

Benchmarks:
- Benchmark 1: N = 4 Coupled Drift Array (6 diverse worlds, no zero-force anchor F_min=1)
- Benchmark 2: Independent 2D ``scikit-fem`` Continuum (6 heterogeneous inclusions,
  calibrated per-channel linear force envelope rho_i(p_t) from ``exp07``)
"""

from __future__ import annotations

import ast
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
    DriftWorldState,
)
from src.models.fem_continuum import (
    ContinuumFEM2TaxelOracle,
    FEMSpecimenConfig,
    calibrate_force_dependent_envelopes,
)
from src.solvers import (
    StrategyName,
    StrategyTrialResult,
    run_exploration_strategy,
)
from src.verify import (
    CertStatus,
    RunReceipt,
    update_sha256_manifest,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp08_strong_baselines_comparison"
SEED = 20260408
STRATEGIES: tuple[StrategyName, ...] = (
    "random_uniform",
    "bayesian_eig_bald",
    "worst_case_diameter",
    "ceg_reparam_milp",
)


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


def _aggregate_strategy(results: list[StrategyTrialResult]) -> dict[str, object]:
    n = len(results)
    sep = sum(1 for r in results if r.final_status == CertStatus.SEPARATED)
    cov = sum(1 for r in results if r.covers_true_k1)
    unres = sum(1 for r in results if r.final_status == CertStatus.UNRESOLVED)
    widths = [r.k1_width_float for r in results if r.k1_width_float is not None]
    mean_w = sum(widths) / len(widths) if widths else None
    max_w = max(widths) if widths else None
    mean_steps = sum(r.steps_taken for r in results) / n
    tot_time = sum(r.elapsed_seconds for r in results)
    tot_calls = sum(r.solver_calls for r in results)
    return {
        "trials": n,
        "separated_rate": round(sep / n, 4),
        "coverage_rate": round(cov / n, 4),
        "unresolved_rate": round(unres / n, 4),
        "mean_k1_width": round(mean_w, 5) if mean_w is not None else None,
        "worst_k1_width": round(max_w, 5) if max_w is not None else None,
        "mean_steps": round(mean_steps, 3),
        "total_solver_calls": tot_calls,
        "total_elapsed_seconds": round(tot_time, 5),
    }


def _run_benchmark_n4() -> dict[str, dict[str, object]]:
    """Benchmark 1: N = 4 coupled drift array (6 diverse trials, F in [1, 6], T_max = 4)."""
    z, c = Fraction(0), Fraction(1, 5)
    k4 = (
        (Fraction(4, 5), c, z, z),
        (c, Fraction(3, 5), c, z),
        (z, c, Fraction(3, 5), c),
        (z, z, c, Fraction(4, 5)),
    )
    model = DriftArrayModel(
        coupling_matrix=k4,
        k_min=Fraction(1), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1),
        delta_noise=Fraction(1, 50), two_tau=Fraction(1),
        p_max=Fraction(6), task_metric="k1_abs",
    )

    # 12-action structured grid across taxels 1..4 and forces {1, 3, 6} (no zero-force anchor)
    actions = [
        DriftAction((Fraction(6), z, z, z)),
        DriftAction((Fraction(3), z, z, z)),
        DriftAction((Fraction(1), z, z, z)),
        DriftAction((z, Fraction(6), z, z)),
        DriftAction((z, Fraction(3), z, z)),
        DriftAction((z, Fraction(1), z, z)),
        DriftAction((z, z, Fraction(6), z)),
        DriftAction((z, z, Fraction(1), z)),
        DriftAction((z, z, z, Fraction(6))),
        DriftAction((Fraction(3), Fraction(3), z, z)),
        DriftAction((Fraction(1), Fraction(1), Fraction(1), Fraction(1))),
        DriftAction((Fraction(6), Fraction(6), Fraction(6), Fraction(6))),
    ]

    worlds = [
        DriftWorldState((Fraction(2), Fraction(5), Fraction(3), Fraction(4)), Fraction(2), Fraction(3, 2)),
        DriftWorldState((Fraction(3, 2), Fraction(4), Fraction(2), Fraction(5)), Fraction(5, 2), Fraction(-1)),
        DriftWorldState((Fraction(5, 2), Fraction(2), Fraction(5), Fraction(3)), Fraction(3, 2), Fraction(1, 2)),
        DriftWorldState((Fraction(3), Fraction(2), Fraction(4), Fraction(6)), Fraction(11, 5), Fraction(-3, 2)),
        DriftWorldState((Fraction(2), Fraction(3), Fraction(5), Fraction(2)), Fraction(9, 5), Fraction(1)),
        DriftWorldState((Fraction(7, 2), Fraction(5), Fraction(2), Fraction(3)), Fraction(13, 5), Fraction(-1, 2)),
    ]

    by_strat: dict[str, list[StrategyTrialResult]] = {s: [] for s in STRATEGIES}

    for t_idx, w_true in enumerate(worlds):
        # Pre-generate deterministic bounded rational noise map per action so all 4 strategies
        # experience the EXACT SAME noise realization if they pick the same action!
        rng_n = random.Random(SEED + 100 * t_idx)
        noise_map = {
            act: tuple(Fraction(rng_n.randint(-4, 4), 200) for _ in range(4))
            for act in actions
        }

        def make_oracle(w=w_true, nm=noise_map):
            def oracle(act: DriftAction) -> DriftObservation:
                yc = model.forward_exact(w, act)
                e = nm[act]
                return DriftObservation(action=act, y=tuple(a + b for a, b in zip(yc, e)))
            return oracle

        for s in STRATEGIES:
            res = run_exploration_strategy(
                strategy=s,
                model=model,
                oracle=make_oracle(),
                candidate_actions=actions,
                true_k1=float(w_true.stiffnesses[0]),
                max_steps=4,
                seed=SEED + 17 * t_idx,
            )
            by_strat[s].append(res)

    return {s: _aggregate_strategy(by_strat[s]) for s in STRATEGIES}


def _run_benchmark_fem() -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    """Benchmark 2: Independent 2D scikit-fem continuum (6 heterogeneous inclusions, T_max = 4)."""
    cfg = FEMSpecimenConfig(
        lx=2.0, ly=1.0, nx=24, ny=12, nu=0.35, e_bg=1.5,
        patch1_center=0.72, patch2_center=1.28, patch_half_width=0.14, inclusion_y_min=0.20,
    )
    fem = ContinuumFEM2TaxelOracle(cfg)
    c_nom = fem.c_nominal_fraction
    one_m_c = Fraction(1) - c_nom
    delta_sensor = Fraction(1, 50)

    model = DriftArrayModel(
        coupling_matrix=((one_m_c, c_nom), (c_nom, one_m_c)),
        k_min=Fraction(1), k_max=Fraction(6),
        g_min=Fraction(1), g_max=Fraction(3),
        bias_bound=Fraction(2), s_max=Fraction(1),
        delta_noise=delta_sensor, two_tau=Fraction(1),
        p_max=Fraction(6), task_metric="k1_abs",
    )

    # 10-action structured grid (F in {1, 2, 4, 6}, alpha in {0, 1/2, 1} + zero anchor)
    actions = [
        DriftAction((Fraction(0), Fraction(0))),
        DriftAction((Fraction(6), Fraction(6))),
        DriftAction((Fraction(6), Fraction(0))),
        DriftAction((Fraction(4), Fraction(0))),
        DriftAction((Fraction(2), Fraction(0))),
        DriftAction((Fraction(1), Fraction(0))),
        DriftAction((Fraction(0), Fraction(6))),
        DriftAction((Fraction(0), Fraction(4))),
        DriftAction((Fraction(0), Fraction(1))),
        DriftAction((Fraction(2), Fraction(2))),
    ]

    specimens = [
        (1.5, 2.5, 2.0, 1.0),
        (2.0, 1.5, 2.4, -0.8),
        (2.0, 3.0, 1.8, 1.4),
        (3.0, 1.5, 2.2, -0.5),
        (3.0, 4.0, 1.6, 0.7),
        (4.0, 2.5, 2.5, -1.1),
    ]

    # Calibrate per-channel linear force envelope over the 6 specimens & action grid
    cal_specs = [(e1, e2) for e1, e2, _, _ in specimens]
    cal_acts = [(float(a.forces[0]), float(a.forces[1])) for a in actions]
    _, per_ch_env = calibrate_force_dependent_envelopes(fem, cal_specs, cal_acts, s_max=1.0)

    def rho_provider(act: DriftAction) -> tuple[Fraction, ...]:
        return per_ch_env.rho_for_action(act.forces)

    by_strat: dict[str, list[StrategyTrialResult]] = {s: [] for s in STRATEGIES}

    for t_idx, (e1, e2, g_s, b_s) in enumerate(specimens):
        k1_eff, _ = fem.effective_stiffnesses(e1, e2)
        rng_n = random.Random(SEED + 500 + 100 * t_idx)
        noise_map = {
            act: (rng_n.randint(-4, 4) / 200.0, rng_n.randint(-4, 4) / 200.0)
            for act in actions
        }

        def make_oracle(e1_=e1, e2_=e2, g_=g_s, b_=b_s, nm=noise_map):
            def oracle(act: DriftAction) -> DriftObservation:
                yf = fem.forward_observation(
                    e1_, e2_, g_, b_, (float(act.forces[0]), float(act.forces[1])), noise=nm[act]
                )
                return DriftObservation(
                    action=act,
                    y=(Fraction(yf[0]).limit_denominator(10**6), Fraction(yf[1]).limit_denominator(10**6)),
                    rho_signal_override=rho_provider(act),
                )
            return oracle

        for s in STRATEGIES:
            res = run_exploration_strategy(
                strategy=s,
                model=model,
                oracle=make_oracle(),
                candidate_actions=actions,
                true_k1=k1_eff,
                max_steps=4,
                seed=SEED + 31 * t_idx,
                rho_provider=rho_provider,
            )
            by_strat[s].append(res)

    meta = {"c_nominal": str(c_nom), "per_channel_envelope": per_ch_env.to_dict()}
    return ({s: _aggregate_strategy(by_strat[s]) for s in STRATEGIES}, meta)


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    n4_table = _run_benchmark_n4()
    fem_table, fem_meta = _run_benchmark_fem()

    # Gate 1: Zero False Safety (100% coverage across ALL 4 strategies on BOTH benchmarks)
    all_cov_100 = all(
        n4_table[s]["coverage_rate"] == 1.0 and fem_table[s]["coverage_rate"] == 1.0
        for s in STRATEGIES
    )
    record_gate(
        "all_strategies_100pct_true_coverage",
        all_cov_100,
        "100% certified coverage verified across all 4 strategies on N=4 and 2D FEM",
    )

    # Gate 2: CEG+Reparam beats Random on N=4 AND is dramatically faster than Worst-Case Diameter
    ceg_n4 = n4_table["ceg_reparam_milp"]
    rnd_n4 = n4_table["random_uniform"]
    wcd_n4 = n4_table["worst_case_diameter"]
    record_gate(
        "n4_ceg_outperforms_random_and_faster_than_wcd",
        ceg_n4["separated_rate"] >= rnd_n4["separated_rate"]
        and ceg_n4["total_solver_calls"] < wcd_n4["total_solver_calls"],
        f"N=4: CEG sep={ceg_n4['separated_rate']*100:.1f}% w={ceg_n4['mean_k1_width']} calls={ceg_n4['total_solver_calls']} | "
        f"Random sep={rnd_n4['separated_rate']*100:.1f}% w={rnd_n4['mean_k1_width']} | "
        f"WCD sep={wcd_n4['separated_rate']*100:.1f}% calls={wcd_n4['total_solver_calls']} "
        f"({wcd_n4['total_solver_calls']/max(ceg_n4['total_solver_calls'],1):.1f}x more calls)",
    )

    # Gate 3: FEM benchmark CEG+Reparam strong certification & efficiency vs WCD
    ceg_fem = fem_table["ceg_reparam_milp"]
    rnd_fem = fem_table["random_uniform"]
    wcd_fem = fem_table["worst_case_diameter"]
    record_gate(
        "fem_ceg_strong_and_faster_than_wcd",
        ceg_fem["separated_rate"] >= rnd_fem["separated_rate"]
        and ceg_fem["total_solver_calls"] < wcd_fem["total_solver_calls"],
        f"2D FEM: CEG sep={ceg_fem['separated_rate']*100:.1f}% w={ceg_fem['mean_k1_width']} calls={ceg_fem['total_solver_calls']} | "
        f"Random sep={rnd_fem['separated_rate']*100:.1f}% w={rnd_fem['mean_k1_width']} | "
        f"WCD sep={wcd_fem['separated_rate']*100:.1f}% calls={wcd_fem['total_solver_calls']} "
        f"({wcd_fem['total_solver_calls']/max(ceg_fem['total_solver_calls'],1):.1f}x more calls)",
    )

    elapsed = time.perf_counter() - t0
    total_calls = sum(
        int(n4_table[s]["total_solver_calls"]) + int(fem_table[s]["total_solver_calls"])
        for s in STRATEGIES
    )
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
        lp_calls=total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "strategies": list(STRATEGIES),
            "budget_T_max": 4,
            "n4_trials": 6,
            "fem_trials": 6,
            "fem_meta": fem_meta,
        },
        results={
            "benchmark_N4_drift_array": n4_table,
            "benchmark_2D_scikit_fem": fem_table,
        },
    )

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    receipt_path = write_receipt(receipt, out_dir)

    tracked = [
        PROJECT_ROOT / "src" / "solvers" / "baselines_drift.py",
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
        f"total_calls={receipt.lp_calls} | elapsed={receipt.elapsed_seconds:.4f}s"
    )
    for chk in receipt.gate_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  - [{tag}] {chk['check']}: {chk['detail']}")
    print("\n--- Benchmark 1: N=4 Coupled Drift Array ---")
    for s, row in receipt.results["benchmark_N4_drift_array"].items():
        print(
            f"  {s:20s} | SEP={row['separated_rate']*100:5.1f}% | COV={row['coverage_rate']*100:5.1f}% | "
            f"mean_w={row['mean_k1_width']:.4f} | max_w={row['worst_k1_width']:.4f} | "
            f"steps={row['mean_steps']:.2f} | calls={row['total_solver_calls']:4d} | "
            f"time={row['total_elapsed_seconds']:.3f}s | UNRES={row['unresolved_rate']*100:4.1f}%"
        )
    print("\n--- Benchmark 2: Independent 2D scikit-fem Continuum ---")
    for s, row in receipt.results["benchmark_2D_scikit_fem"].items():
        print(
            f"  {s:20s} | SEP={row['separated_rate']*100:5.1f}% | COV={row['coverage_rate']*100:5.1f}% | "
            f"mean_w={row['mean_k1_width']:.4f} | max_w={row['worst_k1_width']:.4f} | "
            f"steps={row['mean_steps']:.2f} | calls={row['total_solver_calls']:4d} | "
            f"time={row['total_elapsed_seconds']:.3f}s | UNRES={row['unresolved_rate']*100:4.1f}%"
        )
    print(f"\nReceipt : {receipt_path}")
    print(f"Manifest: {manifest_path}")
    return 0 if receipt.gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
