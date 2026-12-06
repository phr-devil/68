"""Stage 7 Experiment 12: Preload p_min > 0 Counterexample & (c, S, pi) Co-Design Pareto Front.

Part 1 (Pure-Fraction Verification of AP-T-11 Case H1):
    Parameters: N=2, k in [2/5, 4]^2, g in [1, 2], B=1, S=1, p_min=1/5,
    p_0=(4, 1/5), p_1=(1, 1/5), two_tau=1.
    - At c = 0: World A (x=(2, 2/5), g=3/2, b=0) and World B (x'=(4, 4/5), g'=1, b'=1/2)
      produce IDENTICAL observations on both p_0 and p_1 (exact Fraction COLLISION).
    - At optimal coupling c* = 1/5: the two worlds are strictly separated by p_0
      (verify_drift_collision_witness rejects as UNRESOLVED) and reparam_drift_set_inversion
      certifies SEPARATED on World A's trajectory.

Part 2 ((c, S, pi) Co-Design Pareto Scan):
    Under p_min = 1/5 > 0 and bounded noise delta = 1/50, scans:
        c in [0, 0.45] (10 points) x S in [0.5, 2.5] (6 points) = 60 designs,
    measuring minimum total exploration force (energy) sum F_t, minimum steps T,
    and final k_1 width, and exports ``pareto_c_S_energy.csv``.
"""

from __future__ import annotations

import ast
import csv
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

from src.models import (
    DriftAction,
    DriftArrayModel,
    DriftObservation,
    DriftWorldState,
)
from src.solvers import (
    ReparamSolverStats,
    reparam_drift_set_inversion,
    run_exploration_strategy,
)
from src.verify import (
    CertStatus,
    DriftCollisionWitness,
    RunReceipt,
    update_sha256_manifest,
    verify_drift_collision_witness,
    verify_sha256_manifest,
    write_receipt,
)


EXP_ID = "exp12_pmin_codesign_pareto"
SEED = 20260412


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


def _build_h1_model(c_val: Fraction, s_max: Fraction, delta_noise: Fraction) -> DriftArrayModel:
    one_m_c = Fraction(1) - c_val
    return DriftArrayModel(
        coupling_matrix=((one_m_c, c_val), (c_val, one_m_c)),
        k_min=Fraction(2, 5),
        k_max=Fraction(4, 1),
        g_min=Fraction(1, 1),
        g_max=Fraction(2, 1),
        bias_bound=Fraction(1, 1),
        s_max=s_max,
        delta_noise=delta_noise,
        two_tau=Fraction(1, 1),
        p_max=Fraction(4, 1),
        task_metric="k1_abs",
    )


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    gate_checks: list[dict[str, object]] = []

    def record_gate(name: str, passed: bool, detail: str) -> None:
        gate_checks.append({"check": name, "passed": bool(passed), "detail": detail})

    iso_ok, iso_msg = _audit_verify_isolation(PROJECT_ROOT)
    record_gate("verify_module_isolation", iso_ok, iso_msg)

    # ==================================================================
    # Part 1: Pure-Fraction Verification of AP-T-11 Case H1
    # ==================================================================
    p0 = DriftAction((Fraction(4, 1), Fraction(1, 5)))
    p1 = DriftAction((Fraction(1, 1), Fraction(1, 5)))
    w_a = DriftWorldState((Fraction(2, 1), Fraction(2, 5)), Fraction(3, 2), Fraction(0, 1))
    w_b = DriftWorldState((Fraction(4, 1), Fraction(4, 5)), Fraction(1, 1), Fraction(1, 2))
    witness_h1 = DriftCollisionWitness(world_a=w_a, world_b=w_b)

    # H1a: At c = 0, noiseless (and noisy) observations are identical -> COLLISION
    m_c0 = _build_h1_model(c_val=Fraction(0), s_max=Fraction(1), delta_noise=Fraction(0))
    ya_0, ya_1 = m_c0.forward_exact(w_a, p0), m_c0.forward_exact(w_a, p1)
    yb_0, yb_1 = m_c0.forward_exact(w_b, p0), m_c0.forward_exact(w_b, p1)
    rep_h1_c0 = verify_drift_collision_witness(m_c0, (), (p0, p1), witness_h1)
    record_gate(
        "h1_c0_exact_collision_verified",
        ya_0 == yb_0 and ya_1 == yb_1 and rep_h1_c0.status == CertStatus.COLLISION,
        f"c=0: y_A(p0)={ya_0} == y_B(p0)={yb_0}, y_A(p1)={ya_1} == y_B(p1)={yb_1}; "
        f"verdict={rep_h1_c0.status.value}, gap={rep_h1_c0.exact_task_gap}",
    )

    # H1b: At optimal coupling c* = 1/5, worlds separate strictly!
    m_cstar = _build_h1_model(c_val=Fraction(1, 5), s_max=Fraction(1), delta_noise=Fraction(0))
    y_cstar_a0 = m_cstar.forward_exact(w_a, p0)
    y_cstar_b0 = m_cstar.forward_exact(w_b, p0)
    rep_h1_cstar_witness = verify_drift_collision_witness(m_cstar, (), (p0, p1), witness_h1)

    st_h1 = ReparamSolverStats()
    hist_cstar = (
        DriftObservation(p0, y_cstar_a0),
        DriftObservation(p1, m_cstar.forward_exact(w_a, p1)),
    )
    res_h1_cstar = reparam_drift_set_inversion(m_cstar, hist_cstar, stats=st_h1)
    record_gate(
        "h1_c_star_1_over_5_strictly_separated",
        y_cstar_a0 != y_cstar_b0
        and rep_h1_cstar_witness.status == CertStatus.UNRESOLVED
        and res_h1_cstar.status == CertStatus.SEPARATED,
        f"c*=1/5: y_A(p0)={y_cstar_a0} != y_B(p0)={y_cstar_b0}; "
        f"witness rejected={rep_h1_cstar_witness.status.value}; "
        f"reparam inversion={res_h1_cstar.status.value}, k1_int={res_h1_cstar.k1_interval}",
    )

    # ==================================================================
    # Part 2: (c, S, pi) Co-Design Pareto Scan under p_min = 1/5, delta = 1/50
    # ==================================================================
    c_grid = [Fraction(i, 20) for i in range(10)]  # 0.00 to 0.45
    s_grid = [Fraction(1, 2), Fraction(3, 4), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(5, 2)]

    # Admissible action set respecting p_min = 1/5 on every taxel
    pmin = Fraction(1, 5)
    actions_pmin = [
        DriftAction((Fraction(1), pmin)),
        DriftAction((pmin, Fraction(1))),
        DriftAction((Fraction(2), pmin)),
        DriftAction((pmin, Fraction(2))),
        DriftAction((Fraction(4), pmin)),
        DriftAction((pmin, Fraction(4))),
        DriftAction((Fraction(4), Fraction(4))),
        DriftAction((pmin, pmin)),
    ]

    # Pre-generate deterministic bounded noise for each action
    rng_n = random.Random(SEED)
    noise_map = {
        a: (Fraction(rng_n.randint(-4, 4), 200), Fraction(rng_n.randint(-4, 4), 200))
        for a in actions_pmin
    }

    pareto_rows: list[dict[str, object]] = []
    separated_designs: list[dict[str, object]] = []

    for c_val in c_grid:
        for s_val in s_grid:
            mdl = _build_h1_model(c_val=c_val, s_max=s_val, delta_noise=Fraction(1, 50))

            def make_oracle(m=mdl, nm=noise_map):
                def oracle(act: DriftAction) -> DriftObservation:
                    yc = m.forward_exact(w_a, act)
                    e = nm[act]
                    return DriftObservation(act, (yc[0] + e[0], yc[1] + e[1]))
                return oracle

            res = run_exploration_strategy(
                strategy="ceg_reparam_milp",
                model=mdl,
                oracle=make_oracle(),
                candidate_actions=actions_pmin,
                true_k1=float(w_a.stiffnesses[0]),
                max_steps=4,
                seed=SEED,
            )
            total_energy = sum(float(a.forces[0] + a.forces[1]) for a in res.actions_taken)
            row = {
                "c_frac": str(c_val),
                "c_float": round(float(c_val), 4),
                "S_frac": str(s_val),
                "S_float": round(float(s_val), 4),
                "status": res.final_status.value,
                "covers_true_k1": res.covers_true_k1,
                "steps_T": res.steps_taken,
                "total_energy_sum_Ft": round(total_energy, 4),
                "k1_width": round(res.k1_width_float, 6) if res.k1_width_float is not None else None,
                "solver_calls": res.solver_calls,
                "is_pareto_optimal": False,
            }
            pareto_rows.append(row)
            if res.final_status == CertStatus.SEPARATED:
                separated_designs.append(row)

    # Compute exact non-dominated Pareto front in (total_energy_sum_Ft, k1_width)
    pareto_front: list[dict[str, object]] = []
    for r in separated_designs:
        dominated = any(
            (o["total_energy_sum_Ft"] <= r["total_energy_sum_Ft"] and o["k1_width"] <= r["k1_width"])
            and (o["total_energy_sum_Ft"] < r["total_energy_sum_Ft"] or o["k1_width"] < r["k1_width"])
            for o in separated_designs
        )
        if not dominated:
            r["is_pareto_optimal"] = True
            pareto_front.append(r)

    out_dir = PROJECT_ROOT / "runs" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pareto_c_S_energy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pareto_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pareto_rows)

    all_cov = all(bool(r["covers_true_k1"]) for r in pareto_rows)
    min_e_design = min(pareto_front, key=lambda r: (r["total_energy_sum_Ft"], r["k1_width"])) if pareto_front else None
    min_w_design = min(pareto_front, key=lambda r: (r["k1_width"], r["total_energy_sum_Ft"])) if pareto_front else None

    record_gate(
        "pareto_codesign_60_designs_sound",
        all_cov and len(separated_designs) >= 20 and len(pareto_front) >= 2,
        f"60 (c, S) designs: 100% covered={all_cov}, SEPARATED={len(separated_designs)}/60, "
        f"Pareto front size={len(pareto_front)}; "
        f"min-energy=(c={min_e_design['c_frac']}, S={min_e_design['S_frac']}, E={min_e_design['total_energy_sum_Ft']}, w={min_e_design['k1_width']}), "
        f"min-width=(c={min_w_design['c_frac']}, S={min_w_design['S_frac']}, E={min_w_design['total_energy_sum_Ft']}, w={min_w_design['k1_width']})",
    )

    elapsed = time.perf_counter() - t0
    total_calls = st_h1.total_calls + sum(int(r["solver_calls"]) for r in pareto_rows)
    all_passed = all(bool(g["passed"]) for g in gate_checks)

    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_passed else "FAIL",
        seed=SEED,
        solver_versions={
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "planner": "ceg_reparam_milp",
            "verifier": "pure_stdlib_fractions.Fraction",
        },
        lp_calls=total_calls,
        elapsed_seconds=elapsed,
        gate_checks=gate_checks,
        inputs={
            "h1_params": {"k": ["2/5", "4"], "g": ["1", "2"], "B": "1", "S": "1", "p_min": "1/5"},
            "c_grid": [str(v) for v in c_grid],
            "s_grid": [str(v) for v in s_grid],
            "delta_noise": "1/50",
        },
        results={
            "h1_verification": {
                "c0_collision_status": rep_h1_c0.status.value,
                "c0_task_gap": str(rep_h1_c0.exact_task_gap),
                "c_star_1_over_5_witness_status": rep_h1_cstar_witness.status.value,
                "c_star_1_over_5_inversion_status": res_h1_cstar.status.value,
                "c_star_1_over_5_k1_interval": [str(v) for v in res_h1_cstar.k1_interval] if res_h1_cstar.k1_interval else None,
            },
            "pareto_summary": {
                "total_designs": len(pareto_rows),
                "separated_designs": len(separated_designs),
                "pareto_front": pareto_front,
                "min_energy_design": min_e_design,
                "min_width_design": min_w_design,
                "csv_path": str(csv_path.relative_to(PROJECT_ROOT).as_posix()),
            },
        },
    )

    receipt_path = write_receipt(receipt, out_dir)
    tracked = [Path(__file__).resolve(), csv_path, receipt_path]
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
