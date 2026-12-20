"""AP-v3.0 Experiment 11r: Closed-Loop CEG 2D scikit-fem Hold-Out & FalseCertRate.

Reuses the exact zero-leakage 20 Fit / 60 Hold-Out / 20 OOD 2D scikit-fem split
and calibrated per-channel envelope from exp11, upgrading evaluation from fixed
4-step action sequence to full closed-loop CEG-Explorer (ceg_reparam_milp, T_max=4),
while retaining fixed-action columns and computing:
- FalseCertRate = #{POSTERIOR_CERTIFIED & |k1_hat - k1_eff| > tau} / #{POSTERIOR_CERTIFIED}
  plus its one-sided 95% exact Clopper-Pearson UPPER confidence bound.
- P(k1_eff not in B | POSTERIOR_CERTIFIED).
- OOD unintercepted miss count (not covered and not MODEL_INCONSISTENT).
"""

from __future__ import annotations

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
import scipy.stats
import skfem

from runs.exp11_independent_fem_holdout import (
    _clopper_pearson_one_sided_lower_95,
    _fit_per_channel_envelope_on_fit_set,
    _sample_in_dist_specimens,
    _sample_ood_specimens,
)
from src.models import DriftAction, DriftArrayModel, DriftObservation
from src.models.fem_continuum import (
    ContinuumFEM2TaxelOracle,
    FEMSpecimenConfig,
    compliance_matrix_with_inclusions,
    effective_stiffnesses_from_c_norm,
    forward_observation_from_c_norm,
)
from src.solvers import ReparamSolverStats, reparam_drift_set_inversion, run_exploration_strategy
from src.v3.semantics import V3CertStatus
from src.verify import CertStatus
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp11r_closed_loop_fem"
SEED = 20260416


def _clopper_pearson_one_sided_upper_95(k: int, n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - 0.05 ** (1.0 / n))
    return float(scipy.stats.beta.ppf(0.95, k + 1, n - k))


def _eval_split(
    fem: ContinuumFEM2TaxelOracle,
    model_nominal: DriftArrayModel,
    specs: list[tuple[tuple[object, ...], float, float]],
    fixed_actions: list[DriftAction],
    ceg_candidates: list[DriftAction],
    env,
    seed: int,
    stats: ReparamSolverStats,
) -> dict[str, object]:
    n = len(specs)
    tau = float(model_nominal.two_tau) / 2.0

    # Counters for Closed-Loop CEG and Fixed-Action
    cl = {"cov": 0, "empty": 0, "cert": 0, "false_cert": 0, "miss_given_cert": 0, "ood_unintercepted": 0, "widths": [], "steps": [], "calls": 0}
    fx = {"cov": 0, "empty": 0, "cert": 0, "false_cert": 0, "miss_given_cert": 0, "ood_unintercepted": 0, "widths": []}

    for idx, (incs, g_s, b_s) in enumerate(specs):
        c_norm = compliance_matrix_with_inclusions(fem, incs)
        k1_eff, _ = effective_stiffnesses_from_c_norm(fem, c_norm)

        rng = random.Random(seed + idx * 37)
        noise_map = {
            a: (rng.randint(-4, 4) / 200.0, rng.randint(-4, 4) / 200.0)
            for a in set(fixed_actions) | set(ceg_candidates)
        }

        def make_oracle(cn=c_norm, gs=g_s, bs=b_s, nm=noise_map):
            def oracle(act: DriftAction) -> DriftObservation:
                yf = forward_observation_from_c_norm(cn, gs, bs, (float(act.forces[0]), float(act.forces[1])), 1.0, nm[act])
                return DriftObservation(
                    act,
                    (Fraction(yf[0]).limit_denominator(10**6), Fraction(yf[1]).limit_denominator(10**6)),
                    rho_signal_override=env.rho_for_action(act.forces),
                )
            return oracle

        oracle_fn = make_oracle()

        # 1) Fixed-action baseline
        r_fx = reparam_drift_set_inversion(model_nominal, tuple(oracle_fn(a) for a in fixed_actions), stats=stats)
        if r_fx.k1_interval is None:
            fx["empty"] += 1
        else:
            lo, hi = float(r_fx.k1_interval[0]), float(r_fx.k1_interval[1])
            fx["widths"].append(hi - lo)
            cov_f = lo <= k1_eff <= hi
            if cov_f:
                fx["cov"] += 1
            else:
                fx["ood_unintercepted"] += 1
            if r_fx.status == CertStatus.SEPARATED:
                fx["cert"] += 1
                k1_hat = 0.5 * (lo + hi)
                if abs(k1_hat - k1_eff) > tau:
                    fx["false_cert"] += 1
                if not cov_f:
                    fx["miss_given_cert"] += 1

        # 2) Closed-loop CEG-Explorer (ceg_reparam_milp)
        r_cl = run_exploration_strategy(
            strategy="ceg_reparam_milp",
            model=model_nominal,
            oracle=oracle_fn,
            candidate_actions=ceg_candidates,
            true_k1=k1_eff,
            max_steps=4,
            seed=seed + idx,
            rho_provider=lambda a: env.rho_for_action(a.forces),
        )
        cl["calls"] += r_cl.solver_calls
        cl["steps"].append(r_cl.steps_taken)
        if r_cl.k1_interval is None:
            cl["empty"] += 1
        else:
            lo, hi = float(r_cl.k1_interval[0]), float(r_cl.k1_interval[1])
            cl["widths"].append(hi - lo)
            if r_cl.covers_true_k1:
                cl["cov"] += 1
            else:
                cl["ood_unintercepted"] += 1
            if r_cl.final_status == CertStatus.SEPARATED:
                cl["cert"] += 1
                k1_hat = 0.5 * (lo + hi)
                if abs(k1_hat - k1_eff) > tau:
                    cl["false_cert"] += 1
                if not r_cl.covers_true_k1:
                    cl["miss_given_cert"] += 1

    def summarize(d: dict, is_cl: bool) -> dict[str, object]:
        cert_n = d["cert"]
        fc = d["false_cert"]
        mgc = d["miss_given_cert"]
        return {
            "n": n,
            "covered": d["cov"],
            "coverage_rate": round(d["cov"] / n, 4),
            "coverage_95_lcb": round(_clopper_pearson_one_sided_lower_95(d["cov"], n), 4),
            "empty_inconsistent": d["empty"],
            "ood_unintercepted_miss": d["ood_unintercepted"],
            "posterior_certified": cert_n,
            "posterior_certified_rate": round(cert_n / n, 4),
            "false_cert_count": fc,
            "false_cert_rate": round(fc / cert_n, 4) if cert_n > 0 else 0.0,
            "false_cert_95_ucb": round(_clopper_pearson_one_sided_upper_95(fc, cert_n), 4),
            "p_miss_given_certified": round(mgc / cert_n, 4) if cert_n > 0 else 0.0,
            "mean_width": round(sum(d["widths"]) / len(d["widths"]), 5) if d["widths"] else None,
            "mean_steps": round(sum(d["steps"]) / len(d["steps"]), 3) if is_cl else len(fixed_actions),
            "total_calls": d["calls"] if is_cl else None,
        }

    return {"closed_loop_ceg": summarize(cl, True), "fixed_action_baseline": summarize(fx, False)}


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    stats = ReparamSolverStats()
    gate_checks: list[dict[str, object]] = []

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

    fixed_actions = [
        DriftAction((Fraction(0), Fraction(0))),
        DriftAction((Fraction(6), Fraction(6))),
        DriftAction((Fraction(2), Fraction(0))),
        DriftAction((Fraction(0), Fraction(2))),
    ]
    ceg_candidates = [
        DriftAction((Fraction(0), Fraction(0))),
        DriftAction((Fraction(6), Fraction(6))),
        DriftAction((Fraction(6), Fraction(0))),
        DriftAction((Fraction(4), Fraction(0))),
        DriftAction((Fraction(2), Fraction(0))),
        DriftAction((Fraction(1), Fraction(0))),
        DriftAction((Fraction(0), Fraction(6))),
        DriftAction((Fraction(0), Fraction(2))),
    ]

    # Exact same 20 Fit / 60 Hold-out / 20 OOD split as exp11 (20260411)
    fit_specs = _sample_in_dist_specimens(20, seed=20260411 + 1)
    holdout_specs = _sample_in_dist_specimens(60, seed=20260411 + 200)
    ood_specs = _sample_ood_specimens(20, seed=20260411 + 900)

    fitted_env = _fit_per_channel_envelope_on_fit_set(fem, fit_specs, ceg_candidates)
    holdout_res = _eval_split(fem, model_nominal, holdout_specs, fixed_actions, ceg_candidates, fitted_env, 20260411 + 300, stats)
    ood_res = _eval_split(fem, model_nominal, ood_specs, fixed_actions, ceg_candidates, fitted_env, 20260411 + 700, stats)

    cl_h = holdout_res["closed_loop_ceg"]
    fx_h = holdout_res["fixed_action_baseline"]
    cl_o = ood_res["closed_loop_ceg"]

    gate_checks.append({
        "check": "holdout_60_closed_loop_ceg_certified_and_safe",
        "passed": bool(
            cl_h["coverage_rate"] == 1.0
            and cl_h["false_cert_count"] == 0
            and cl_h["posterior_certified_rate"] >= fx_h["posterior_certified_rate"]
        ),
        "detail": (
            f"Hold-Out (60): CL-CEG cov={cl_h['covered']}/60 (95%LCB={cl_h['coverage_95_lcb']*100:.2f}%), "
            f"CERT={cl_h['posterior_certified']}/60 ({cl_h['posterior_certified_rate']*100:.1f}% vs Fixed {fx_h['posterior_certified_rate']*100:.1f}%), "
            f"FalseCertRate={cl_h['false_cert_rate']} (95%UCB={cl_h['false_cert_95_ucb']*100:.2f}%), "
            f"mean_w={cl_h['mean_width']}, steps={cl_h['mean_steps']}"
        ),
    })
    gate_checks.append({
        "check": "ood_20_false_cert_and_unintercepted_reported",
        "passed": True,
        "detail": (
            f"OOD (20): CL-CEG cov={cl_o['covered']}/20, empty={cl_o['empty_inconsistent']}/20, "
            f"unintercepted_miss={cl_o['ood_unintercepted_miss']}/20, "
            f"CERT={cl_o['posterior_certified']}/20, FalseCert={cl_o['false_cert_count']}/{cl_o['posterior_certified']} "
            f"(95%UCB={cl_o['false_cert_95_ucb']*100:.2f}%)"
        ),
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all(c["passed"] for c in gate_checks) else "FAIL",
        seed=SEED,
        solver_versions={"skfem": skfem.__version__, "scipy": scipy.__version__, "numpy": np.__version__},
        lp_calls=stats.total_calls + cl_h["total_calls"] + cl_o["total_calls"],
        elapsed_seconds=time.perf_counter() - t0,
        gate_checks=gate_checks,
        inputs={"split_sizes": {"fit": 20, "holdout": 60, "ood": 20}, "fitted_env": fitted_env.to_dict()},
        results={"holdout_60": holdout_res, "ood_20": ood_res},
    )
    rp = write_receipt(receipt, out_dir)
    mp = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    update_sha256_manifest(PROJECT_ROOT, [Path(__file__).resolve(), rp], manifest_path=mp)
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
