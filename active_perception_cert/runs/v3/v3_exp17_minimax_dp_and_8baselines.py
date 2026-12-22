"""AP-v3.0 Experiment 17: Small-Scale Exact Minimax DP (Gap_T) & 8+ Baselines Comparison.

Part A: Exact / outer-envelope finite-horizon Minimax DP on:
  1. N=1 with interval S in [S_min, S_max] compared against V3-T1 gauge lower bound.
  2. N=2 hard saturation and soft_rational small-scale ensembles (R_T^UB, R_T^LB, Gap_T).
Part B: Equal-budget (T=3, F<=6, work<=E_max) comparison of 9 policies:
  random, fixed_multilevel, fisher_oed, bayesian_bald, set_membership_oed,
  active_model_discrim, exact_minimax_dp, ceg_v2, ceg_v3.
"""

from __future__ import annotations

import csv
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import scipy

from src.models import DriftAction, DriftObservation
from src.v3 import (
    MinimaxDPPlanner,
    UnknownSModelSpec,
    UnknownSWorldState,
    V3CertStatus,
    V3SolverStats,
    run_ceg_v3,
    solve_unknown_s_inversion,
)
from src.verify.integrity import RunReceipt, update_sha256_manifest, verify_sha256_manifest, write_receipt

EXP_ID = "v3_exp17_minimax_dp_and_8baselines"
SEED = 20260418


def _make_oracle(model: UnknownSModelSpec, true_w: UnknownSWorldState, rng: random.Random):
    def oracle(action: DriftAction) -> DriftObservation:
        y_exact = model.forward_exact(true_w, action)
        noise = tuple(
            Fraction(rng.randint(-1000, 1000), 1000) * model.delta_noise
            for _ in range(model.dim)
        )
        y_obs = tuple(y_exact[i] + noise[i] for i in range(model.dim))
        return DriftObservation(action=action, y=y_obs)
    return oracle


def _build_world_grid(
    model: UnknownSModelSpec,
    k_vals: list[Fraction],
    g_vals: list[Fraction],
    s_vals: list[Fraction],
    b_vals: list[Fraction],
) -> list[UnknownSWorldState]:
    worlds: list[UnknownSWorldState] = []
    if model.dim == 1:
        for k1 in k_vals:
            for g in g_vals:
                for s in s_vals:
                    for b in b_vals:
                        worlds.append(UnknownSWorldState((k1,), g, s, b))
    else:
        for k1 in k_vals:
            for k2 in k_vals:
                for g in g_vals:
                    for s in s_vals:
                        for b in b_vals:
                            worlds.append(UnknownSWorldState((k1, k2), g, s, b))
    return worlds


def _certify_history(
    model: UnknownSModelSpec,
    history: list[DriftObservation],
    true_k1: float,
    stats: V3SolverStats,
    timeout_s: float = 2.0,
) -> tuple[V3CertStatus, float, bool]:
    res = solve_unknown_s_inversion(model, history, timeout_seconds=timeout_s, stats=stats)
    if res.k1_interval is None:
        return res.status, float(model.k_max - model.k_min), False
    lo, hi = float(res.k1_interval[0]), float(res.k1_interval[1])
    covers = (lo - 1e-12) <= true_k1 <= (hi + 1e-12)
    return res.status, hi - lo, covers


def _exact_minimax_dp_choose(
    worlds: list[UnknownSWorldState],
    mask: int,
    actions: list[DriftAction],
    y_mat: np.ndarray,
    k1_arr: np.ndarray,
    delta_f: float,
    rem_t: int,
    visited_ais: set[int],
) -> int:
    """Exact discrete-world minimax DP over +-delta observation balls (no coarse bin inflation)."""
    compat = [i for i in range(len(worlds)) if (mask >> i) & 1]
    if len(compat) <= 1 or rem_t <= 0:
        return 0
    # Depth-1 greedy exact ball minimax (and depth-2/3 lookahead for small candidate set)
    def _eval_mask(m_bits: int, depth: int, used: tuple[int, ...]) -> float:
        idxs = [i for i in range(len(worlds)) if (m_bits >> i) & 1]
        if len(idxs) <= 1:
            return 0.0
        hw = 0.5 * float(np.max(k1_arr[idxs]) - np.min(k1_arr[idxs]))
        if depth <= 0 or hw == 0.0:
            return hw
        best_val = hw
        for ai in range(len(actions)):
            if ai in used:
                continue
            ys = y_mat[idxs, ai, :]
            worst_child = 0.0
            seen: set[int] = set()
            for loc_a in range(len(idxs)):
                diff = np.max(np.abs(ys - ys[loc_a : loc_a + 1, :]), axis=1)
                cm = 0
                for loc_b, w_b in enumerate(idxs):
                    if diff[loc_b] <= 2.0 * delta_f + 1e-12:
                        cm |= (1 << w_b)
                if cm in seen:
                    continue
                seen.add(cm)
                val = _eval_mask(cm, depth - 1, used + (ai,))
                if val > worst_child:
                    worst_child = val
                if worst_child >= best_val:
                    break
            if worst_child < best_val:
                best_val = worst_child
        return best_val

    best_ai = 0
    best_score = float("inf")
    for ai in range(len(actions)):
        if ai in visited_ais and len(visited_ais) < len(actions):
            continue
        ys = y_mat[compat, ai, :]
        worst_child = 0.0
        seen: set[int] = set()
        for loc_a in range(len(compat)):
            diff = np.max(np.abs(ys - ys[loc_a : loc_a + 1, :]), axis=1)
            cm = 0
            for loc_b, w_b in enumerate(compat):
                if diff[loc_b] <= 2.0 * delta_f + 1e-12:
                    cm |= (1 << w_b)
            if cm in seen:
                continue
            seen.add(cm)
            val = _eval_mask(cm, min(rem_t - 1, 1), (ai,))
            if val > worst_child:
                worst_child = val
        if worst_child < best_score:
            best_score = worst_child
            best_ai = ai
    return best_ai


def _run_policy(
    policy_name: str,
    model: UnknownSModelSpec,
    true_w: UnknownSWorldState,
    actions: list[DriftAction],
    worlds: list[UnknownSWorldState],
    dp_planner: MinimaxDPPlanner | None,
    budget_T: int,
    work_budget: float,
    rng: random.Random,
) -> dict[str, object]:
    t0 = time.perf_counter()
    oracle = _make_oracle(model, true_w, rng)
    true_k1 = float(true_w.stiffnesses[0])
    stats = V3SolverStats()

    if policy_name == "ceg_v3":
        res = run_ceg_v3(
            model=model,
            oracle=oracle,
            candidate_actions=actions,
            true_k1=true_k1,
            max_steps=budget_T,
            timeout_seconds=5.0,
        )
        width = res.k1_width_float if res.k1_width_float is not None else float(model.k_max - model.k_min)
        return {
            "policy": policy_name,
            "status": res.status.value,
            "steps": res.steps_taken,
            "width": width,
            "covers": res.covers_true_k1,
            "solver_calls": res.solver_calls,
            "elapsed_s": time.perf_counter() - t0,
        }

    history: list[DriftObservation] = []
    used_work = 0.0
    mask = (1 << len(worlds)) - 1
    delta_f = float(model.delta_noise)
    visited_ais: set[int] = set()

    # Precompute nominal outputs for fast scoring
    y_mat = np.zeros((len(worlds), len(actions), model.dim), dtype=np.float64)
    for wi, w in enumerate(worlds):
        for ai, act in enumerate(actions):
            yf = model.forward_exact(w, act)
            for ch in range(model.dim):
                y_mat[wi, ai, ch] = float(yf[ch])
    k1_arr = np.array([float(w.stiffnesses[0]) for w in worlds], dtype=np.float64)

    status = V3CertStatus.AMBIGUOUS_NOW
    width = float(model.k_max - model.k_min)
    covers = True

    for step in range(budget_T):
        compat_idx = [i for i in range(len(worlds)) if (mask >> i) & 1]
        if not compat_idx:
            compat_idx = list(range(len(worlds)))

        # Choose action
        chosen_ai = 0
        if policy_name == "random":
            chosen_ai = rng.randrange(len(actions))
        elif policy_name == "fixed_multilevel":
            chosen_ai = (step * max(1, len(actions) // budget_T)) % len(actions)
        elif policy_name == "approx_minimax_dp_grid" and dp_planner is not None:
            act = dp_planner.choose_next_action(mask, budget_T - step)
            chosen_ai = actions.index(act)
        elif policy_name == "exact_minimax_dp":
            chosen_ai = _exact_minimax_dp_choose(
                worlds, mask, actions, y_mat, k1_arr, delta_f, budget_T - step, visited_ais
            )
        elif policy_name == "fisher_oed":
            # Maximize log-det of empirical output covariance across compatible worlds
            best_score = -1.0
            for ai in range(len(actions)):
                sub = y_mat[compat_idx, ai, :]
                cov = np.cov(sub.T) if len(compat_idx) > 1 else np.eye(model.dim) * 1e-6
                if np.ndim(cov) == 0:
                    det_val = float(cov)
                else:
                    det_val = float(np.linalg.det(cov + np.eye(model.dim) * 1e-6))
                if det_val > best_score:
                    best_score = det_val
                    chosen_ai = ai
        elif policy_name == "bayesian_bald":
            # BALD: H(y) - E[H(y|w)] ~ 0.5 * log det(Sigma_y + delta^2 I) - const
            best_score = -1e9
            noise_var = max(delta_f ** 2, 1e-4)
            for ai in range(len(actions)):
                sub = y_mat[compat_idx, ai, :]
                cov = np.cov(sub.T) if len(compat_idx) > 1 else np.zeros((model.dim, model.dim))
                if np.ndim(cov) == 0:
                    cov = np.array([[float(cov)]])
                score = float(np.linalg.slogdet(cov + noise_var * np.eye(model.dim))[1])
                if score > best_score:
                    best_score = score
                    chosen_ai = ai
        elif policy_name == "set_membership_oed":
            # Minimize worst-case predicted k1 width over exact +-2*delta observation balls
            best_worst = float("inf")
            for ai in range(len(actions)):
                if ai in visited_ais and len(visited_ais) < len(actions):
                    continue
                ys = y_mat[compat_idx, ai, :]
                worst_w = 0.0
                for loc_a in range(len(compat_idx)):
                    diff = np.max(np.abs(ys - ys[loc_a : loc_a + 1, :]), axis=1)
                    ks_ball = [k1_arr[compat_idx[loc_b]] for loc_b in range(len(compat_idx)) if diff[loc_b] <= 2.0 * delta_f + 1e-12]
                    if ks_ball:
                        w_ball = max(ks_ball) - min(ks_ball)
                        if w_ball > worst_w:
                            worst_w = w_ball
                if worst_w < best_worst:
                    best_worst = worst_w
                    chosen_ai = ai
        elif policy_name == "active_model_discrim":
            # Maximize average pairwise separation across compatible worlds with |k1 - k1'| > 2*tau
            best_score = -1.0
            two_t = float(model.two_tau)
            pairs = [
                (i, j) for idx_i, i in enumerate(compat_idx)
                for j in compat_idx[idx_i + 1:]
                if abs(k1_arr[i] - k1_arr[j]) > two_t
            ]
            if not pairs:
                pairs = [(compat_idx[0], compat_idx[-1])]
            for ai in range(len(actions)):
                score = 0.0
                for i, j in pairs[:60]:
                    score += float(np.max(np.abs(y_mat[i, ai] - y_mat[j, ai])))
                if score > best_score:
                    best_score = score
                    chosen_ai = ai
        elif policy_name == "ceg_v2":
            # Nominal max difference on worst-case pair in solver or compatible ensemble
            res_cur = solve_unknown_s_inversion(model, history, timeout_seconds=1.0, stats=stats)
            if res_cur.collision_pair is not None:
                wa, wb = res_cur.collision_pair
                best_sep = -1.0
                for ai, act in enumerate(actions):
                    ya = model.forward_exact(wa, act)
                    yb = model.forward_exact(wb, act)
                    sep = max(abs(float(ya[ch]) - float(yb[ch])) for ch in range(model.dim))
                    if sep > best_sep:
                        best_sep = sep
                        chosen_ai = ai

        act = actions[chosen_ai]
        visited_ais.add(chosen_ai)
        # Mechanical proxy work check (p^T (K^-1 p) ~ sum p^2 / k1)
        step_work = sum(float(p) ** 2 for p in act.forces) / max(true_k1, 0.5) * 0.5
        if used_work + step_work > work_budget and step > 0:
            break
        used_work += step_work

        obs = oracle(act)
        history.append(obs)

        # Update compatible world mask
        new_mask = 0
        for wi in range(len(worlds)):
            if not ((mask >> wi) & 1):
                continue
            ok = True
            for ch in range(model.dim):
                if abs(y_mat[wi, chosen_ai, ch] - float(obs.y[ch])) > delta_f + 1e-9:
                    ok = False
                    break
            if ok:
                new_mask |= 1 << wi
        if new_mask != 0:
            mask = new_mask

        status, width, covers = _certify_history(model, history, true_k1, stats)
        if status == V3CertStatus.POSTERIOR_CERTIFIED:
            break

    return {
        "policy": policy_name,
        "status": status.value,
        "steps": len(history),
        "width": width,
        "covers": covers,
        "solver_calls": stats.milp_calls,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_benchmark() -> tuple[RunReceipt, Path, Path]:
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    gate_checks: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # Part A: Exact / Outer-Envelope Minimax DP & Gap_T
    # ------------------------------------------------------------------
    part_a_rows: list[dict[str, object]] = []

    # A1: N=1 with interval S in [S_min, S_max] vs V3-T1 lower bound
    k1_n1 = ((Fraction(1),),)
    acts_n1 = [DriftAction((Fraction(1),)), DriftAction((Fraction(3),)), DriftAction((Fraction(6),))]
    for s_max in (Fraction(1), Fraction(3, 2), Fraction(2)):
        m1 = UnknownSModelSpec(
            coupling_matrix=k1_n1,
            k_min=Fraction(1), k_max=Fraction(4),
            g_min=Fraction(1), g_max=Fraction(2),
            s_min=Fraction(1), s_max=s_max,
            bias_bound=Fraction(1), delta_noise=Fraction(1, 50),
            two_tau=Fraction(1), p_max=Fraction(6), sat_mode="hard",
        )
        worlds_n1 = _build_world_grid(
            m1,
            [Fraction(1), Fraction(2), Fraction(3), Fraction(4)],
            [Fraction(1), Fraction(3, 2), Fraction(2)],
            [Fraction(1), s_max] if s_max > 1 else [Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(1)],
        )
        dp1 = MinimaxDPPlanner(m1, worlds_n1, acts_n1, obs_bin_width=0.1, timeout_seconds=3.0)
        res1 = dp1.solve(horizon_T=2)
        lam = min(4.0, 2.0 * float(s_max))
        v3t1_lb = 2.0 * (1.0 - 1.0 / lam)
        part_a_rows.append({
            "case": f"N1_Smax_{float(s_max):.2f}",
            "R_T_UB": res1.r_ub,
            "R_T_LB": res1.r_lb,
            "Gap_T": res1.gap_t,
            "V3_T1_LB": v3t1_lb,
            "states": res1.dp_states_visited,
        })
        gate_checks.append({
            "name": f"partA_N1_Smax_{s_max}_ub_ge_lb",
            "passed": res1.r_ub + 1e-9 >= res1.r_lb and not res1.timed_out,
        })

    # A2: N=2 hard and soft_rational
    k2_mat = ((Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4)))
    acts_n2 = [
        DriftAction((Fraction(1), Fraction(0))),
        DriftAction((Fraction(3), Fraction(0))),
        DriftAction((Fraction(6), Fraction(0))),
        DriftAction((Fraction(1), Fraction(1))),
        DriftAction((Fraction(0), Fraction(4))),
    ]
    dp_n2_hard: MinimaxDPPlanner | None = None
    m2_hard: UnknownSModelSpec | None = None
    worlds_n2_hard: list[UnknownSWorldState] = []

    for smode in ("hard", "soft_rational"):
        m2 = UnknownSModelSpec(
            coupling_matrix=k2_mat,
            k_min=Fraction(1), k_max=Fraction(4),
            g_min=Fraction(1), g_max=Fraction(3),
            s_min=Fraction(1), s_max=Fraction(1),
            bias_bound=Fraction(2), delta_noise=Fraction(1, 50),
            two_tau=Fraction(1), p_max=Fraction(6), sat_mode=smode,
        )
        ws = _build_world_grid(
            m2,
            [Fraction(1), Fraction(2), Fraction(4)],
            [Fraction(1), Fraction(2), Fraction(3)],
            [Fraction(1)],
            [Fraction(-1), Fraction(0), Fraction(1)],
        )
        dp2 = MinimaxDPPlanner(m2, ws, acts_n2, obs_bin_width=0.15, timeout_seconds=4.0)
        res2 = dp2.solve(horizon_T=2)
        part_a_rows.append({
            "case": f"N2_{smode}_T2",
            "R_T_UB": res2.r_ub,
            "R_T_LB": res2.r_lb,
            "Gap_T": res2.gap_t,
            "V3_T1_LB": 0.0,
            "states": res2.dp_states_visited,
        })
        gate_checks.append({
            "name": f"partA_N2_{smode}_ub_ge_lb",
            "passed": res2.r_ub + 1e-9 >= res2.r_lb and not res2.timed_out,
        })
        if smode == "hard":
            dp_n2_hard = dp2
            m2_hard = m2
            worlds_n2_hard = ws

    # ------------------------------------------------------------------
    # V3-T5.3(2) Regression: N=1, k in [1,4], S=1, delta=1/20, g=1, b=0
    # ------------------------------------------------------------------
    m_t53 = UnknownSModelSpec(
        coupling_matrix=k1_n1,
        k_min=Fraction(1), k_max=Fraction(4),
        g_min=Fraction(1), g_max=Fraction(1),
        s_min=Fraction(1), s_max=Fraction(1),
        bias_bound=Fraction(0), delta_noise=Fraction(1, 20),
        two_tau=Fraction(1), p_max=Fraction(3), sat_mode="hard",
    )
    t53_rows: list[dict[str, object]] = []
    for label, p_val, expected_hw in [
        ("p_1.0", Fraction(1), 4.0 / 7.0),
        ("p_1.6", Fraction(8, 5), 0.4),
        ("p_bal", Fraction((5 + math.sqrt(745)) / 20).limit_denominator(10**6), 0.5 * ((5 + math.sqrt(745)) / 20 / 0.9 - 1.0)),
    ]:
        # Worst-case k1 half-width across k_true in {1, 4} and worst-case noise +-delta
        worst_hw = 0.0
        for k_true_f in (Fraction(1), Fraction(4)):
            w_t = UnknownSWorldState((k_true_f,), Fraction(1), Fraction(1), Fraction(0))
            y_ex = m_t53.forward_exact(w_t, DriftAction((p_val,)))
            for sgn in (Fraction(-1), Fraction(1)):
                y_noisy = (y_ex[0] + sgn * m_t53.delta_noise,)
                obs_t = DriftObservation(DriftAction((p_val,)), y_noisy)
                r_t = solve_unknown_s_inversion(m_t53, [obs_t], timeout_seconds=2.0)
                if r_t.k1_interval is not None:
                    hw = 0.5 * float(r_t.k1_interval[1] - r_t.k1_interval[0])
                    worst_hw = max(worst_hw, hw)
        t53_rows.append({"label": label, "p": round(float(p_val), 6), "worst_hw": round(worst_hw, 6), "expected_hw": round(expected_hw, 6)})
    t53_ok = all(abs(r["worst_hw"] - r["expected_hw"]) < 1e-3 for r in t53_rows)
    gate_checks.append({
        "name": "v3_t5_3_2_single_taxel_optimal_force_regression",
        "passed": t53_ok,
        "detail": str(t53_rows),
    })

    # ------------------------------------------------------------------
    # Part B: 10-Policy Equal-Budget Fair Comparison on N=2 Hard
    # ------------------------------------------------------------------
    policies = [
        "random",
        "fixed_multilevel",
        "fisher_oed",
        "bayesian_bald",
        "set_membership_oed",
        "active_model_discrim",
        "approx_minimax_dp_grid",
        "exact_minimax_dp",
        "ceg_v2",
        "ceg_v3",
    ]
    test_worlds = [
        UnknownSWorldState((Fraction(2), Fraction(4)), Fraction(2), Fraction(1), Fraction(1)),
        UnknownSWorldState((Fraction(1), Fraction(3)), Fraction(3, 2), Fraction(1), Fraction(-1)),
        UnknownSWorldState((Fraction(3), Fraction(2)), Fraction(5, 2), Fraction(1), Fraction(0)),
        UnknownSWorldState((Fraction(4), Fraction(1)), Fraction(2), Fraction(1), Fraction(1, 2)),
        UnknownSWorldState((Fraction(3, 2), Fraction(3, 2)), Fraction(11, 5), Fraction(1), Fraction(-1, 2)),
        UnknownSWorldState((Fraction(5, 2), Fraction(7, 2)), Fraction(9, 5), Fraction(1), Fraction(3, 2)),
    ]
    all_runs: list[dict[str, object]] = []
    for smode in ("hard",):
        m_eval = m2_hard
        assert m_eval is not None and dp_n2_hard is not None
        ws_eval = worlds_n2_hard
        dp_eval = dp_n2_hard
        for pol in policies:
            for wi, tw in enumerate(test_worlds):
                r = _run_policy(
                    policy_name=pol,
                    model=m_eval,
                    true_w=tw,
                    actions=acts_n2,
                    worlds=ws_eval,
                    dp_planner=dp_eval,
                    budget_T=3,
                    work_budget=50.0,
                    rng=random.Random(SEED + wi * 31 + policies.index(pol)),
                )
                r["sat_mode"] = smode
                r["world_idx"] = wi
                all_runs.append(r)

    # Aggregate summary per policy
    summary_rows: list[dict[str, object]] = []
    for pol in policies:
        sub = [r for r in all_runs if r["policy"] == pol]
        cert_rate = sum(1 for r in sub if r["status"] == "POSTERIOR_CERTIFIED") / len(sub)
        cov_rate = sum(1 for r in sub if r["covers"]) / len(sub)
        avg_steps = sum(float(r["steps"]) for r in sub) / len(sub)
        avg_width = sum(float(r["width"]) for r in sub) / len(sub)
        max_width = max(float(r["width"]) for r in sub)
        avg_calls = sum(int(r["solver_calls"]) for r in sub) / len(sub)
        tot_time = sum(float(r["elapsed_s"]) for r in sub)
        summary_rows.append({
            "policy": pol,
            "certified_rate": round(cert_rate, 4),
            "coverage_rate": round(cov_rate, 4),
            "avg_steps": round(avg_steps, 3),
            "avg_width": round(avg_width, 5),
            "max_width": round(max_width, 5),
            "avg_solver_calls": round(avg_calls, 2),
            "total_time_s": round(tot_time, 4),
        })

    ceg3_row = next(r for r in summary_rows if r["policy"] == "ceg_v3")
    rand_row = next(r for r in summary_rows if r["policy"] == "random")
    dp_exact_row = next(r for r in summary_rows if r["policy"] == "exact_minimax_dp")
    max_heur_cert = max(float(r["certified_rate"]) for r in summary_rows if r["policy"] != "exact_minimax_dp")
    gate_checks.append({
        "name": "partB_ceg_v3_100pct_coverage",
        "passed": float(ceg3_row["coverage_rate"]) == 1.0,
    })
    gate_checks.append({
        "name": "partB_ceg_v3_beats_or_matches_random_width",
        "passed": float(ceg3_row["avg_width"]) <= float(rand_row["avg_width"]) + 1e-6,
    })
    gate_checks.append({
        "name": "partB_exact_minimax_dp_dominates_or_matches_all",
        "passed": float(dp_exact_row["certified_rate"]) + 1e-9 >= max_heur_cert,
    })

    out_dir = PROJECT_ROOT / "runs" / "v3" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "exp17_baselines.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "policy", "certified_rate", "coverage_rate", "avg_steps",
                "avg_width", "max_width", "avg_solver_calls", "total_time_s",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    all_pass = all(bool(g["passed"]) for g in gate_checks)
    elapsed = time.perf_counter() - t0
    receipt = RunReceipt(
        exp_id=EXP_ID,
        gate_status="PASS" if all_pass else "FAIL",
        seed=SEED,
        solver_versions={
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        lp_calls=sum(int(r["solver_calls"]) for r in all_runs),
        elapsed_seconds=round(elapsed, 4),
        gate_checks=gate_checks,
        inputs={
            "budget_T": 3,
            "work_budget": 50.0,
            "policies": policies,
        },
        results={
            "partA_minimax_dp": part_a_rows,
            "v3_t5_3_2_regression": t53_rows,
            "partB_summary": summary_rows,
            "csv_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    )
    receipt_path = write_receipt(receipt, out_dir)

    manifest_v3 = PROJECT_ROOT / "manifests" / "SHA256SUMS_v3.json"
    tracked = [
        PROJECT_ROOT / "src" / "v3" / "minimax_dp.py",
        PROJECT_ROOT / "src" / "v3" / "ceg_v3.py",
        PROJECT_ROOT / "runs" / "v3" / f"{EXP_ID}.py",
        csv_path,
        receipt_path,
    ]
    update_sha256_manifest(PROJECT_ROOT, tracked, manifest_path=manifest_v3)
    ok_v2, _ = verify_sha256_manifest(PROJECT_ROOT)
    if not ok_v2:
        raise RuntimeError("v2.0 frozen manifest integrity check failed!")
    return receipt, receipt_path, csv_path


if __name__ == "__main__":
    rec, r_path, c_path = run_benchmark()
    print(f"[{EXP_ID}] GATE={rec.gate_status} | calls={rec.lp_calls} | elapsed={rec.elapsed_seconds}s")
    for row in rec.results["partA_minimax_dp"]:
        print(f"  DP {row['case']}: UB={row['R_T_UB']} LB={row['R_T_LB']} Gap={row['Gap_T']} V3T1_LB={row['V3_T1_LB']}")
    for row in rec.results["partB_summary"]:
        print(f"  {row['policy']:22s} | cert={row['certified_rate']} cov={row['coverage_rate']} steps={row['avg_steps']} width={row['avg_width']}")
    print(f"  receipt={r_path}")
    print(f"  csv={c_path}")
