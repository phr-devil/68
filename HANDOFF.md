# Research Handoff & Continuation Guide (`HANDOFF.md`)

> **Companion Handoff Package**: See [`active_perception_cert/handoff/01_PAPER_WRITING_BRIEF.md`](active_perception_cert/handoff/01_PAPER_WRITING_BRIEF.md) for paper figures/tables mapping & anti-hallucination guardrails, and [`active_perception_cert/LESSONS.md`](active_perception_cert/LESSONS.md) for the complete lineage & failure log.

## 1. Current Delivery Snapshot (`AP-v2.0` / `v2.0-final`)

- **Frozen Scope**: `exp01`–`exp13` all `GATE = PASS` (`43` core files SHA-256 verified, `0` errors).
- **Theory**: [`active_perception_cert/handoff/02_THEORY_COMPENDIUM.md`](active_perception_cert/handoff/02_THEORY_COMPENDIUM.md) (`AP-T-01` through `AP-T-13`, errata-resolved).
- **Empirical Evidence**: [`active_perception_cert/handoff/03_EXPERIMENTS_EVIDENCE.md`](active_perception_cert/handoff/03_EXPERIMENTS_EVIDENCE.md).

## 2. Explicit Scope & Non-Claims

- **No physical hardware experiments** have been conducted; all physical validation beyond the nominal model uses an independent 2D plane-stress `scikit-fem` continuum solver (`exp06`–`exp08`, `exp10`–`exp11`).
- **OOD boundary (`exp11`)**: On 60 unseen in-distribution FEM inclusions, hold-out coverage is `60/60` (`100.0%`, 95% Clopper-Pearson LCB = `95.13%`), while on 20 extreme OOD inclusions coverage drops to `8/20` (`40.0%`) with `7/20` empty-set abstentions.
- **High-dimensional scaling (`exp13`)**: Sub-50ms scaling at $N=8, 16, 32$ relies on banded ($w=1$) coupling with localized probing.

## 3. Recommended Continuation Tasks (for Authorized Future Work)

1. **Subgraph Decomposition for Dense Multi-Taxel Saturation (`GAP-01`)**: Extend `reparam_drift_inversion.py` with connected-component / graph-coloring decomposition so simultaneous saturation across all $N$ channels scales without $2^{T N}$ mode growth.
2. **Physical Tactile Hardware Validation (`GAP-02`)**: Calibrate $\hat{\rho}_i(p_t)$ on a real elastomer tactile array under controlled thermal/gain drift and test closed-loop `ceg_reparam_milp`.
3. **Time-Varying Drift Windowing (`GAP-03`)**: Add sliding-window or bounded-rate drift ($\|g_t - g_{t-1}\| \le \Delta_g$) to relax the static $(g, b)$ assumption.
