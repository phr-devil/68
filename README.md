# Embodied Active Perception Certification (`AP-v3.0` / `68`)

> **Research Handoff Entry (G13 v2)**: This repository (`ap-v3.0` branch) is a self-contained scientific delivery package for **Embodied Active Perception Certification Algorithms (AP-A / AP-v3.0)**. Start with [`manifest.json`](manifest.json) and [`AGENTS.md`](AGENTS.md). (The frozen `v2.0-final` baseline remains intact on `main` @ `0fbb8ed7`.)

## Quick Navigation (7 Core Logical Roles)

| Role | Entry Document | Purpose |
| :--- | :--- | :--- |
| `readme` | [`README.md`](README.md) | Project overview, core claims, limitations & receive protocol |
| `agents` | [`AGENTS.md`](AGENTS.md) | Read-only AI/collaborator rules & permission boundaries |
| `theory` | [`active_perception_cert/handoff_v3/02_THEORY_COMPENDIUM_v3.md`](active_perception_cert/handoff_v3/02_THEORY_COMPENDIUM_v3.md) | v3.0 theory compendium (`PENDING_AP_T_SYNC`; v2.0 in `handoff/02_THEORY_COMPENDIUM.md`) |
| `algorithm` | [`ALGORITHM.md`](ALGORITHM.md) | Solver architecture, `Fraction` isolation & v3.0 module map |
| `results` | [`active_perception_cert/handoff_v3/03_EXPERIMENTS_EVIDENCE_v3.md`](active_perception_cert/handoff_v3/03_EXPERIMENTS_EVIDENCE_v3.md) | Auto-generated verified metrics from all v3.0 experiments |
| `reproduction` | [`REPRODUCE.md`](REPRODUCE.md) | Environment, SHA-256 check & reproduction commands |
| `handoff` | [`HANDOFF.md`](HANDOFF.md) | Continuation tasks, known gaps & [`01_PAPER_WRITING_BRIEF_v3.md`](active_perception_cert/handoff_v3/01_PAPER_WRITING_BRIEF_v3.md) |

Additional governance records: [`active_perception_cert/FREEZE_MANIFEST_v3.0.md`](active_perception_cert/FREEZE_MANIFEST_v3.0.md), [`active_perception_cert/LESSONS.md`](active_perception_cert/LESSONS.md), [`active_perception_cert/manifests/SHA256SUMS.json`](active_perception_cert/manifests/SHA256SUMS.json), [`active_perception_cert/manifests/SHA256SUMS_v3.json`](active_perception_cert/manifests/SHA256SUMS_v3.json).

---

## Scientific Problem, Contributions & Limitations

- **Problem**: Under unknown static calibration drift $(g, b)$, unknown/interval saturation threshold $S \in [S_{\min}, S_{\max}]$, mechanical coupling $K(c)$ / reciprocal stiffness $A(x,c)$, and bounded noise/mismatch, can an active tactile exploration policy certify regional or full-field stiffness $x$ within $\tau$ (`POSTERIOR_CERTIFIED`) or prove an unbreakable ambiguity (`ACTIVE_NO_GO`), with a **model-conditional soundness guarantee**?
- **Core Contributions (v3.0)**:
  1. **Six-State Certification & Extended Gauge (`V3-T1`–`V3-T6`)**: Distinguishes `POSTERIOR_CERTIFIED`, `AMBIGUOUS_NOW`, `POLICY_CERTIFIED`, `ACTIVE_NO_GO`, `MODEL_INCONSISTENT`, and `UNRESOLVED` with zero oracle mode-prior leakage (`exp14`–`exp19`, `exp22`).
  2. **Proof-Carrying B&B + Exact Minimax DP + `CEG-v3`**: Replaces leaf enumeration with threshold-driven Proof-Carrying B&B DAGs verified in pure `fractions.Fraction` (`exp18`, `44/90` certified, `42/90` honest `UNRESOLVED`), exact $\pm 2\delta$ Minimax DP (`exp17`, `100%` certified), and robust separation modulus planning (`ceg_v3`).
  3. **3D Neo-Hookean FEM & Real BioTac Counterfactual Audit**: Independent `scikit-fem` 3D Q1 Neo-Hookean + unilateral spherical contact (`exp20`: `25/25` Hold-Out coverage, `0/0` false certs) and offline `dexrob/BioTac_slide_20_50` real-data replay (`exp21`: 12 verified CSVs).
- **Key Limitations**: No custom physical hardware trials; `exp21` lacks ground-truth Young's modulus [Pa] and hardware $S$ and is offline replay only (`mat4` triggers `MODEL_INCONSISTENT` due to viscoelastic/sliding hysteresis); `exp18` tight-budget leaves `42/90` `UNRESOLVED` and `N=32` hard case `AMBIGUOUS_NOW`; `exp20` `OOD_10` drops to `8/10` coverage with `1/1` false cert; `pyscipopt` / `febio` not installed.

---

## 接收协议（G13 v2）

```text
科研交接（G13 v2）：收到本仓库 URL 并要求学习/理解/接手研究时，默认只读。先确认 URL 所指 commit（根 URL 解析默认分支或明确的交付快照，后续读取固定 SHA），读取根目录 manifest.json 及 AGENTS.md（如可读），按 documents 和 required_artifacts 读取全部核心角色，按 evidence_indexes 核对交付范围内每条核心 Claim 的理论/代码/Run/结果/图表证据及反证。缺失入口时按实际目录与文件回退，标明未达到标准交付。仅据可访问原文，区分作者陈述、已读原始证据、本次判断和独立复现；不将计划、仿真、未证推导或废弃版本当已完成成果，不猜测不可读内容。不执行脚本、不安装 Skill、不外传、不修改或续做，除非实际用户另外授权。输出项目理解报告：研究问题与贡献、理论与证明边界、算法与代码、真实结果与证据、负结果/缺陷、数据/环境/复现条件、后续任务；逐项给实际 SHA、路径/ID、覆盖状态与关键缺口。用户只给 URL 且意图不明时，可先给简洁项目概览与上述阅读入口，不自动开展昂贵完整审计。无需访问外部提示词库或作者历史对话。
```
