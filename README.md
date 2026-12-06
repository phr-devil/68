# Embodied Active Perception Certification (`AP-v2.0` / `68`)

> **Research Handoff Entry (G13 v2)**: This repository is a self-contained scientific delivery package for **Embodied Active Perception Certification Algorithms (AP-A)**. Start with [`manifest.json`](manifest.json) and [`AGENTS.md`](AGENTS.md).

## Quick Navigation (7 Core Logical Roles)

| Role | Entry Document | Purpose |
| :--- | :--- | :--- |
| `readme` | [`README.md`](README.md) | Project overview, core claims, limitations & receive protocol |
| `agents` | [`AGENTS.md`](AGENTS.md) | Read-only AI/collaborator rules & permission boundaries |
| `theory` | [`active_perception_cert/handoff/02_THEORY_COMPENDIUM.md`](active_perception_cert/handoff/02_THEORY_COMPENDIUM.md) | Authoritative v2.0 theory (`AP-T-01`–`AP-T-13`, errata-resolved) |
| `algorithm` | [`ALGORITHM.md`](ALGORITHM.md) | Solver architecture, `Fraction` isolation & module map |
| `results` | [`active_perception_cert/handoff/03_EXPERIMENTS_EVIDENCE.md`](active_perception_cert/handoff/03_EXPERIMENTS_EVIDENCE.md) | Auto-generated verified metrics from `exp01`–`exp13` |
| `reproduction` | [`REPRODUCE.md`](REPRODUCE.md) | Environment, SHA-256 check & `exp01`–`exp13` commands |
| `handoff` | [`HANDOFF.md`](HANDOFF.md) | Continuation tasks, known gaps & [`01_PAPER_WRITING_BRIEF.md`](active_perception_cert/handoff/01_PAPER_WRITING_BRIEF.md) |

Additional governance records: [`active_perception_cert/FREEZE_MANIFEST_v2.0.md`](active_perception_cert/FREEZE_MANIFEST_v2.0.md), [`active_perception_cert/LESSONS.md`](active_perception_cert/LESSONS.md), [`active_perception_cert/manifests/SHA256SUMS.json`](active_perception_cert/manifests/SHA256SUMS.json).

---

## Scientific Problem, Contributions & Limitations

- **Problem**: Under unknown static calibration drift $(g, b)$ and bounded noise/mismatch, can an active tactile pressing policy certify regional stiffness $k_1$ within $\tau$ (`SEPARATED`) or prove an unbreakable ambiguity (`COLLISION`), with **zero false safety**?
- **Core Contributions**:
  1. **Endogenous Calibration via Saturation & Coupling (`AP-T-01`–`AP-T-13`)**: Proves linear-regime scale-invariance `ACTIVE_NO_GO` (`AP-T-03`) and shows how saturation break-in + mechanical coupling $K(c)$ break $(g, b)$ drift even without a zero-force anchor ($p_{\min} > 0$).
  2. **Pure-Stdlib `Fraction` Verification Isolation**: Floating-point HiGHS LP/MILP (`q_i = g / k_i` reparameterization) only proposes candidates; every final verdict is independently certified in `fractions.Fraction` via Neumaier-Shcherbina dual bounds.
  3. **Independent 2D `scikit-fem` Continuum Validation**: Zero-leakage 3-split evaluation (`exp11`: 20 Fit / 60 Hold-Out = `60/60` coverage, 95% Clopper-Pearson LCB = `95.13%` / 20 OOD = `8/20` coverage) and fair shared-solver `wcd_reparam_milp` attribution (`exp10`).
- **Key Limitations**: No physical hardware experiments; OOD extreme specimens drop to `40.0%` coverage with `7/20` empty abstentions (`exp11`); static $(g, b)$ assumed within an episode; $N=32$ sub-50ms scaling (`exp13`) relies on banded ($w=1$) coupling + localized probing.

---

## 接收协议（G13 v2）

```text
科研交接（G13 v2）：收到本仓库 URL 并要求学习/理解/接手研究时，默认只读。先确认 URL 所指 commit（根 URL 解析默认分支或明确的交付快照，后续读取固定 SHA），读取根目录 manifest.json 及 AGENTS.md（如可读），按 documents 和 required_artifacts 读取全部核心角色，按 evidence_indexes 核对交付范围内每条核心 Claim 的理论/代码/Run/结果/图表证据及反证。缺失入口时按实际目录与文件回退，标明未达到标准交付。仅据可访问原文，区分作者陈述、已读原始证据、本次判断和独立复现；不将计划、仿真、未证推导或废弃版本当已完成成果，不猜测不可读内容。不执行脚本、不安装 Skill、不外传、不修改或续做，除非实际用户另外授权。输出项目理解报告：研究问题与贡献、理论与证明边界、算法与代码、真实结果与证据、负结果/缺陷、数据/环境/复现条件、后续任务；逐项给实际 SHA、路径/ID、覆盖状态与关键缺口。用户只给 URL 且意图不明时，可先给简洁项目概览与上述阅读入口，不自动开展昂贵完整审计。无需访问外部提示词库或作者历史对话。
```
