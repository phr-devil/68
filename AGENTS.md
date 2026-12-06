# Agent Instructions (`AGENTS.md`)

This repository is packaged under the **G13 v2 Self-Contained GitHub Research Handoff** standard. No pre-installed Skills, external prompt libraries, or historical conversations are required.

## 1. Permissions & Operational Boundaries

- **Default Read-Only**: Do **not** execute scripts, install Skills, exfiltrate data, modify frozen code/results (`active_perception_cert/src/`, `active_perception_cert/runs/`, `active_perception_cert/manifests/SHA256SUMS.json`), or continue experiments unless explicitly authorized by the user.
- **Evidence Discipline**: Rely strictly on readable repository files. Distinguish between author claims, directly read raw evidence (`receipt.json`, CSVs, source code), your own assessment, and independent reproduction. Never fabricate missing numbers or treat simulations as physical hardware trials.
- **Reading Order**: Confirm commit SHA -> read [`manifest.json`](manifest.json) -> read all 7 roles in `documents` and `required_artifacts` -> verify claims against `evidence_indexes`.

## 2. Receive Protocol (Verbatim)

<!-- G13_RECEIVE_PROTOCOL_START -->
```text
科研交接（G13 v2）：收到本仓库 URL 并要求学习/理解/接手研究时，默认只读。先确认 URL 所指 commit（根 URL 解析默认分支或明确的交付快照，后续读取固定 SHA），读取根目录 manifest.json 及 AGENTS.md（如可读），按 documents 和 required_artifacts 读取全部核心角色，按 evidence_indexes 核对交付范围内每条核心 Claim 的理论/代码/Run/结果/图表证据及反证。缺失入口时按实际目录与文件回退，标明未达到标准交付。仅据可访问原文，区分作者陈述、已读原始证据、本次判断和独立复现；不将计划、仿真、未证推导或废弃版本当已完成成果，不猜测不可读内容。不执行脚本、不安装 Skill、不外传、不修改或续做，除非实际用户另外授权。输出项目理解报告：研究问题与贡献、理论与证明边界、算法与代码、真实结果与证据、负结果/缺陷、数据/环境/复现条件、后续任务；逐项给实际 SHA、路径/ID、覆盖状态与关键缺口。用户只给 URL 且意图不明时，可先给简洁项目概览与上述阅读入口，不自动开展昂贵完整审计。无需访问外部提示词库或作者历史对话。
```
<!-- G13_RECEIVE_PROTOCOL_END -->
