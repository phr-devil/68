# Embodied Active Perception Limits (AP) — v3.0 理论定稿总文档（第 1–6 章）

---

## 第 1 章：项目定位、六态认证语义与 `model-conditional soundness` 声明

### 1.1 项目定位与核心科学命题

- **项目名称**：项目 68 — AP-v3.0（*Embodied Active Perception Limits*，具身主动感知中的物理可辨识性极限与对称性破缺机制）。
- **核心科学命题**：在未知静态标定 $(g, b)$、有界噪声与模型失配下，系统刻画触觉阵列主动感知的可辨识性边界与对称性破缺机制：
  1. 饱和非线性本身不能创造绝对物理尺度，已知饱和阈值 $S$（或其先验区间）或已知耦合刚度 $c$ 才是最小物理参考（`V3-T1`、`V3-T6`）；
  2. 消除饱和模式 Oracle 泄漏与历史数学漏洞，建立 $(N+2)$ 增广秩条件与任务级认证阈值（`V3-T2`）；
  3. 明确机械耦合的必要性仅存在于受限执行器条件，基于完整 $4\times 4$ 矩阵 $H(c)$ 确立内点最优灵敏度（`V3-T3`）；
  4. 确立平滑软饱和单通道三载荷全局唯一辨识与 $T_{\min}=3$（`V3-T4`）；
  5. 建立闭环主动感知 Minimax 博弈、Bellman 递归与小规模紧致上下界（`V3-T5`）；
  6. 建立 Maxwell–Betti 互易弹簧网络、力控/位控可辨识相变与真实弹性机械功协同设计（`V3-T6`），并通过相关物理残差引理（`V3-L1`）与连续体割线刚度投影界（`V3-L2`）桥接 3D 非线性超弹性连续体仿真。

### 1.2 六态认证语义表与 `model-conditional soundness` 声明

- **可靠性表述规范**：全项目统一采用 **`model-conditional soundness guarantee`**（模型条件可靠性保证）：当且仅当真实物理系统满足所声明的观测算子、先验参数盒、噪声盒及失配残差包络假设时，系统签发的认证结论具有严格数学可靠性。
- **六态认证语义表**（严格区分当前后验、策略存在性、策略全称性与模型相容性）：

| 认证状态 | 量词层级 | 严格数学语义 |
| --- | --- | --- |
| `POSTERIOR_CERTIFIED` | 当前后验（已观测 $y_{0:t-1}$） | 在当前已观测历史下，所有与观测一致的合法参数集在目标刚度上的 $L_\infty$ 直径 $\le 2\tau$（中点估计器最坏绝对误差 $\le \tau$）。 |
| `AMBIGUOUS_NOW` | 当前后验（已观测 $y_{0:t-1}$） | 在当前已观测历史下，仍存在至少一对合法一致状态满足 $\Vert{}x - x'\Vert{}_\infty > 2\tau$（局部任务为 $\vert{}k_1 - k_1'\vert{} > 2\tau$），但尚未排除后续动作破局的可能。 |
| `POLICY_CERTIFIED` | 策略存在性（$\exists \pi \in \Pi_{\text{CL}}$） | 存在合法闭环自适应策略 $\pi$，保证对任意合法真值与扰动轨迹，终态均达到 `POSTERIOR_CERTIFIED`。 |
| `ACTIVE_NO_GO` | 策略全称性（$\forall \pi \in \Pi_{\text{CL}}$） | 对任意合法闭环自适应策略 $\pi$ 与任意估计器 $\hat{x}$，均存在不可区分的危险碰撞对（最坏绝对误差 $> \tau$）。 |
| `MODEL_INCONSISTENT` | 模型相容性 | 当前观测与先验物理域、噪声盒及失配包络的交集为空集（反证至少一项模型假设被违背）。 |
| `UNRESOLVED` | 求解器 / 解析界限 | 当前解析判据或计算预算下未能完成上述五态的严格归类。 |

### 1.3 饱和模式三分法（零 Oracle 泄漏规范）

在未知 $(x, g, b)$ 与有界噪声 $\delta$ 下，严禁依赖未知真值先验来假定某通道处于饱和或线性模式。对任意通道观测 $(u_t, y_{t,i})$ 与当前一致集 $\mathcal{W}_t$，严格区分：

1. **Possible saturation（可能饱和）**：$\max_{w \in \mathcal{W}_t} z_{t,i}(w) \ge S$。
2. **Guaranteed saturation（保证饱和）**：$\min_{w \in \mathcal{W}_t} z_{t,i}(w) \ge S$。
3. **Certified mode identification（认证模式识别）**：通过已知动作与已观测数据 $y_{0:t}$，反证出后验一致集 $\mathcal{W}_{\text{post}}$ 中所有参数点具有完全相同的饱和指示向量 $\mathbf{m}_t \in \{0, 1\}^N$。

### 1.4 三类物理执行器动作空间分类

1. **受限动作空间（单执行器 / 固定背景预压）**：仅能调节主通道力 $p_{t,1}$，非激励通道锁定在固定预压 $p_{t,j} \equiv p_{\min} > 0$。
2. **一般动作空间（多执行器独立控制）**：可独立调节各通道非负载荷 $p_{t,i} \ge p_{\min} \ge 0$。
3. **刚性压头耦合动作空间**：载荷受刚性几何位移约束（统一位移 $d = d_0 \mathbf{1}$ 或单边非负受压倾斜位姿 $d = (d_1, d_2)^\top$），有无总反力测量 $F = \mathbf{1}^\top p$ 决定可辨识相变。

---

## 第 2 章：全局统一符号表与策略/物理模型形式化

### 2.1 全局统一符号表

| 符号 | 定义与物理量纲 | 取值域 / 约束 |
| --- | --- | --- |
| $N$ | 传感器阵列阵元数量 | $N \ge 1$ |
| $x = (k_1, \dots, k_N)^\top$ | 未知局部刚度向量（$\text{N/m}$） | $\mathcal{X} = [k_{\min}, k_{\max}]^N,\; 0 < k_{\min} < k_{\max}$ |
| $s,\; q$ | 柔度 $s_j = 1/k_j$；增益-柔度重参数化 $q_j = g/k_j$ | $s_j \in [1/k_{\max}, 1/k_{\min}],\; q_j \in [g_{\min}/k_{\max}, g_{\max}/k_{\min}]$ |
| $t,\; \beta$ | 逆增益 $t = 1/g$ 与归一化偏置 $\beta = b/g$ | $t \in [1/g_{\max}, 1/g_{\min}],\; \beta \in [-Bt, Bt]$ |
| $A,\; r$ | `soft_rational` 重参数化变量 $A = gS,\; r = kS$ | $A > 0,\; r > 0$ |
| $u_t,\; p_t = \mathcal{T}(u_t)$ | 第 $t$ 步控制动作与非负接触力向量（$\text{N}$） | $p_t \in \mathbb{R}_{\ge 0}^N$；2 阵元特例 $p_t = F_t(\alpha_t, 1-\alpha_t)^\top,\; \alpha_t \in [0,1]$ |
| $p_{\min},\; F_{\text{peak}}$ | 逐通道最小背景预压；峰值力上限（$\text{N}$） | $p_{t,i} \ge p_{\min} \ge 0,\; F_t \le F_{\text{peak}}$ |
| $K,\; c$ | 线性读出耦合矩阵；耦合系数 / 耦合弹簧刚度 | 线性模型 $K(c)=\begin{bmatrix}1-c&c\\c&1-c\end{bmatrix}, c\in[0,0.5)$；互易模型 $c \ge 0$ |
| $L(c),\; A(x,c),\; H$ | 图拉普拉斯阵；互易刚度阵 $A(x,c)=\operatorname{diag}(k)+L(c)$；读出阵 | $L(c) \succeq 0$，$A(x,c) \succ 0$，$H \in \mathbb{R}_{\ge 0}^{N\times N}$ |
| $H(c),\; \tilde{H}(c)$ | 2 阵元完整四方程系数阵及其量纲归一化阵 | $H(c) \in \mathbb{R}^{4\times 4}$，$\tilde{H}(c) = H(c)D$（$D \succ 0$ 对角） |
| $S$ | 饱和拐点 / 特征阈值（$\text{m}$） | $S > 0$（区间先验时 $S \in [S_{\min}, S_{\max}],\; 0 < S_{\min} \le S_{\max}$） |
| $\theta = (g, b)$ | 未知静态标定参数（共享正增益与共享偏置） | $g \in [g_{\min}, g_{\max}]\;(g_{\min}>0),\; b \in [-B, B]\;(B \ge 0)$ |
| $\delta,\; \rho,\; \hat{\rho}_i(p_t)$ | 加性噪声上界；常数失配；力相关失配包络 | $\Vert{}e_t\Vert{}_\infty \le \delta$；$\hat{\rho}_i(p_t) = \gamma_0 + \gamma_{\text{diag}}p_{t,i} + \gamma_{\text{cross}}\sum_{j\neq i}p_{t,j}$ |
| $\eta_{t,i}(g)$ | 单世界闭盒总扰动半径 | $\eta_{t,i}(g) = \delta + g\hat{\rho}_i(p_t)$ |
| $\Phi(p_t)\xi + r_{\text{rem},t}$ | 相关物理残差分解（共享特征矩阵 + 共享隐参数 + 残余） | $\xi \in \Xi \subset \mathbb{R}^m$（紧凸），$\Vert{}r_{\text{rem},t}\Vert{}_\infty \le \rho_{\text{rem}}$ |
| $\tau,\; \mathcal{D}_\tau$ | 刚度绝对误差容忍上界；危险世界对集合 | $\mathcal{D}_\tau = \{(w, w') \in \mathcal{W}^2 : \Vert{}x(w) - x(w')\Vert{}_\infty > 2\tau\}$ |
| $m(w,w';u),\; M_T(U)$ | 单动作鲁棒分离模量；$T$ 步联合分离模量 | $m = \max_i[\vert{}h_i(w,u)-h_i(w',u)\vert{} - \eta_i(w,u) - \eta_i(w',u)]$ |
| $\mathcal{O}_T,\; M_{\text{aug}}$ | 跨 $T$ 步堆叠可观性阵；含饱和行 $(N+2)$ 增广阵 | $\mathcal{O}_T \in \mathbb{R}^{(TN)\times N}$；$M_{\text{aug}} \in \mathbb{R}^{(TN+1)\times(N+2)}$ |
| $\lambda_{\max},\; \Lambda$ | 尺度对称群上限 | $\lambda_{\max} = \min\{\frac{k_{\max}}{k_{\min}}, \frac{g_{\max}}{g_{\min}}\}$；$\Lambda = \min\{\lambda_{\max}, \frac{S_{\max}}{S_{\min}}\}$ |
| $E_{\text{mech}},\; E_{\text{budget}}$ | 准静态真实弹性机械功（$\text{J}$）与能量预算 | $E_{\text{mech}} = \sum_{t=0}^{T-1}\frac{1}{2}p_t^\top A(x,c)^{-1}p_t \le E_{\text{budget}}$ |
| $k_{j,\text{sec}}(p_{\text{ref}})$ | 3D 连续体在参考载荷 $p_{\text{ref}}$ 下的割线有效刚度代理 | $k_{j,\text{sec}} = \frac{p_{\text{ref},j} - (L(c)d(p_{\text{ref}}))_j}{d_j(p_{\text{ref}})} > 0$ |
| $\pi,\; R_T^*,\; \mathrm{Gap}_T$ | 闭环策略；Minimax 最优风险；上下界最优性差距 | $\mathrm{Gap}_T = R_T^{\text{UB}} - R_T^{\text{LB}} \ge 0$ |

### 2.2 物理力学、非线性观测与残差模型

1. **力学传播模型**：
   - 线性读出耦合基准模型（用于 `V3-T1`–`V3-T4`）：局部形变 $d_j(x, u_t) = p_{t,j}/k_j$，耦合形变 $z_t(x, u_t) = K d(x, u_t)$。
   - 能量一致 Maxwell–Betti 互易弹簧网络模型（`V3-T6` 主模型）：区分力学传播与读出混合，
   $$A(x, c) = \operatorname{diag}(k) + L(c), \qquad d = A(x, c)^{-1} p, \qquad z = H d$$
2. **两类标称非线性观测算子**：
   - 硬饱和：$h_{\text{hard}}(x, g, b; S, u_t) = g \cdot \operatorname{clip}(z_t, 0, S) + b\mathbf{1}$。
   - 平滑软饱和（`soft_rational`）：$h_{\text{soft}}(x, g, b; S, u_t) = g \cdot \phi_S(z_t) + b\mathbf{1}$，其中 $\phi_S(z) = \frac{Sz}{S+z}$（单通道无耦合时等价于 $y(p) = b + \frac{Ap}{r+p} + e$）。
3. **噪声与失配残差模型**：
   - 独立盒式失配：$y_t = h_{\text{nom}}(w, u_t) + r_t + e_t$，$\Vert{}e_t\Vert{}_\infty \le \delta$，$\vert{}r_{t,i}\vert{} \le g\hat{\rho}_i(p_t)$。
   - 相关物理残差（`V3-L1`）：$r_t = \Phi(p_t)\xi + r_{\text{rem}, t}$，$\xi \in \Xi$，$\Vert{}r_{\text{rem}, t}\Vert{}_\infty \le \rho_{\text{rem}}$。

### 2.3 三层次策略空间形式化

策略空间满足严格包含关系 $\Pi_{\text{fix}} \subset \Pi_{\text{OL}} \subset \Pi_{\text{CL}}$，对应 Minimax 风险满足 $R_1^{\text{fix}} \ge R_T^{\text{OL}} \ge R_T^{\text{CL}} \triangleq R_T^*$：

1. 固定单步动作 $\Pi_{\text{fix}} = \{u_0 \in \mathcal{U}\}$；
2. 开环动作序列 $\Pi_{\text{OL}} = \{u_{0:T-1} \in \mathcal{U}^T\}$；
3. 闭环反馈自适应策略 $\Pi_{\text{CL}} = \{\pi = (\pi_0, \pi_1(y_0), \dots, \pi_{T-1}(y_{0:T-2})) : \pi_t \text{ 可测且值域在 } \mathcal{U}\}$。

---

## 第 3 章：v2.0 → v3.0 定理映射与 P0 勘误台账

### 3.1 `AP-T-01` 至 `AP-T-13` 逐条映射与处置状态表

| 原编号 | 核心内容 | v3.0 处置状态 | 最终归属 / 替代去向 |
| --- | --- | --- | --- |
| `AP-T-01` | 静态均压双通道全饱和平台死锁充要条件 | 保留（已知标定基准） | 保留为静态死锁基准 |
| `AP-T-02` | 主动按压打破饱和死锁充要条件 | 收缩修正（补平台外溢出与过渡区） | 并入 `V3-T2.2` |
| `AP-T-03` | 线性区尺度不变性与双侧饱和解耦 | 升级重构（扩展至 $S$ 群与四类参考） | 并入 `V3-T1` |
| `AP-T-04` | 跨帧逆增益变换 $(t=1/g, \beta=b/g)$ 消元律 | 保留（配合外层 $t$ 扫描规范） | 保留为反演代数基础 |
| `AP-T-05` | 有界噪声下上饱和最小力与双锚点增益区间 | 重构（引入三分法，消除 Oracle 泄漏） | 并入 `V3-T2.3` |
| `AP-T-06` | 耦合衰减器 $T=2$ 步三方程差分消元 | 重构（废弃三方程判据，补第 4 观测） | 并入 `V3-T2.4` |
| `AP-T-07` | 单侧上饱和单帧增益收缩失效阈值 $B_{\text{crit}}$ | 硬错修正（$+\delta \to -\delta$；区分存在/全称） | 并入 `V3-T2.1` |
| `AP-T-08` | 策略级 Minimax 下界、$\mathcal{O}_T$ 秩与 $T_{\min}\le N+1$ | 分拆升级（补 $(N+2)$ 增广阵与 5 项条件） | 分入 `V3-T1` 与 `V3-T2.4` |
| `AP-T-09` | 差分放大界与临界常数失配 $\rho_{\text{crit}}$ | 收缩修正（区分信号检测与任务认证） | 并入 `V3-T2.5` |
| `AP-T-10` | 双世界 $g$-相关非对称门槛与 MILP 线性化 | 保留（配合相关残差引理升级） | 保留并衔接 `V3-T5` / `V3-L1` |
| `AP-T-11` | 预压 $p_{\min}>0$ 下耦合破局与端点最优 $c^*$ | 推倒重构（限定受限执行器；改用 $H(c)$） | 重构为 `V3-T3` |
| `AP-T-12` | $(c, S, \pi)$ 总力协同设计 Pareto 权衡 | 彻底替代（升级为互易模型与真实机械功） | 替代为 `V3-T6` |
| `AP-T-13` | 原生软饱和破对称与轻微通道异质漂移界 | 升级重构（软饱和升为三载荷全局辨识） | 升级为 `V3-T4`（异质界保留） |

### 3.2 P0 级历史硬错与 Stage 8 / 9 / 9.5 修正台账

| 勘误编号 | 涉及定理 | 原错误 / 漏洞 | v3.0 定稿修正结论 |
| --- | --- | --- | --- |
| `P0-1` | `AP-T-07` | 误将 $B_{\text{crit}}$ 写为 $\frac{S}{2}(g_{\max}-g_{\min}) + \delta$，且未区分存在/全称观测。 | 修正为 $B_{\text{crit}} = \max(0, \frac{S}{2}(g_{\max}-g_{\min}) - \delta)$，仅对存在最不利观测成立；$g_{\min}<g_{\max}$ 时极端观测可唯一锁定 $g$。 |
| `P0-2` | `AP-T-02` | 忽略平台外 $S-2\delta \le z_{0,1} < S$ 状态的噪声溢出；未界定过渡区观测。 | 收缩为严格平台内部条件；全一致集须用 $k_{\text{sat}}^{(\delta)}$（且仅适用于 $y_0 \in [S-\delta, S+\delta]^2$），过渡区须退回后验集或 $k_{\max}$。 |
| `P0-3` | `AP-T-05` | 隐含按未知真值判断饱和/线性模式（Oracle 泄漏）。 | 引入 Possible / Guaranteed / Certified 三分法，模式确认成本显式计入探索代价。 |
| `P0-4` | `AP-T-06` | 以三方程分母 $cF_0 \neq (1-c)F_1$ 作为 2 步系统退化判据。 | 补全第 4 条观测 $y_{1,2}$，同帧差分 $(1-2c)F_1 q_1$ 在 $c\in[0,0.5)$ 恒非零，彻底废弃三方程判据。 |
| `P0-5` | `AP-T-08` | 仅给 $\operatorname{rank}(\mathcal{O}_T)=N$，遗漏未知 $b$ 列与饱和 $S$ 列。 | 明确 $\operatorname{rank}([\mathcal{O}_T, \mathbf{1}])=N+1$ 仅辨识 $(q,b)$；拼入认证饱和行的 $(N+2)$ 矩阵 $M_{\text{aug}}$ 满列秩方可恢复 $x$。 |
| `P0-6` | `AP-T-09` | 将信号可检测阈值 $\rho_{\text{crit}}^{\text{sat}}, \rho_{\text{crit}}^{\text{att}}$ 混同为任务认证阈值。 | 明确任务级误差 $\le \tau$ 须满足 $\delta + \rho \le \tau / L_{\text{inv}}$。 |
| `P0-7` | `AP-T-11` | 宣称 $c=0$ 必 2 步不可辨识，且最优 $c^*$ 必在区间端点。 | 限定于受限执行器；多执行器下 $c=0$ 可 2 步全解；完整 $4\times 4$ 阵 $\vert{}\det H(c)\vert{}$ 在内点 $c=\frac{1}{4}$ 取唯一极大值。 |
| `P0-8` | `AP-T-12 / 13` | `AP-T-12` 用累计力替代机械功；`AP-T-13` 混淆两载荷破对称与全局辨识。 | `V3-T6` 升级为互易模型与真实弹性机械功 $E_{\text{mech}}$；`V3-T4` 证明两载荷留 1 维连续流形，确立 $T_{\min}=3$。 |
| `S9.5-1` | `V3-T5.3②` | 误称 $N=1$ 含噪硬饱和单步最优载荷为 $p^* = Sk_{\min}$。 | 修正为平衡点 $p_{\text{bal}}$ 处的截断解 $p^* = \min(p_{\max}, \max(Sk_{\min}, p_{\text{bal}}))$，严格证明 $R_1^{\text{LB}} = R_1^{\text{UB}}$ 并补全退化边界。 |
| `S9.5-2` | `V3-T6.2` | 倾斜位控 $d^{(2)}=(d_0,0)^\top$ 产生非物理拉力 $p_2 = -cd_0 < 0$。 | 修正为单边非负受压预压倾斜位姿 $d^{(2)}=(d_1,d_2)^\top$，推导全先验无拉力条件 $\frac{d_2}{d_1} \ge \frac{c}{k_{\min}+c}$ 及唯一反解式。 |

---

## 第 4 章：AP-v3.0 六大主定理与两大引理全量汇编

### 4.1 Theorem Card `V3-T1`：扩展标定尺度对称性与最小物理参考定理

- **结论分级**：扩展尺度不变性（硬/软饱和）`[已证]`；四类物理参考分类 `[已证]`；区间先验 $S \in [S_{\min}, S_{\max}]$ 下策略级 Minimax 下界 `[已证]`（一般 $N \ge 2$ 或含噪匹配上界为 `[待证猜想]`）。
- **完整假设**：$N \ge 1$，隐刚度 $x \in [k_{\min}, k_{\max}]^N$，耦合阵 $K \in \mathbb{R}_{\ge 0}^{N\times N}$ 已知，$d_j(x, u_t) = p_{t,j}/k_j$；未知标定 $(g, b) \in [g_{\min}, g_{\max}] \times [-B, B]$，饱和阈值 $S > 0$（区间先验时 $S \in [S_{\min}, S_{\max}]$，各先验盒独立）；观测算子为 $h_{\text{hard}}$ 或 $h_{\text{soft}}$，扰动盒在标称观测相同时允许产生公共观测。
- **数学陈述**：
  1. **扩展尺度不变性 `[已证]`**：对任意 $\lambda > 0$，变换 $\mathcal{T}_\lambda : (x, g, S, b) \mapsto (\lambda x,\, \lambda g,\, S/\lambda,\, b)$ 对任意步数 $T \ge 1$、任意动作 $u_t$ 与任意闭环自适应策略 $\pi \in \Pi_{\text{CL}}$ 保持硬/软饱和标称观测完全不变：
     $$h_{\text{hard}}\!\left(\lambda x, \lambda g, b; \frac{S}{\lambda}, u_t\right) \equiv h_{\text{hard}}(x, g, b; S, u_t), \qquad h_{\text{soft}}\!\left(\lambda x, \lambda g, b; \frac{S}{\lambda}, u_t\right) \equiv h_{\text{soft}}(x, g, b; S, u_t)$$
  2. **四类物理参考分类 `[已证]`**：① 线性响应且 $(g,b)$ 未知 $\implies$ 自由缩放 $(x,g)\mapsto(\lambda x,\lambda g)$，`ACTIVE_NO_GO`；② 非线性且 $S$ 精确已知 $\implies \lambda=1$，对称破缺可破局；③ 非线性且 $S \in [S_{\min}, S_{\max}]$ 区间已知 $\implies$ 残余截断群 $\lambda \in [1,\Lambda]$；④ 非线性且 $S$ 无独立约束 $\implies$ 退化为完整扩展群 `ACTIVE_NO_GO`。
  3. **区间先验 Minimax 下界 `[已证]`**：记 $\Lambda \triangleq \min\{k_{\max}/k_{\min},\; g_{\max}/g_{\min},\; S_{\max}/S_{\min}\}$，则
     $$R_T^* \triangleq \inf_{\pi \in \Pi_{\text{CL}},\, \hat{x}} \sup_{x, g, S, b, e_{0:T-1}} \|\hat{x}(y_{0:T-1}) - x\|_\infty \ge \frac{k_{\max}}{2}\left(1 - \frac{1}{\Lambda}\right)$$
     当 $\frac{k_{\max}}{2}(1 - 1/\Lambda) > \tau$ 时为严格 `ACTIVE_NO_GO`。
- **核心证明步骤**：
  1. 在 $\mathcal{T}_\lambda$ 下 $z' = K d(\lambda x, u_t) = z/\lambda$。因 $\lambda > 0$，硬饱和满足 $\operatorname{clip}(z/\lambda, 0, S/\lambda) = \frac{1}{\lambda}\operatorname{clip}(z, 0, S)$，软饱和满足 $\phi_{S/\lambda}(z/\lambda) = \frac{(S/\lambda)(z/\lambda)}{S/\lambda + z/\lambda} = \frac{1}{\lambda}\phi_S(z)$，乘以 $\lambda g$ 后 $\lambda$ 精确消去。
  2. 对任意 $\pi \in \Pi_{\text{CL}}$ 沿时间步 $t = 0, \dots, T-1$ 归纳：$u_0 = \pi_0$ 相同导致 $y_0$ 可重合，归纳步 $y_{0:t-1}$ 重合推出 $u_t = \pi_t(y_{0:t-1})$ 相同，从而全轨迹不可区分。
  3. 构造合法对 $w_2 = (k_{\max}\mathbf{1}, g_{\max}, S_{\min}, 0)$ 与 $w_1 = \mathcal{T}_\Lambda^{-1}(w_2) = (\frac{k_{\max}}{\Lambda}\mathbf{1}, \frac{g_{\max}}{\Lambda}, \Lambda S_{\min}, 0)$。由 $\Lambda$ 定义知 $w_1, w_2$ 均在先验盒内，由三角不等式 $\max_{m\in\{1,2\}}\|\hat{x} - x^{(m)}\|_\infty \ge \frac{1}{2}\|x^{(2)} - x^{(1)}\|_\infty = \frac{k_{\max}}{2}(1 - 1/\Lambda)$。$\blacksquare$
- **适用域与超域行为**：适用于静态 $(g,b,S)$ 且先验盒独立系统；若存在独立外部尺度参考（如外部位移计或已知耦合刚度 $c>0$，见 `V3-T6.2`），扩展群被打破，本下界失效。

### 4.2 Theorem Card `V3-T2`：鲁棒饱和模式识别与历史硬错彻底修正

- **结论分级**：`V3-T2.1`、`V3-T2.2`、`V3-T2.3`、`V3-T2.4`（增广秩与抗扰界）、`V3-T2.5` 均 `[已证]`；$T_{\min} \le N+1$ 的 5 项附加条件 `[有附加条件已证]`。

#### 4.2.1 `V3-T2.1`：单帧饱和增益不收缩充要条件 `[已证]`

在单帧上饱和观测 $y = gS + b + e$（$g \in [g_{\min}, g_{\max}],\; b \in [-B, B],\; |e| \le \delta$）下：

1. 存在最不利观测 $y$ 使 $[g_{\min}, g_{\max}]$ 完全不收缩，当且仅当 $B + \delta \ge \frac{S}{2}(g_{\max} - g_{\min})$，即 $B \ge B_{\text{crit}} \triangleq \max\!\left(0,\, \frac{S}{2}(g_{\max} - g_{\min}) - \delta\right)$。
2. 对所有合法观测 $y$ 均不收缩，当且仅当 $g_{\min} = g_{\max}$。
- **证明**：$g$ 与 $y$ 相容 $\iff gS \in [y - (B+\delta),\, y + (B+\delta)]$。整个 $[g_{\min}, g_{\max}]$ 相容 $\iff y - (B+\delta) \le g_{\min}S$ 且 $y + (B+\delta) \ge g_{\max}S$，这样的 $y$ 存在当且仅当 $2(B+\delta) \ge S(g_{\max}-g_{\min})$（取 $y^* = \frac{S}{2}(g_{\min}+g_{\max})$）。当 $g_{\min} < g_{\max}$ 时，合法极端观测 $y_{\text{ext}} = g_{\max}S + B + \delta$ 唯一锁定 $g = g_{\max}$。$\blacksquare$

#### 4.2.2 `V3-T2.2`：含噪扩展一致集分离充分条件（含过渡区补注）`[已证]`

在 2 阵元已知标定（$g=1, b=0$）、$u_0 = (F_0, 0.5)$ 下，定义含噪扩展一致集 $\mathcal{S}_{\text{sat}}^{(\delta)}(u_0) = \{x \in \mathcal{X} : z_{0,1}(x, u_0) \ge S - 2\delta,\; z_{0,2}(x, u_0) \ge S - 2\delta\}$，其 $k_1$ 上界为：

$$k_{\text{sat}}^{(\delta)} \triangleq \left[\max\!\left(\frac{1}{k_{\max}},\; \frac{\frac{2(S - 2\delta)}{F_0} - \frac{c}{k_{\min}}}{1-c}\right)\right]^{-1}$$

记 $F_1^{\text{low}, (\delta)} \triangleq \frac{\delta k_{\text{sat}}^{(\delta)}(k_{\text{sat}}^{(\delta)} - 2\tau)}{(1-c)\tau}$，$F_1^{\text{high}} \triangleq \frac{(S - 2\delta)(k_{\min} + 2\tau)}{1-c}$。

- **结论与适用域**：当且仅当第 0 步观测落入饱和相容窗 $y_0 \in [S-\delta,\, S+\delta]^2$ 时，所有与 $y_0$ 一致的参数点必然包含于 $\mathcal{S}_{\text{sat}}^{(\delta)}(u_0)$ 中；此时若存在 $F_1 \in [F_1^{\text{low},(\delta)}, F_1^{\text{high}}] \cap [F_{\min}, F_{\max}]$ 并取 $\alpha_1 = 1$，可严格消除 $\mathcal{S}_{\text{sat}}^{(\delta)}(u_0)$ 内全部危险碰撞对。若 $y_0$ 落入过渡区（存在 $i$ 使 $y_{0,i} < S - \delta$），须退回精确后验一致集 $\mathcal{B}(u_0, y_0)$ 或将 $k_{\text{sat}}^{(\delta)}$ 保守替换为 $k_{\max}$。
- **证明**：在 $\mathcal{S}_{\text{sat}}^{(\delta)}(u_0)$ 内最大化 $k_1$ 取 $s_2 = 1/k_{\min}$，通道 1 约束为紧约束，解得 $k_1 \le k_{\text{sat}}^{(\delta)}$。取 $\alpha_1 = 1$ 得 $z_{1,1} = (1-c)F_1/k_1$；对任意 $x, x' \in \mathcal{S}_{\text{sat}}^{(\delta)}(u_0)$ 且 $k_1' - k_1 > 2\tau$，若 $z_{1,1}(x) \le S$ 则 $h_1(x)-h_1(x') > (1-c)F_1\frac{2\tau}{k_{\text{sat}}^{(\delta)}(k_{\text{sat}}^{(\delta)}-2\tau)} \ge 2\delta$；若 $z_{1,1}(x) > S$ 则 $z_{1,1}(x') < (1-c)\frac{F_1}{k_{\min}+2\tau} \le S-2\delta$，故 $S - z_{1,1}(x') > 2\delta$。$\blacksquare$

#### 4.2.3 `V3-T2.3`：饱和模式三分法与零 Oracle 泄漏 `[已证]`

任何依赖通道饱和态的闭式反演必须满足第 1 章 §1.3 中的 Guaranteed saturation 或 Certified mode identification，模式确认所需额外载荷或步数须显式计入探索代价。

#### 4.2.4 `V3-T2.4`：完整四方程、$(N+2)$ 增广秩条件与 $T_{\min} \le N+1$

1. **完整四方程 `[已证]`**：2 阵元两步主压 $p_0=(F_0,0)^\top, p_1=(F_1,0)^\top$ 下，补入第 4 观测 $y_{1,2} = g\frac{cF_1}{k_1} + b$，同帧作差 $y_{1,1} - y_{1,2} = (1-2c)F_1 q_1$（$c\in[0,0.5) \implies 1-2c > 0$）恒非退化。
2. **$(N+1)$ 线性秩与 $(N+2)$ 增广矩阵 `[已证]`**：
   - 线性区 $y_{\text{lin}} = [\mathcal{O}_T, \mathbf{1}]\begin{bmatrix}q\\b\end{bmatrix} + e_{\text{lin}}$ 满足 $\operatorname{rank}([\mathcal{O}_T, \mathbf{1}]) = N+1$ 仅保证 $(q, b)$ 局部唯一可辨识，且有界噪声下 $\|(q-q', b-b')\|_2 \le \frac{2\sqrt{TN}\,\delta}{\sigma_{\min}([\mathcal{O}_T, \mathbf{1}])}$。
   - 拼入至少 1 条认证上饱和观测 $y_{\text{sat}} = gS + b + e_{\text{sat}}$，构造 $(TN+1)\times(N+2)$ 增广矩阵：
     $$M_{\text{aug}} \triangleq \begin{bmatrix} \mathcal{O}_T & \mathbf{0} & \mathbf{1} \\ \mathbf{0}^\top & S & 1 \end{bmatrix}$$
     因 $S > 0$，齐次方程 $M_{\text{aug}}(\Delta q^\top, \Delta g, \Delta b)^\top = \mathbf{0}$ 仅有零解当且仅当 $\operatorname{rank}([\mathcal{O}_T, \mathbf{1}]) = N+1$，此时 $\operatorname{rank}(M_{\text{aug}}) = N+2$，方可在 $S$ 已知下唯一恢复 $(q, g, b)$ 及 $x_j = g/q_j$。$\blacksquare$
3. **$T_{\min} \le N+1$ 附加条件 `[有附加条件已证]`**：仅当同时满足 (i) $S > 0$ 精确已知；(ii) 动作空间允许 1 步保证饱和帧 + $N$ 步线性激励帧；(iii) 饱和模式可认证识别；(iv) $\operatorname{rank}([\mathcal{O}_N, \mathbf{1}]) = N+1$；(v) 总扰动低于任务级认证阈值时成立。

#### 4.2.5 `V3-T2.5`：信号可检测阈值 vs 任务级认证阈值 `[已证]`

$\rho_{\text{crit}}^{\text{sat}} = \frac{g_{\min}S}{2}-\delta$ 与 $\rho_{\text{crit}}^{\text{att}} = \frac{\Delta_{\text{nom}}^{\min}}{2}-\delta$ 仅为特定参考信号可检测阈值；保证任务级 `POSTERIOR_CERTIFIED`（误差 $\le \tau$）的充分条件为 $\delta + \rho \le \tau / L_{\text{inv}}$（$L_{\text{inv}}$ 为局部逆映射在可行域上的 Lipschitz 常数）。

### 4.3 Theorem Card `V3-T3`：受限执行器下的机械耦合激励传播定理

- **结论分级**：动作空间分类与 $c=0$ 多执行器 2 步全解 `[已证]`；完整 $4\times 4$ 矩阵 $H(c)$ 精确行列式与归一化 $\sigma_{\min}$ 界 `[已证]`；一般 $N$ 节点耦合图传播充分条件 `[有附加条件已证]`；最小激励集图论充要刻画 `[待证猜想]`。
- **数学陈述与核心证明**：
  1. **受限执行器必要性 `[已证]`**：仅在第 ① 类受限动作空间（通道 2 锁定预压 $p_{t,2} \equiv p_{\min} > 0$）下，$c=0$ 因 $y_{0,2}^0 = y_{1,2}^0$ 退化为 3 方程 4 未知数而 2 步不可辨识；在第 ② 类多执行器独立控制下，$c=0$ 亦可 2 步唯一解出全部 4 个未知量（见第 5 章算例 4）。
  2. **完整 $4\times 4$ 矩阵 $H(c)$ 精确行列式 `[已证]`**：在第 ① 类受限空间（$p_0=(F_0-p_{\min}, p_{\min})^\top,\; p_1=(F_1-p_{\min}, p_{\min})^\top$，步 0 通道 1 饱和、余三观测线性）下，变量 $v = (q_1, q_2, g, b)^\top$ 满足 $H(c)v = y$：
     $$H(c) = \begin{bmatrix} 0 & 0 & S & 1 \\ c(F_0 - p_{\min}) & (1-c)p_{\min} & 0 & 1 \\ (1-c)(F_1 - p_{\min}) & c p_{\min} & 0 & 1 \\ c(F_1 - p_{\min}) & (1-c)p_{\min} & 0 & 1 \end{bmatrix}$$
     按第 3 列展开后将第 1、2 行分别减去第 3 行，化为下三角阵，主对角线乘积给出：
     $$|\det H(c)| = S \, c \, |F_0 - F_1| \, (1 - 2c) \, p_{\min}$$
     对 $f(c) = c(1-2c)$ 求导得唯一全局极大值在内点 $c = \frac{1}{4}$ 处。
  3. **归一化 $\sigma_{\min}$ 界与三类最优准则区分 `[已证]`**：引入正对角量纲缩放阵 $D$，记 $\tilde{H}(c) = H(c)D,\; \tilde{v} = D^{-1}v$，在 $\|e\|_2 \le 2\delta$ 下 $\|\tilde{v} - \tilde{v}'\|_2 \le \frac{4\delta}{\sigma_{\min}(\tilde{H}(c))}$。严格区分：① $\arg\max_c |\det H(c)| = \frac{1}{4}$；② $\arg\max_c \sigma_{\min}(\tilde{H}(c))$；③ 任务最优 $c^* = \arg\min_c \sup_{w,e}\|\hat{x}(y;c)-x\|_\infty$，三者一般不重合。
  4. **一般 $N$ 节点耦合图传播充分条件 `[有附加条件已证]`**：仅直接激励 $V_{\text{act}} \subset V$（余节点锁定 $p_{\min}$），若存在 $T$ 步动作使至少一节点触发认证上饱和，且 $\operatorname{rank}([\mathcal{O}_T, \mathbf{1}]) = N+1$，则全场 $(q, g, b)$ 与 $x$ 局部可辨识。$\blacksquare$

### 4.4 Theorem Card `V3-T4`：平滑软饱和三载荷全局辨识与非线性曲率极限

- **结论分级**：三载荷无噪全局唯一恢复 `[已证]`；两载荷不足性与 $T_{\min}=3$ `[已证]`；有界噪声一阶局部误差界与布局原则 `[有附加条件已证]`；非渐近全局最优三载荷闭式解 `[待证猜想]`。
- **完整假设**：单通道 `soft_rational` 模型 $y(p) = b + \frac{Ap}{r+p} + e$（$A=gS>0,\; r=kS>0$），$S > 0$ 精确已知，$|e| \le \delta$。
- **数学陈述与核心证明**：
  1. **三载荷全局唯一恢复 `[已证]`**：施加 $0 < p_1 < p_2 < p_3$，无噪割线斜率 $m_{12} = \frac{y_2-y_1}{p_2-p_1} = \frac{Ar}{(r+p_1)(r+p_2)}$，$m_{23} = \frac{y_3-y_2}{p_3-p_2} = \frac{Ar}{(r+p_2)(r+p_3)}$。两式相除得 $R \triangleq \frac{m_{12}}{m_{23}} = \frac{r+p_3}{r+p_1} > 1$，唯一解出：
     $$r = \frac{p_3 - R p_1}{R - 1}, \qquad A = \frac{m_{12}(r+p_1)(r+p_2)}{r}, \qquad b = y_1 - \frac{A p_1}{r+p_1}, \qquad k = \frac{r}{S}, \qquad g = \frac{A}{S}$$
  2. **两载荷不足性与 $T_{\min}=3$ `[已证]`**：仅有两载荷 $0 < p_1 < p_2$ 时，对任意自由参数 $r > 0$，令 $A(r) = \frac{m_{12}(r+p_1)(r+p_2)}{r}$ 与 $b(r) = y_1 - \frac{A(r)p_1}{r+p_1}$ 均精确复现 $(y_1, y_2)$，形成 1 维连续不可区分流形，故 $S$ 已知时 $T_{\min} = 3$。
  3. **一阶局部误差界与布局原则 `[有附加条件已证]`**：在 $m_{23} > \frac{2\delta}{p_3-p_2}$ 下，由 $\frac{\partial r}{\partial R} = -\frac{(r+p_1)^2}{p_3-p_1}$ 得 $|\Delta k| = \frac{|\Delta r|}{S} \approx \frac{(r+p_1)^2}{S(p_3-p_1)}|\Delta R|$，布局原则为 $p_1 \ll r,\; p_3 \gg r$（受限于 $m_{23} > 2\delta/(p_3-p_2)$）且 $p_2 \approx \sqrt{p_1 p_3}$ 或 $p_2 \sim r$。$\blacksquare$

### 4.5 Theorem Card `V3-T5`：闭环主动感知 Minimax 博弈与匹配上下界

- **结论分级**：统一鲁棒分离模量与 `POLICY_CERTIFIED`/`ACTIVE_NO_GO` 判定 `[已证]`；有限时域 Minimax Bellman 方程与保守认证原则 `[已证]`；小规模工况①（$N=1$ 无噪区间 $S$）与工况②（$N=1$ 含噪硬饱和单步最优）上下界紧致匹配 `[已证]`；CEG 单步贪心劣于多步 Minimax 反例 `[已证]`（一般 $N\ge 2$ 紧致性与 CEG 通用竞争比为 `[待证猜想]`）。

#### 4.5.1 `V3-T5.1`：统一鲁棒分离模量与边界判定 `[已证]`

在 $\mathcal{D}_\tau = \{(w, w') \in \mathcal{W}^2 : \|x(w)-x(w')\|_\infty > 2\tau\}$ 上定义：

$$m(w, w'; u) \triangleq \max_{1 \le i \le N}\Big[|h_i(w, u) - h_i(w', u)| - \eta_i(w, u) - \eta_i(w', u)\Big], \qquad M_T(U) \triangleq \inf_{(w, w') \in \mathcal{D}_\tau}\max_{0 \le t < T} m(w, w'; u_t)$$

- 若 $\exists U \in \mathcal{U}^T$ 使 $M_T(U) > 0$，则任意危险世界对至少在一步存在不相交可达观测闭区间，故 `POLICY_CERTIFIED`。
- 在闭盒扰动下，若 $\exists (w, w') \in \mathcal{D}_\tau$ 使 $\sup_{u \in \mathcal{U}} m(w, w'; u) \le 0$（含等号边界 $m=0$，闭区间端点相切仍有公共观测点 $y_t^*$），则对任意确定性闭环策略以及面对因果对抗者的随机闭环策略均为 `ACTIVE_NO_GO`。$\blacksquare$

#### 4.5.2 `V3-T5.2`：有限时域 Minimax Bellman 方程与保守认证原则 `[已证]`

在 $\operatorname{proj}_x \mathcal{B}$ 有界前提下，逐分量中点估计器严格达到终端风险 $V_0(\mathcal{B}) = \frac{1}{2}\operatorname{diam}_\infty(\operatorname{proj}_x \mathcal{B})$。带机械功预算 $E$ 的 Bellman 递归为：

$$V_t(\mathcal{B}, E) = \inf_{u \in \mathcal{U}(E)} \sup_{y \in \mathcal{Y}(\mathcal{B}, u)} V_{t-1}\big(\mathcal{B}(u, y),\, E - e_{\text{wc}}(\mathcal{B}, u)\big)$$

其中 $e_{\text{wc}}(\mathcal{B}, u) = \sup_{w \in \mathcal{B}} e(w, u)$：当真实机械功不可在线观测且须全一致集可行时为精确约束；若实际机械功可在线实测，则为保守上界。定义 $\mathrm{Gap}_T \triangleq R_T^{\text{UB}} - R_T^{\text{LB}}$：外包络近似给出 $R_T^{\text{UB}} \ge R_T^*$（$R_T^{\text{UB}} \le \tau \implies$ 安全签发 `POLICY_CERTIFIED`），合法对抗见证给出 $R_T^{\text{LB}} \le R_T^*$（$R_T^{\text{LB}} > \tau \implies$ 安全签发 `ACTIVE_NO_GO`）。$\blacksquare$

#### 4.5.3 `V3-T5.3`：两类小规模工况紧致上下界验证 `[已证]`

1. **工况①（$N=1$ 无噪、区间先验 $S \in [S_{\min}, S_{\max}]$）`[已证]`**：在 `soft_rational` 三载荷策略（或满足动作可达条件 $p_{\max} \ge S_{\max}k_{\max}$ 且 $p_{\min} < S_{\min}k_{\min}$ 的硬饱和“1 步保证饱和 + 2 步线性”策略）下，唯一恢复 $r=kS, A=gS$，后验 $S \in [S_L, S_U]$ 满足 $S_L = \max(S_{\min}, r/k_{\max}, A/g_{\max}),\; S_U = \min(S_{\max}, r/k_{\min}, A/g_{\min})$，故 $\frac{r}{S_L} \le k_{\max}$ 且 $\frac{S_U}{S_L} \le \Lambda$，得 $V_0(\mathcal{B}) = \frac{r}{2S_L}(1 - \frac{S_L}{S_U}) \le \frac{k_{\max}}{2}(1 - \frac{1}{\Lambda})$，从而 $R_3^{\text{UB}} = R_3^{\text{LB}} = \frac{k_{\max}}{2}(1 - 1/\Lambda)$（$\mathrm{Gap}_3 = 0$）。$\blacksquare$
2. **工况②（$N=1$ 含噪硬饱和已知标定单步最优）`[已证]`**：$g=1, b=0, S > 0$ 已知，$h(k, p) = \min(p/k, S)$，$|e| \le \delta$，$p \in [0, p_{\max}]$。对任意 $p$，最大碰撞直径 $D(p) = \sup\{k_2 - k_1 : h(k_1, p) - h(k_2, p) \le 2\delta\}$ 严格满足 $R_1^{\text{LB}}(p) = R_1^{\text{UB}}(p) = \frac{1}{2}D(p)$。
   - **核心区间（$S > 2\delta$ 且 $S k_{\min} \le (S - 2\delta)k_{\max}$）**：对 $p \in [S k_{\min},\, \min(p_{\max}, (S - 2\delta)k_{\max})]$，饱和侧最大跨度为 $D_{\text{sat}}(p) = \frac{p}{S - 2\delta} - k_{\min}$（严格递增），硬端线性侧最大跨度在 $k_2 = k_{\max}$ 处取得 $D_{\text{lin}}(p) = \frac{2\delta k_{\max}^2}{p + 2\delta k_{\max}}$（严格递减），故精确直径为：
     $$D(p) = \max\!\left(\frac{p}{S - 2\delta} - k_{\min},\; \frac{2\delta k_{\max}^2}{p + 2\delta k_{\max}}\right)$$
     令 $D_{\text{sat}}(p) = D_{\text{lin}}(p)$ 得唯一正根 $p_{\text{bal}}$（满足 $p^2 + (2\delta k_{\max} - (S-2\delta)k_{\min})p - 2\delta(S-2\delta)k_{\max}(k_{\min}+k_{\max}) = 0$ 且 $p_{\text{bal}} \le (S-2\delta)k_{\max}$）。全局最优动作与紧致风险为：
     $$p^* = \min\!\Big(p_{\max},\; \max(S k_{\min},\, p_{\text{bal}})\Big), \qquad R_1^{\text{LB}} = R_1^{\text{UB}} = R_1^* = \frac{1}{2}D(p^*)$$
   - **退化边界**：① 若 $p_{\max} < S k_{\min}$，全先验线性，$p^* = p_{\max}$，$R_1^* = \frac{1}{2}\min(k_{\max}-k_{\min}, D_{\text{lin}}(p_{\max}))$；② 若 $S k_{\min} > (S - 2\delta)k_{\max}$ 或 $S \le 2\delta$，端点 $(k_{\min}, k_{\max})$ 恒碰撞，$R_1^* = \frac{1}{2}(k_{\max} - k_{\min})$。$\blacksquare$

#### 4.5.4 `V3-T5.4`：CEG 单步贪心理论边界 `[已证]`

单步贪心反例池优化 $u^* = \arg\max_u \min_{(w,w')\in\mathcal{W}_M} m(w,w';u)$ 在多步任务中可能严格劣于全局 Minimax（存在 $T=2$ 物理反例使贪心认证失败而 Minimax 严格 `POLICY_CERTIFIED`，见第 5 章算例 8）。一般结构下的竞争比无通用保证，标为 `[待证猜想]`。

### 4.6 Theorem Card `V3-T6`：能量一致互易模型、力控/位控相变与机械功协同设计

- **结论分级**：Maxwell–Betti 互易性与退化极限 `[已证]`；四类力控/位控相变与单边非负受压倾斜压头公式 `[已证]`；真实机械功双边界、预压饱和修正条件与 $(c, S)$ 权衡解析必要条件 `[已证]`；全局 $(c, S, \pi)$ 弱 Pareto 前沿闭式刻画 `[待证猜想]`。

#### 4.6.1 `V3-T6.1`：Maxwell–Betti 互易弹簧网络模型 `[已证]`

$A(x, c) = \operatorname{diag}(k) + L(c)$（$L(c) \succeq 0$ 为图拉普拉斯阵，2 阵元 $L(c) = c\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$），$d = A(x, c)^{-1}p,\; z = Hd$。弹性势能 $U_{\text{el}}(d) = \frac{1}{2}d^\top A(x, c)d \ge \frac{1}{2}k_{\min}\|d\|_2^2 > 0$，故 $A(x,c) \succ 0$，柔度阵 $C(x,c) = A(x,c)^{-1}$ 对称正定（满足 Maxwell–Betti 互易性）且为对称 M-矩阵之逆故逐元非负。2 阵元显式为 $C(x,c) = \frac{1}{k_1k_2+c(k_1+k_2)}\begin{bmatrix}k_2+c & c\\ c & k_1+c\end{bmatrix}$。物理极限：$c \to 0^+$ 时 $C \to \operatorname{diag}(1/k)$（解耦）；$c \to +\infty$（连通图）时 $C \to \frac{1}{\sum k_i}\mathbf{1}\mathbf{1}^\top$（刚性联动，仅可观总刚度）。$\blacksquare$

#### 4.6.2 `V3-T6.2`：力控 vs 刚性压头位控的可辨识相变 `[已证]`

取 $H=I$（2 阵元）：

1. **独立力控 $p=\mathcal{T}(u)$**：$c=0$ 保留 `V3-T1` 对称性；已知耦合刚度 $c>0$ 是替代 $S$ 的物理参考尺度，打破 $\mathcal{T}_\lambda$（若 $c$ 同样未知并同步缩放 $(k,g,c)\mapsto(\lambda k,\lambda g,\lambda c)$，对称性精确恢复）。
2. **刚性压头位控 $d = d_0\mathbf{1}$（无反力）**：$y = g\phi_S(d_0)\mathbf{1} + b\mathbf{1} + e$ 与 $k$ 完全脱钩，严格 `ACTIVE_NO_GO`。
3. **刚性压头位控 + 总反力 $F = \mathbf{1}^\top p$**：因 $\mathbf{1}^\top L(c)\mathbf{1} = 0$ 得 $F = d_0(k_1+k_2)$，仅可辨识和模，差模不可观，个体刚度 `ACTIVE_NO_GO`。
4. **单边非负受压预压倾斜压头 + 总反力**：施加水平预压 $d^{(1)} = (d_0, d_0)^\top$ 测得 $F^{(1)} = d_0(k_1+k_2)$，以及倾斜位姿 $d^{(2)} = (d_1, d_2)^\top$（$d_1 > d_2 > 0$）。为避免非物理拉力（保证全先验 $p_1 \ge 0, p_2 \ge 0$），须满足最小位移比：
   $$\frac{d_2}{d_1} \ge \frac{c}{k_{\min} + c}$$
   由 $F^{(2)} = \mathbf{1}^\top A(x,c)d^{(2)} = d_1 k_1 + d_2 k_2$（因 $\mathbf{1}^\top L(c) = \mathbf{0}^\top$）唯一无拉力恢复个体刚度：
   $$k_1 = \frac{F^{(2)} - d_2(F^{(1)}/d_0)}{d_1 - d_2}, \qquad k_2 = \frac{d_1(F^{(1)}/d_0) - F^{(2)}}{d_1 - d_2}$$

#### 4.6.3 `V3-T6.3`：真实机械功协同设计（替代旧 `AP-T-12`）`[已证]`

1. **机械功双边包络**：$E_{\text{mech}} = \sum_{t=0}^{T-1}\frac{1}{2}p_t^\top A(x,c)^{-1}p_t$，由 $k_{\min}I+L(c) \preceq A(x,c) \preceq k_{\max}I+L(c)$ 得 $\frac{1}{2}p_t^\top(k_{\max}I+L(c))^{-1}p_t \le e_{\text{mech}} \le \frac{1}{2}p_t^\top(k_{\min}I+L(c))^{-1}p_t$。
2. **预压饱和条件修正**：均匀预压 $p_t = p_{\min}\mathbf{1}$ 下 $d_i \in [\frac{p_{\min}}{k_{\max}}, \frac{p_{\min}}{k_{\min}}]$（与 $c$ 无关），避免预压饱和充要条件为 $S > p_{\min}/k_{\min}$；2 阵元非均匀加载 $p_t = (F_t, p_{\min})^\top$ 下，全先验最小形变 $d_1^{\min}(F_t, p_{\min}; c) = \frac{(k_{\max}+c)F_t + c p_{\min}}{k_{\max}(k_{\max}+2c)}$，保证触及饱和充要条件修正为 $d_1^{\min}(F_t, p_{\min}; c) \ge S$。
3. **权衡解析必要条件**：增大 $c$ 降低最坏机械功消耗，但同步减小 $d_1^{\min}$（削弱饱和触发能力）并使 $C(x,c)$ 趋向秩 1（恶化条件数）。可行 $(c, S)$ 须同时满足 $S > p_{\min}/k_{\min}$、$\exists t$ 使 $d_1^{\min}(F_t, p_{\min}; c) \ge S$（$F_t \le F_{\text{peak}}$）且总最坏机械功 $\le E_{\text{budget}}$。$\blacksquare$

### 4.7 Lemma Card `V3-L1`：相关物理残差联合收缩引理 `[已证]`

- **设定**：$y_t = h_{\text{nom}}(w, u_t) + r_t + e_t$（$\|e_t\|_\infty \le \delta$），共享残差结构 $r_t = \Phi(p_t)\xi + r_{\text{rem}, t}$（$\xi \in \Xi$ 紧凸，$\|r_{\text{rem}, t}\|_\infty \le \rho_{\text{rem}}$）。独立盒式半径 $\eta_{t,i}^{\text{box}} = \delta + \sup_{\xi\in\Xi}|(\Phi(p_t)\xi)_i| + \rho_{\text{rem}}$。
- **数学陈述与证明**：
  1. **联合集值收缩**：$\mathcal{B}_T^{\text{corr}} \triangleq \{w \in \mathcal{W} : \exists \xi \in \Xi,\; \forall t,i,\; |y_{t,i}-h_{\text{nom},i}(w,u_t)-(\Phi(p_t)\xi)_i| \le \delta + \rho_{\text{rem}}\} \subseteq \mathcal{B}_T^{\text{box}}$（由三角不等式直接成立，保持 `model-conditional soundness guarantee`）。
  2. **物理不可能残差冗余消除**：记堆叠矩阵 $\Phi_{0:T-1} = [\Phi(p_0); \dots; \Phi(p_{T-1})]$。对任意左零空间向量 $a^\top \Phi_{0:T-1} = \mathbf{0}^\top$，$\mathcal{B}_T^{\text{corr}}$ 满足 $|a^\top(y_{0:T-1} - h_{\text{nom}}(w, u_{0:T-1}))| \le \|a\|_1(\delta + \rho_{\text{rem}})$，严格消除了独立盒式包络在该投影方向上多出的跨步/跨通道物理不可能冗余 $\Delta_{\text{spurious}}(a) = \sum_{t,i}|a_{t,i}|\sup_{\xi\in\Xi}|(\Phi(p_t)\xi)_i|$。$\blacksquare$

### 4.8 Lemma Card `V3-L2`：连续体割线有效刚度投影与误差界

- **结论分级**：割线有效刚度代理定义（含正刚度前提）与投影残差三项分解 `[已证]`；有界投影残差下的 `model-conditional soundness` 覆盖与 `MODEL_INCONSISTENT` 触发 `[已证]`；一般 3D 有限应变超弹性连续体的纯解析 a priori 紧致残差上界 `[待证猜想]`。

#### 4.8.1 `V3-L2.1`：割线有效刚度代理定义（含正刚度前提）`[已证]`

在固定边界条件 $\Gamma_D$、压头几何 $\mathcal{G}$ 与标称参考载荷 $p_{\text{ref}} \in \mathbb{R}_{>0}^N$ 下，记 3D 超弹性连续体稳态节点位移为 $d(p) = \mathcal{F}_{\text{cont}}(p)$。在满足正刚度定义前提：

$$d_j(p_{\text{ref}}) > 0 \quad \text{且} \quad p_{\text{ref}, j} > \big(L(c)\, d(p_{\text{ref}})\big)_j \qquad (\forall j = 1, \dots, N)$$

时，通过参考载荷处静力平衡精确匹配定义割线有效刚度代理（保证 $k_{j,\text{sec}}(p_{\text{ref}}) > 0$）：

$$k_{j,\text{sec}}(p_{\text{ref}}) \triangleq \frac{p_{\text{ref}, j} - \big(L(c)\, d(p_{\text{ref}})\big)_j}{d_j(p_{\text{ref}})} > 0$$

该代理条件于 $(p_{\text{ref}}, \mathcal{G}, \Gamma_D)$，严格区别于局部增量切线刚度与材料杨氏模量 $E_j$。

#### 4.8.2 `V3-L2.2`：投影残差三项分解与覆盖定理 `[已证]`

令 $w_{\text{sec}} = (x_{\text{sec}}(p_{\text{ref}}), g, b)$，将总投影残差 $r_t^{\text{proj}} = h_{\text{cont}}(p_t) - h_{\text{nom}}(w_{\text{sec}}, p_t)$ 拆分为材料超弹性偏差 $\Delta d_{\text{mat}}(p_t)$、接触面积/边界演化偏差 $\Delta d_{\text{geo}}(p_t)$（满足 $\Delta d = \Delta d_{\text{mat}} + \Delta d_{\text{geo}}$）及转导非线性偏差 $r_{\text{trans}}(p_t)$。因硬/软饱和算子在 $z \ge 0$ 上均 1-Lipschitz，故：

$$|r_{t,i}^{\text{proj}}| \le g \cdot \|H_{i,:}\|_1 \Big(\|\Delta d_{\text{mat}}(p_t)\|_\infty + \|\Delta d_{\text{geo}}(p_t)\|_\infty\Big) + |r_{\text{trans}, i}(p_t)|$$

- **覆盖与越界检测**：当 $w_{\text{sec}} \in \mathcal{W}$ 且上述三项物理残差之和受控于盒式包络 $g\hat{\rho}_i(p_t)$（衔接 `V3-T5`）或相关残差包络 $\Phi(p_t)\xi + r_{\text{rem}, t}$（衔接 `V3-L1`）时，$w_{\text{sec}}$ 必然落入后验一致集，系统签发的 `POSTERIOR_CERTIFIED` / `POLICY_CERTIFIED` 严格保证对 $k_{j,\text{sec}}(p_{\text{ref}})$ 的绝对误差 $\le \tau$；若一致集为空，则触发 `MODEL_INCONSISTENT`，反证先验域或残差包络被违背。$\blacksquare$

---

## 第 5 章：精选精确有理数算例与反例库

1. **`V3-T1` 区间 $S$ 碰撞算例**：$N=1,\; k\in[1,4],\; g\in[1,4],\; S\in[\frac{1}{2},2]$（$\Lambda=4,\; R_T^* \ge \frac{3}{2}$）。世界 A $(2,2,1,0)$ 与世界 B $(4,4,\frac{1}{2},0)$ 在 $p=3$ 下硬饱和均输出 $2$、软饱和均输出 $\frac{6}{5}$，全策略不可区分。
2. **`V3-T2.1`（`AP-T-07` 修正反例）**：$S=1,\; g\in[1,3],\; \delta=\frac{1}{10} \implies B_{\text{crit}} = \frac{1}{2}(2) - \frac{1}{10} = \frac{9}{10}$。取 $B=\frac{9}{10}, y=2$：$g=1, b=\frac{9}{10}, e=\frac{1}{10}$ 与 $g=3, b=-\frac{9}{10}, e=-\frac{1}{10}$ 均得 $y=2$，$[1,3]$ 完全不收缩。
3. **`V3-T2.2`（`AP-T-02` 噪声溢出反例）**：$c=0,\; S=1,\; k\in[1,5]^2,\; \delta=\frac{1}{20},\; \tau=\frac{1}{2},\; F_0=5$（$k_{\text{sat}}=\frac{5}{2},\; F_1^{\text{low}}=\frac{3}{8}$）。平台内 $x=(\frac{8}{5},1)$ 与平台外 $x'=(\frac{53}{20},1)$（$|k_1-k_1'|=\frac{21}{20}>1$）：步 0 差 $1-\frac{50}{53}=\frac{3}{53}\le\frac{1}{10}$；步 1（$u_1=(\frac{3}{8},1)$）差 $\frac{15}{64}-\frac{15}{106}=\frac{315}{3392}\le\frac{1}{10}$，需用 $k_{\text{sat}}^{(\delta)}$ 修正。
4. **`V3-T3`（`AP-T-11` 多执行器无耦合 2 步全解反例）**：$k_i\in[\frac{2}{5},4],\; p_{\min}=\frac{1}{5},\; S=1,\; c=0$，真值 $(k_1,k_2,g,b)=(2,1,2,\frac{1}{2})$。动作 $p_0=(4,\frac{1}{5})^\top,\; p_1=(\frac{3}{10},\frac{3}{10})^\top$ 得 $y_0=(\frac{5}{2},\frac{9}{10})^\top,\; y_1=(\frac{4}{5},\frac{11}{10})^\top$，反解 $q_2=\frac{11/10-9/10}{3/10-1/5}=2 \implies b=\frac{1}{2} \implies g=2 \implies q_1=1 \implies k_1=2, k_2=1$。
5. **`V3-T3`（$4\times 4$ 矩阵 $H(c)$ 行列式展开验证）**：$S=1,\; F_0=4,\; F_1=1,\; p_{\min}=\frac{1}{5}$。内点 $c=\frac{1}{4}$ 时 $|\det H(\frac{1}{4})| = 1\cdot\frac{1}{4}\cdot 3\cdot\frac{1}{2}\cdot\frac{1}{5} = \frac{3}{40} = \frac{75}{1000}$，严格大于 $c=\frac{1}{5}$ 时的 $\frac{9}{125} = \frac{72}{1000}$。
6. **`V3-T4`（软饱和三载荷精确恢复算例）**：$S=1$，真值 $(k,g,b)=(2,3,\frac{1}{2})$，$(p_1,p_2,p_3)=(1,2,4)$ 得 $(y_1,y_2,y_3)=(\frac{3}{2}, 2, \frac{5}{2})$；$m_{12}=\frac{1}{2}, m_{23}=\frac{1}{4}, R=2 \implies r=\frac{4-2}{2-1}=2 \implies k=2,\; A=\frac{(1/2)(3)(4)}{2}=3 \implies g=3,\; b=\frac{1}{2}$。
7. **`V3-T5.3①/②`（上下界紧致匹配算例）**：
   - 工况①：$k\in[1,4], g\in[1,4], S\in[\frac{1}{2},2]$（$\Lambda=4$），真值 $(4,4,\frac{1}{2},0)$ 得 $S\in[\frac{1}{2},2]$ 半径 $\frac{3}{2}$，真值 $(2,1,1,0)$ 得 $S\in[\frac{1}{2},1]$ 半径 $1 \le \frac{3}{2}$，精确匹配 $\mathrm{Gap}_3=0$。
   - 工况②：$k\in[1,4], S=1, \delta=\frac{1}{20}$，方程 $10p^2-5p-18=0$ 得唯一平衡点 $p_{\text{bal}} = \frac{5+\sqrt{745}}{20} \approx 1.6147$，紧致最优半宽 $R_1^{\text{LB}} = R_1^{\text{UB}} \approx 0.3971$（有理近似 $p=\frac{8}{5}$ 处饱和侧半宽 $\frac{7}{18} \approx 0.3889$、线性侧半宽 $\frac{2}{5} = 0.4000$）。
8. **`V3-T5.4`（CEG 单步贪心劣于多步 Minimax 反例）**：$N=2, c=0, g=1, b=0, S=1, \delta=\frac{1}{20}, \tau=\frac{1}{4}, T=2$。$\mathcal{W}_M = \{P_1=((1,1),(2,1)),\; P_2=((1,1),(1,2))\}$，$\mathcal{U} = \{u_1=(\frac{1}{10},\frac{1}{10}),\; u_2=(1,0),\; u_3=(0,1)\}$。单步贪心因 $-\frac{1}{20} > -\frac{1}{10}$ 选 $u_1$，导致 $M_2^{\text{greedy}} \le -\frac{1}{20} < 0$；Minimax 选 $(u_2, u_3)$ 得 $M_2 = \frac{2}{5} > 0$（`POLICY_CERTIFIED`）。
9. **`V3-T6.2`（四控制模式对比与单边非负受压倾斜压头算例）**：$k\in[1,5]^2,\; c=1,\; S=1,\; g=2,\; b=0,\; \delta=0$，比较世界 A $(2,4)$ 与世界 B $(4,2)$：
   - ① 独立力控 $p=(3,0)^\top$：$d^A=(\frac{15}{14},\frac{3}{14})^\top,\; d^B=(\frac{9}{14},\frac{3}{14})^\top$，分离；
   - ② 刚性位控 $d_0=\frac{1}{2}$：均输出 $y=(1,1)^\top$，不可区分；
   - ③ 刚性位控 + 总反力：均得 $F=3$，不可区分；
   - ④ 单边非负受压预压倾斜压头：最小位移比 $\frac{c}{k_{\min}+c} = \frac{1}{2}$。取 $d^{(1)}=(\frac{1}{2},\frac{1}{2})^\top$（$F^{(1)}=3$）与 $d^{(2)}=(1, \frac{1}{2})^\top$（$d_2/d_1 = \frac{1}{2}$，核验 $p_2^A = 4(\frac{1}{2}) - 1(\frac{1}{2}) = \frac{3}{2} > 0$，$p_2^B = 2(\frac{1}{2}) - 1(\frac{1}{2}) = \frac{1}{2} > 0$ 均无拉力），测得 $F^{(2),A} = 1(2) + \frac{1}{2}(4) = 4$，$F^{(2),B} = 1(4) + \frac{1}{2}(2) = 5 \neq 4$，代回公式精确恢复 $(2,4)$ 与 $(4,2)$。
10. **`V3-L1`（消除虚假 `AMBIGUOUS_NOW` 算例）**：$N=1, g=1, b=0, S=10, \delta=0, \rho_{\text{rem}}=0, k\in[1,2], \tau=\frac{1}{8}$，$\Phi(p_t)=p_t^2, \xi\in[-\frac{1}{4},\frac{1}{4}]$。$p_0=1, p_1=2$，真值 $k^*=1, \xi^*=0 \implies y_0=1, y_1=2$。独立盒式交集 $\mathcal{B}_2^{\text{box}} = [1, \frac{4}{3}]$（直径 $\frac{1}{3} > \frac{1}{4}$，报 `AMBIGUOUS_NOW`）；相关残差取左零向量 $a=(4,-1)^\top$ 得 $4y_0-y_1 = \frac{2}{k} \implies \mathcal{B}_2^{\text{corr}} = \{1\}$（直径 $0 \le \frac{1}{4}$，严格 `POSTERIOR_CERTIFIED`）。

---

## 第 6 章：未证猜想清单与显式适用域边界（Limitations）

### 6.1 未证猜想清单（全部标为 `[待证猜想]`，严禁在论文中宣称为已证定理）

1. **`V3-T1` / `V3-T5` 高维与含噪紧致性**：一般 $N \ge 2$ 或含噪多步闭环博弈下，`V3-T1` 区间先验下界是否存在紧致匹配上界（目前仅在 $N=1$ 无噪工况①与单步含噪工况②证明紧致）。
2. **`V3-T3` 一般稀疏耦合图最小激励集充要刻画**：一般 $N$ 节点耦合图 $G=(V,E)$ 中使 $\operatorname{rank}([\mathcal{O}_T, \mathbf{1}])=N+1$ 的最小直接激励集 $|V_{\text{act}}|$ 的图论充要条件。
3. **`V3-T4` 非渐近全局最优三载荷闭式解**：有界噪声 $\|e\|_\infty \le \delta$ 下最小化全局最坏刚度误差的最优三载荷 $(p_1^*, p_2^*, p_3^*)$ 解析闭式解。
4. **`V3-T5.4` CEG 贪心竞争比**：在何种结构假设下，单步反例池贪心策略相对全局多步 Minimax 具有可证明的常数竞争比。
5. **`V3-T6.3` 全局弱 Pareto 前沿闭式刻画**：多步自适应策略下 $(c, S)$ 对最坏刚度误差与真实机械功 $E_{\text{mech}}$ 的全局弱 Pareto 前沿解析证明（当前仅由数值实验支撑）。
6. **`V3-L2` 3D 连续体 a priori 紧致残差上界**：一般 3D 有限应变超弹性连续体的纯解析先验紧致投影残差上界（当前通过 3D FEM 离线标定与验证包络参数）。

### 6.2 显式适用域边界（Limitations）

1. **超临界失配与非光滑突变**：当总扰动超过任务级认证阈值 $\tau/L_{\text{inv}}$ 或发生接触脱粘、材料屈服、大滑移等超出包络假设的突变时，认证宽度不保证收敛（越界时系统将触发 `MODEL_INCONSISTENT` 而非虚假认证）。
2. **非静态跳变漂移**：全部跨步消元与认证定理假设短时探索窗口内 $(g, b, S)$ 静态不变，不适用于步间随机跳变或剧烈温漂。
3. **强通道异质漂移**：若各阵元标定 $(g_i, b_i)$ 完全独立且差异巨大，跨通道耦合衰减器与共享标定假设失效。
4. **割线刚度代理的条件性**：`V3-L2` 认证的目标是条件于 $(p_{\text{ref}}, \mathcal{G}, \Gamma_D)$ 且满足正刚度前提的割线有效刚度代理 $k_{j,\text{sec}}(p_{\text{ref}})$，不能直接等同于载荷无关的本构杨氏模量 $E_j$。
5. **高维计算复杂度与物理硬件边界**：高维强耦合阵列的精确分支定界 / MILP 认证存在组合扩展瓶颈；全部 `model-conditional soundness` 结论均以所声明物理包络成立为前提，实际硬件部署仍需结合在线包络审计与 `MODEL_INCONSISTENT` 保护机制。
