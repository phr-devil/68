# Embodied Active Perception Limits (AP) — v2.0 理论定稿汇编 (`02_THEORY_COMPENDIUM.md`)

---

## 1. 全局统一符号与四态语义表

### 1.1 全局统一符号表

| 符号 | 定义与物理量纲 | 取值域 / 约束 |
| --- | --- | --- |
| $N$ | 传感器阵列阵元数量 | $N \ge 1$ |
| $x = (k_1, \dots, k_N)^\top$ | 未知局部刚度向量（$\text{N/m}$） | $\mathcal{X} = [k_{\min}, k_{\max}]^N,\; 0 < k_{\min} < k_{\max}$ |
| $s = (s_1, \dots, s_N)^\top$ | 局部柔度向量（$\text{m/N}$），$s_j = 1/k_j$ | $[1/k_{\max}, 1/k_{\min}]^N$ |
| $q = (q_1, \dots, q_N)^\top$ | 增益-柔度重参数化变量，$q_j = g/k_j$ | $[g_{\min}/k_{\max}, g_{\max}/k_{\min}]^N$ |
| $t,\; \beta$ | 逆增益与归一化偏置，$t = 1/g,\; \beta = b/g$ | $t \in [1/g_{\max}, 1/g_{\min}],\; \beta \in [-Bt, Bt]$ |
| $u_t,\; p_t = \mathcal{T}(u_t)$ | 第 $t$ 步控制动作与非负接触力向量（$\text{N}$） | $p_t \in \mathbb{R}_{\ge 0}^N$；2 阵元特例 $p_t = F_t(\alpha_t, 1-\alpha_t)^\top$ |
| $p_{\min}$ | 逐通道最小背景预压约束（$\text{N}$） | $p_{t,i} \ge p_{\min} \ge 0$ |
| $K,\; c$ | 机械耦合矩阵；2 阵元对称耦合系数 | $K \in \mathbb{R}_{\ge 0}^{N \times N}$；$K(c)=\begin{bmatrix}1-c & c\\ c & 1-c\end{bmatrix},\; c\in[0,0.5)$ |
| $S$ | 已知饱和拐点 / 硬饱和阈值（$\text{m}$） | $S > 0$ |
| $\theta = (g, b)$ | 未知静态标定参数（共享正增益与共享偏置） | $g \in [g_{\min}, g_{\max}]\;(g_{\min}>0),\; b \in [-B, B]\;(B \ge 0)$ |
| $\delta$ | 独立有界加性观测噪声上界 | $\Vert{}e_t\Vert{}_\infty \le \delta,\; \delta \ge 0$ |
| $\rho,\; \hat{\rho}_i(p_t)$ | 常数模型失配上界；按通道力相关失配包络 | $\rho \ge 0$；$\hat{\rho}_i(p_t) = \gamma_0 + \gamma_{\text{diag}} p_{t,i} + \gamma_{\text{cross}}\sum_{j\ne i} p_{t,j}$ |
| $\eta_{t,i}(g)$ | 单世界总扰动半径 | $\eta_{t,i}(g) = \delta + g \hat{\rho}_i(p_t)$（无失配时退化为 $\delta$） |
| $\tau$ | 目标最坏刚度绝对误差容忍上界（$\text{N/m}$） | $\tau > 0$（假设 $2\tau < k_{\max} - k_{\min}$） |
| $\pi$ | 闭环反馈自适应探索策略 | $\pi = (\pi_0, \pi_1(y_0), \dots, \pi_{T-1}(y_{0:T-2}))$ |

### 1.2 碰撞等号边界与 Tier-0 四态语义表

* **刚度危险直径边界**：任意两增广状态 $w = (x, g, b)$ 与 $w' = (x', g', b')$ 满足 $\Vert{}x - x'\Vert{}_\infty > 2\tau$（局部任务为 $\vert{}k_1 - k_1'\vert{} > 2\tau$）视为危险碰撞候选对；若所有合法碰撞对均满足 $\Vert{}x - x'\Vert{}_\infty \le 2\tau$，则中点估计器可保证最坏绝对误差 $\le \tau$。
* **观测重合闭区间边界**：两世界在第 $t$ 步通道 $i$ 可产生相同观测的充要条件为 $\vert{}h_{\text{nom}, i}(w, u_t) - h_{\text{nom}, i}(w', u_t)\vert{} \le \eta_{t,i}(g) + \eta_{t,i}(g')$（无失配时为 $2\delta$）。

| Tier-0 返回状态 | 严格数学语义 |
| --- | --- |
| `SEPARATED` | 已严格证明任务级最坏刚度误差 $\le \tau$（不存在任何合法危险碰撞对）。 |
| `COLLISION` | 已严格证明存在不可打破的合法危险碰撞对（Active No-Go 或幅值/噪声主导失效）。 |
| `INCONSISTENT` | 物理先验域与观测约束交集为空集，存在逻辑或模型矛盾。 |
| `NOT_APPLICABLE` | 仅收窄中间参数区间或条件未闭环，尚未完成任务级分离/碰撞判定，需交由集值反演器处理。 |

---

## 2. 统一物理观测模型与三层次策略形式化

### 2.1 耦合硬饱和与真实物理失配观测模型

第 $t \in \{0, \dots, T-1\}$ 步施加非负接触力 $p_t = \mathcal{T}(u_t) \in \mathbb{R}_{\ge 0}^N$，局部法向形变由胡克柔度模型给出：$d_j(x, u_t) = p_{t,j} / k_j$（约定 $p_{t,j} = 0 \implies d_j = 0$）。标称耦合形变为 $z_t(x, u_t) = K d(x, u_t)$，标称硬饱和观测算子为：

$$h_{\text{nom}}(x, g, b, u_t) = g \cdot \operatorname{clip}\!\big(z_t(x, u_t),\, 0,\, S\big) + b\mathbf{1}, \qquad \operatorname{clip}(v, 0, S) = \min(\max(v, 0), S)$$

真实物理观测 $y_t = h_{\text{true}}(x, g, b, u_t) + e_t$ 包含独立有界噪声 $\Vert{}e_t\Vert{}_\infty \le \delta$ 与有界模型失配 $\vert{}h_{\text{true}, i} - h_{\text{nom}, i}\vert{} \le g \hat{\rho}_i(p_t)$（常数失配特例为 $\rho$）。

### 2.2 三层次策略空间与 Minimax 风险定义

定义三类严格嵌套的策略空间 $\Pi_{\text{fix}} \subset \Pi_{\text{OL}} \subset \Pi_{\text{CL}}$：

1. **固定单步动作** $\Pi_{\text{fix}} = \{u_0 \in \mathcal{U}\}$；
2. **开环动作序列** $\Pi_{\text{OL}} = \{u_{0:T-1} \in \mathcal{U}^T\}$（执行前预先固定）；
3. **闭环反馈自适应策略** $\Pi_{\text{CL}} = \{\pi = (\pi_0, \pi_1(y_0), \dots, \pi_{T-1}(y_{0:T-2})) : \pi_t \text{ 可测且值域在 } \mathcal{U}\}$。

策略级 minimax 风险定义为：

$$R_T^* \triangleq \inf_{\pi \in \Pi_{\text{CL}},\, \hat{x}} \sup_{x \in \mathcal{X},\, \theta \in \Theta,\, w_{0:T-1} \in \mathcal{W}^T} \big\Vert{}\hat{x}(y_{0:T-1}) - x\big\Vert{}_\infty$$

显然满足 $R_1^{\text{fix}} \ge R_T^{\text{OL}} \ge R_T^{\text{CL}} = R_T^*$。

---

## 3. v2.0 完整定理汇编（`AP-T-01` 至 `AP-T-13`）

### 主线一：静态饱和死锁、策略级 Active No-Go 与饱和破局

#### `AP-T-01`（静态均压下的饱和平台死锁定理）

* **前提**：2 阵元已知标定（$g=1, b=0$），$c \in [0, 0.5)$，单步均压动作 $u_0 = (F_0, 0.5)$。
* **陈述**：双通道全饱和平台 $\mathcal{S}_{\text{sat}}(u_0) = \{x \in \mathcal{X} : z_{0,1} \ge S \text{ 且 } z_{0,2} \ge S\}$ 内存在危险碰撞对（`COLLISION`，与 $\delta \ge 0$ 无关），**当且仅当**：

$$F_0 > F_0^{\text{crit}} \triangleq \frac{2S}{\frac{1-c}{k_{\min}+2\tau} + \frac{c}{k_{\min}}}$$

此时平台在 $k_1$ 轴投影为 $[k_{\min}, k_{\text{sat}}]$，其中 $k_{\text{sat}} = \left[\max\!\left(\frac{1}{k_{\max}},\, \frac{2S/F_0 - c/k_{\min}}{1-c}\right)\right]^{-1} > k_{\min} + 2\tau$。

* **适用域**：$F_0 > F_0^{\text{crit}}$ 时输出 `COLLISION`；$F_0 \le F_0^{\text{crit}}$ 标记 `NOT_APPLICABLE`。

#### `AP-T-02`（主动按压打破饱和死锁的充要条件与最小力最优动作）

* **前提**：承接 `AP-T-01`（$F_0 > F_0^{\text{crit}}$），$S > 2\delta$，考察主通道（通道 1）全局分离。
* **陈述**：记 $F_1^{\text{low}} \triangleq \frac{\delta k_{\text{sat}}(k_{\text{sat}} - 2\tau)}{(1-c)\tau}$，$F_1^{\text{high}} \triangleq \frac{(S - 2\delta)(k_{\min} + 2\tau)}{1-c}$。存在第二步动作 $u_1 = (F_1, \alpha_1) \in [F_{\min}, F_{\max}] \times [0, 1]$ 通过通道 1 打破全部死锁碰撞对，**当且仅当** $[F_{\min}, F_{\max}] \cap [F_1^{\text{low}}, F_1^{\text{high}}] \neq \emptyset$。最小化探索总力的最优动作为：

$$\alpha_1^* = 1, \qquad F_1^* = \max(F_{\min}, F_1^{\text{low}})$$

* **适用域**：$c=0$ 时为全局充要条件；$c \in (0, 0.5)$ 且 $F_1^{\text{low}} > F_{\max}$ 或 $F_{\min} > \frac{(S-2\delta)(k_{\min}+2\tau)}{c}$ 时为全局 `COLLISION`；通道 2 救济狭缝区标记 `NOT_APPLICABLE`。

#### `AP-T-03`（全局尺度不变性与双侧饱和解耦定理）

* **前提**：$N \ge 1$，静态未知 $(g, b)$，$\lambda_{\max} \triangleq \min\!\left(\frac{k_{\max}}{k_{\min}},\, \frac{g_{\max}}{g_{\min}}\right) > 1$。
* **陈述**：
1. **线性区 Active No-Go**：若全步长全通道均处于线性区 $[0, S]$（或 $S$ 未知/同比例缩放），则变换 $(x, g, b) \mapsto (\lambda x, \lambda g, b)$ 保持观测分布严格不变。
2. **双侧饱和破局**：当 $S > 0$ 已知且 $b$ 未知（$B > 0$）时，仅凭单侧上饱和 $gS + b$ 无法独立锁定 $g$；在观测轨迹中同时激活上饱和（输出 $gS + b$）与下饱和/零形变（输出 $b$）可作差消去 $b$ 并解出 $g$。

#### `AP-T-05`（有界噪声下主动推入饱和的最小力与双锚点增益区间）

* **前提**：耦合矩阵最大行和 $\bar{\kappa} = \max_i \sum_j K_{ij}$，已知 $S > 0$，噪声界 $\delta \ge 0$。
* **陈述**：
1. 将任意状态推入上饱和的最小力必要条件为 $\max_j p_{t,j} \ge \frac{S k_{\min}}{\bar{\kappa}}$；若全动作空间低于该阈值，系统恒处线性区，尺度不变性 Active No-Go 生效。
2. 若存在上饱和观测 $y_{\text{sat}}$ 与零形变观测 $y_{\text{zero}}$（$\Delta y = y_{\text{sat}} - y_{\text{zero}}$），则增益精确有理数区间为 $g \in \left[\max\!\left(g_{\min},\, \frac{\Delta y - 2\delta}{S}\right),\; \min\!\left(g_{\max},\, \frac{\Delta y + 2\delta}{S}\right)\right]$。

#### `AP-T-08-rev`（三层次策略量词、紧致 Minimax 下界与 $N$ 维可观性统一界，含 `ERRATUM-RANK-OT`）

* **陈述**：
1. **策略级紧致 Minimax 下界**：若动作空间 $\mathcal{U}$ 使任意闭环自适应策略 $\pi \in \Pi_{\text{CL}}$ 均无法令任何通道越出线性区 $[0, S]$，则由上端基准 $(k_{\max}\mathbf{1}, g_{\max}, 0)$ 与下缩点 $(\frac{k_{\max}}{\lambda_{\max}}\mathbf{1}, \frac{g_{\max}}{\lambda_{\max}}, 0)$ 的全步同分布性，有紧致下界：

$$R_T^* \ge \frac{k_{\max}}{2}\left(1 - \frac{1}{\lambda_{\max}}\right)$$

2. **跨动作可观性秩充要条件（`ERRATUM-RANK-OT`）**：在全线性区（标定已知或消元后），$N$ 维柔度向量 $s$ 局部可观的**充要条件**是跨 $T$ 步堆叠可观性矩阵满列秩：

$$\operatorname{rank}\!\big(\mathcal{O}_T(p_{0:T-1})\big) = N, \qquad \mathcal{O}_T(p_{0:T-1}) \triangleq \begin{bmatrix} K \operatorname{diag}(p_0) \\ \vdots \\ K \operatorname{diag}(p_{T-1}) \end{bmatrix}$$

$K$ 秩亏**并不必然**导致多步不可观；仅当对所有合法载荷分布均有 $\operatorname{rank}(\mathcal{O}_T) < N$（如 $K$ 含全零列）时才存在不可观零空间。
3. **$N$ 维联合辨识步数上界**：存在 1 步饱和标定帧与至多 $N$ 步线性独立激励帧时，全场联合辨识步数满足 $T_{\min} \le N + 1$。

---

### 主线二：跨帧消元与机械耦合“内置衰减器”机制

#### `AP-T-04`（跨时间步共享参数逆增益消元律）

* **前提**：静态 $(g, b)$，$g_{\min} > 0$，定义 $t = 1/g \in [1/g_{\max}, 1/g_{\min}]$，$\beta = b/g \in [-Bt, Bt]$。
* **陈述**：对线性区观测 $c_{k,i}(x) = (K d(x, u_{t_k}))_i$，观测约束等价于关于 $(t, \beta)$ 的线性带状不等式 $\vert{}t y_{t_k, i} - \beta - c_{k,i}(x)\vert{} \le \delta t$；饱和区为分段仿射约束（$c_{k,i}$ 替换为 $S$ 或 $0$）。任意两线性区样本作差可消去 $\beta$ 得到一维 $t$ 区间，但 Sequential Set Inversion 必须以外层 $t$ 驱动内层 $\beta \in [-Bt, Bt]$ 盒交集，避免遗漏偏置盒耦合。

#### `AP-T-06-rev`（无预压下耦合衰减器 $T=2$ 步三方程差分消元定理）

* **前提**：2 阵元模型，$c \in (0, 0.5)$，$\alpha_0 = \alpha_1 = 1$（$p_t = (F_t, 0)^\top$），第 0 步通道 1 上饱和、通道 2 耦合线性，第 1 步通道 1 线性。
* **陈述**：因 $p_{t,2}=0$ 彻底解耦 $k_2$，无噪（$\delta=0$）时当且仅当 $c F_0 \neq (1-c) F_1$，可消去 $(g, b)$ 得精确闭式解：

$$k_1 = \frac{c F_0 (y_{0,1} - y_{1,1}) - (1-c) F_1 (y_{0,1} - y_{0,2})}{S (y_{0,2} - y_{1,1})}$$

当 $c F_0 = (1-c) F_1$、通道 2 饱和或 $c=0$ 无耦合衰减时，需 $T \ge 3$ 步或集值反演。

#### `AP-T-07-rev`（单侧上饱和单帧增益收缩失效阈值 $B_{\text{crit}}$）

* **陈述**：定义 $B_{\text{crit}} \triangleq \frac{S}{2}(g_{\max} - g_{\min}) + \delta$。当且仅当 $B > B_{\text{crit}}$ 时，**单条**含噪上饱和观测无法从 $[g_{\min}, g_{\max}]$ 收缩增益先验。
* **适用域**：仅用于单帧收缩诊断，**严禁**据此判定多步全局 `COLLISION`（多步差分仍可消去任意大偏置 $b$）。

#### `AP-T-11`（逐通道最小背景预压 $p_{\min} > 0$ 下的机械耦合破局与最优耦合 $c^*$）

* **前提**：2 阵元模型，逐通道最小背景预压 $p_{t,1} \ge p_{\min} > 0,\; p_{t,2} \ge p_{\min} > 0$；两步主压 $p_0 = (F_0 - p_{\min}, p_{\min})^\top$（通道 1 饱和、通道 2 线性）与 $p_1 = (F_1 - p_{\min}, p_{\min})^\top$（均线性）。
* **陈述**：
1. **$c = 0$ 结构性欠定**：当 $c = 0$ 时无零形变通道，两步中通道 2 读数恒等（$y_{0,2}^0 = y_{1,2}^0$），仅提供 3 个独立无噪方程对应 4 个未知数 $(g, b, k_1, k_2)$，$T = 2$ 步内必然不可辨识。
2. **$c > 0$ 跨步差分破局**：当 $c \in (0, 0.5)$ 且 $F_0 \neq F_1$ 时，通道 2 跨步作差 $y_{0,2}^0 - y_{1,2}^0 = g c (F_0 - F_1)/k_1$ 精确消去偏置 $b$ 与未知刚度 $k_2$，打破欠定与尺度盲区。
3. **最优耦合 $c^*$ 端点定理**：记有效线性系数 $A(c) = c(F_0 - p_{\min})$、$D(c) = (1-c)(F_1 - p_{\min})$，扰动放大上界满足 $|\Delta q_1| \propto \frac{2\eta}{|A(c) - D(c)|}$。在满足通道 1 饱和且线性通道不饱和的可行闭区间 $[c_{\min}, c_{\max}] \subset (0, 0.5)$ 上（$c_{\min} = \max\!\left(0^+,\, \frac{(F_1 - p_{\min}) - S k_{\min}}{F_1 - 2p_{\min}}\right)$，$c_{\max} = \min\!\left(\frac{1}{2}^-,\, \frac{S k_{\min} - p_{\min}}{F_0 - 2p_{\min}},\, 1 - \frac{S k_{\max} - p_{\min}}{F_0 - 2p_{\min}}\right)$），因 $|A(c) - D(c)|$ 为凸函数，最优耦合必在端点取得：

$$c^* = \arg\max_{c \in \{c_{\min},\, c_{\max}\}} \big|c(F_0 - p_{\min}) - (1-c)(F_1 - p_{\min})\big|$$

---

### 主线三：鲁棒扰动包络、协同设计 Pareto 权衡与原生软饱和/异质漂移

#### `AP-T-09`（差分比值噪声放大边界与临界模型失配 $\rho_{\text{crit}}$）

* **陈述**：在总扰动界 $\eta = \delta + \rho$ 下，差分比值灵敏度按 $\mathcal{O}(\eta / \vert{}c F_0 - (1-c) F_1\vert{})$ 放大，需满足最小激励间隔 $\vert{}c F_0 - (1-c) F_1\vert{} \ge \Delta_{\text{exc}}^{\min} > 0$。饱和破局与耦合衰减机制存活的最大容忍常数失配临界值分别为：

$$\rho_{\text{crit}}^{\text{sat}} = \frac{g_{\min} S}{2} - \delta, \qquad \rho_{\text{crit}}^{\text{att}} = \frac{\Delta_{\text{nom}}^{\min}}{2} - \delta$$

#### `AP-T-10-rev` 与 `Corollary AP-T-10.1`（双世界 $g$-相关力包络、MILP 线性化与压缩倍率）

* **前提**：真实物理失配满足按通道力相关包络 $\vert{}h_{\text{true}, i} - h_{\text{nom}, i}\vert{} \le g \hat{\rho}_i(p_t)$，其中 $\hat{\rho}_i(p_t) = \gamma_0 + \gamma_{\text{diag}} p_{t,i} + \gamma_{\text{cross}}\sum_{j \ne i} p_{t,j}$，单世界扰动半径 $\eta_{t,i}(g) = \delta + g\hat{\rho}_i(p_t)$。
* **陈述**：
1. **双世界非对称碰撞门槛与联合纯线性化**：两世界 $w=(x,g,b)$ 与 $w'=(x',g',b')$ 在线性区不可区分的充要条件为：

$$\left|\sum_{j=1}^N K_{ij} p_{t,j}(q_j - q'_j) + (b - b')\right| \le \eta_{t,i}(g) + \eta_{t,i}(g') = 2\delta + (g + g')\hat{\rho}_i(p_t)$$

该约束在 $(q, g, b, q', g', b')$ 联合空间中为**纯线性不等式**，可直接嵌入 MILP 认证器；单世界观测一致性约束 $|y_{t,i} - \sum_j K_{ij} p_{t,j} q_j - b| \le \delta + g \hat{\rho}_i(p_t)$ 在 $(q, g, b)$ 空间同样为纯线性不等式（`Corollary AP-T-10.1`）。
2. **压缩倍率严格区分**：高力帧 $F_0$ 相对低力帧 $F_1$（$F_0 > F_1$）下，纯力相关失配分量（$\gamma_0=0$）的压缩倍率为 $F_0 / F_1$，而单世界总扰动包络的真实压缩倍率为：

$$r(g) = \frac{\delta + g\gamma_0 + g\gamma_1 F_0}{\delta + g\gamma_0 + g\gamma_1 F_1} < \frac{F_0}{F_1} \quad (\delta + g\gamma_0 > 0)$$

#### `AP-T-12`（$(c, S, \pi)$ 协同设计 Pareto 权衡定理）

* **前提**：2 阵元耦合阵列，逐通道最小背景预压 $p_{t,i} \ge p_{\min} > 0$，静态未知 $(g, b)$，总扰动界 $\eta > 0$，探索策略 $\pi$ 需在 $T=2$ 步内完成饱和标定与线性辨识。
* **陈述**：硬件设计参数 $(c, S)$ 与主动探索策略 $\pi$ 的总探索力能耗 $E(\pi) = F_0 + F_1$、最坏认证刚度宽度 $W(c, S, \pi)$ 之间存在严格的三元权衡：
1. **饱和阈值 $S$ 的能耗—动态范围权衡**：在最硬刚度 $k_{\max}$ 下触发通道 1 上饱和所需的最小主压总力满足：

$$F_0^{\min}(c, S) = \frac{S k_{\max} + (1 - 2c) p_{\min}}{1 - c}$$

降低 $S$ 线性降低探索能耗 $F_0^{\min}$；但线性帧为防最软刚度 $k_{\min}$ 饱和，其最大可用信号跨度受限于 $g_{\min}\left(S - \frac{p_{\min}}{k_{\max}}\right)$，故降低 $S$ 同步压缩线性动态范围，在固定噪声 $\eta$ 下放大刚度认证宽度 $W \propto \frac{\eta}{g_{\min}(S - p_{\min}/k_{\max})}$。

2. **耦合强度 $c$ 的可辨识性—裕度权衡**：由 `AP-T-11`，取 $c = 0$ 导致 $T=2$ 步宽度退化为先验全宽；增大 $c$ 至 $c^* \in [c_{\min}(S), c_{\max}(S)]$ 可激活内置衰减器显著压窄 $W$，但同时抬高饱和力下界 $F_0^{\min}(c, S)$（因 $\frac{\partial F_0^{\min}}{\partial c} = \frac{S k_{\max} - p_{\min}}{(1-c)^2} > 0$）。
3. **Pareto 前沿存在性**：在可行域 $\{(c, S) : S > \frac{p_{\min}}{k_{\min}},\, c_{\min}(S) \le c \le c_{\max}(S)\}$ 上，不存在同时全局最小化 $E(\pi)$ 与 $W(c, S, \pi)$ 的单点，最优硬件-策略协同设计构成二维非支配 Pareto 前沿。

* **证明**：由通道 1 在 $k_{\max}$ 处饱和条件 $(1-c)(F_0 - p_{\min}) + c p_{\min} \ge S k_{\max}$ 解得 $F_0^{\min}(c, S) = \frac{S k_{\max} + (1-2c)p_{\min}}{1-c}$，其关于 $S$ 严格递增、关于 $c$ 严格递增（因 $S k_{\max} > p_{\min}$）。在线性帧中，有效可分辨信号跨度上界为 $g_{\min}(S - p_{\min}/k_{\max})$，随 $S$ 减小而单调收缩，导致最坏辨识宽度下界单调上升。两目标函数对 $S$ 的单调性相反，且 $c > 0$ 打破 $c=0$ 欠定瓶颈的同时单调增加 $F_0^{\min}$，故构成严格非支配 Pareto 权衡。$\blacksquare$
* **适用域**：$p_{\min} > 0$ 下硬饱和传感器的机电-策略联合优化；若 $S \le \frac{p_{\min}}{k_{\min}}$ 则预压即触发全饱和，标记 `COLLISION`。

#### `AP-T-13`（原生平滑软饱和破局与轻微通道异质漂移误差界）

* **前提**：
1. 原生光滑凹软饱和函数 $\phi_S(z) = \frac{S z}{S + z}$（$z \ge 0,\; S > 0$），观测 $h_i(x, g, b, u_t) = g \phi_S(z_{t,i}) + b$；
2. 轻微通道异质标定漂移：通道 1 与通道 2 具有各自静态标定 $(g_1, b_1)$ 与 $(g_2, b_2)$，满足 $|g_1 - g_2| \le \Delta_g$、$|b_1 - b_2| \le \Delta_b$（$\Delta_g, \Delta_b \ge 0$）。

* **陈述**：
1. **非齐次曲率打破尺度对称性**：对任意缩放因子 $\lambda > 1$、任意静态刚度 $x$ 与增益 $g > 0$，即使允许偏置 $b' \neq b$ 进行任意补偿，只要主动探索施加两个不同的严格正载荷使某通道标称形变满足 $0 < z_1 < z_2$，则两缩放世界 $(x, g, b)$ 与 $(\lambda x, \lambda g, b')$ 的跨步观测差必严格不等，即：

$$\big[h(x', \lambda g, b', u_2) - h(x', \lambda g, b', u_1)\big] - \big[h(x, g, b, u_2) - h(x, g, b, u_1)\big] = g S \big[f_\lambda(z_2) - f_\lambda(z_1)\big] > 0$$

其中 $f_\lambda(z) \triangleq \frac{z}{S + z/\lambda} - \frac{z}{S + z}$ 在 $z > 0$ 上严格递增。因此原生平滑软饱和**无需触及硬饱和平台**即可通过主动变载荷打破 $(k, g) \mapsto (\lambda k, \lambda g)$ 尺度对称性。
2. **轻微通道异质漂移的差分残余误差上界**：在跨通道差分（如通道 1 饱和/参考观测 $y_{0,1}$ 与通道 2 线性观测 $y_{0,2}$ 作差）中，异质漂移引入的残余误差增量上界为：

$$\varepsilon_{\text{het}} \triangleq \big|(g_1 - g_2) \phi_S(z_{0,2}) + (b_1 - b_2)\big| \le \Delta_g \, \phi_S(z_{0,2}) + \Delta_b \le \Delta_g S + \Delta_b$$

（硬饱和线性区情形下 $\phi_S(z_{0,2})$ 替换为 $z_{0,2} \le S$，上界同样为 $\Delta_g S + \Delta_b$）。而**同通道跨步差分**（如 $y_{0,2} - y_{1,2}$）因共享 $(g_2, b_2)$，不受 $(\Delta_g, \Delta_b)$ 影响。

* **证明**：
1. 对 $f_\lambda(z) = \frac{z}{S + z/\lambda} - \frac{z}{S + z}$ 求导：

$$f'_\lambda(z) = \frac{S}{(S + z/\lambda)^2} - \frac{S}{(S + z)^2}$$

因 $\lambda > 1$ 且 $z > 0$，有 $0 < S + z/\lambda < S + z$，故 $f'_\lambda(z) > 0$ 恒成立。由此对任意 $0 < z_1 < z_2$ 必有 $f_\lambda(z_2) > f_\lambda(z_1)$；两步作差消去 $b$ 与 $b'$ 后差值为 $g S [f_\lambda(z_2) - f_\lambda(z_1)] > 0$。

2. 展开跨通道差分：$y_{0,1} - y_{0,2} = g_1(\phi_S(z_{0,1}) - \phi_S(z_{0,2})) + (g_1 - g_2)\phi_S(z_{0,2}) + (b_1 - b_2) + (e_{0,1} - e_{0,2})$。由三角不等式及 $0 \le \phi_S(z) < S$，即得 $\varepsilon_{\text{het}} \le \Delta_g S + \Delta_b$。$\blacksquare$

* **适用域**：适用于已知光滑凹软饱和特征与轻微通道异质漂移（$\Delta_g S + \Delta_b$ 低于信号分离裕度）；若 $\Delta_g, \Delta_b$ 过大导致 $\Delta_g S + \Delta_b$ 淹没差分信号，需退回同通道多步消元或标记 `NOT_APPLICABLE`。

---

## 4. 精选精确有理数算例集

### 算例 A / B（Stage 1：2 阵元主动破局 vs 幅值受限 Active No-Go）

* **基础参数**：$k_{\min}=1,\; k_{\max}=5,\; c=\frac{1}{5},\; S=1,\; \tau=\frac{1}{2},\; \delta=\frac{1}{20}$，$F_0^{\text{crit}} = \frac{10}{3}$。
* **算例 A（`COLLISION` $\to$ `SEPARATED`）**：$[F_{\min}, F_{\max}] = [1, 5]$，$u_0 = (5, \frac{1}{2})$ 触发死锁（$k_{\text{sat}} = 4$）。由 `AP-T-02` 得 $F_1^{\text{low}} = \frac{3}{2},\; F_1^{\text{high}} = \frac{9}{4}$，最优动作 $u_1^* = (\frac{3}{2}, 1)$ 打破全部死锁碰撞对。
* **算例 B（Active No-Go）**：收紧 $[F_{\min}, F_{\max}] = [10, 12]$。对碰撞对 $x=(1,1)$ 与 $x'=(\frac{21}{10}, 1)$（$\vert{}k_1 - k_1'\vert{} = \frac{11}{10} > 1$），任意合法动作 $u_1 \in [10, 12] \times [0, 1]$ 均满足 $\Vert{}h(x, u_1) - h(x', u_1)\Vert{}_\infty \le \frac{1}{21} < \frac{1}{10} = 2\delta$，全局不可打破。

### 算例 H1（Stage 6 干净锁定版：预压 $p_{\min} > 0$ 下 $c = 0$ 失效 vs $c^* = \frac{1}{5}$ 破局）

* **参数设置**：$N = 2$，$[k_{\min}, k_{\max}] = [\frac{2}{5}, 4]^2$，$[g_{\min}, g_{\max}] = [1, 2]$，$B = 1$，$S = 1$，$\delta = \rho = 0$，逐通道预压 $p_{\min} = \frac{1}{5}$。动作：$p_0 = (4, \frac{1}{5})^\top$，$p_1 = (1, \frac{1}{5})^\top$。
* **两候选世界**：
  * **世界 A**：$x = (2, \frac{2}{5})^\top,\; g = \frac{3}{2},\; b = 0$；
  * **世界 B**：$x' = (4, \frac{4}{5})^\top,\; g' = 1,\; b' = \frac{1}{2}$（满足 $\vert{}k_1' - k_1\vert{} = 2$）。

* **$c = 0$ 无耦合失效**：两世界在 $T = 2$ 步下的全部 $4$ 个通道观测完全重合：

$$y_0^A = y_0^B = \left(\frac{3}{2},\; \frac{3}{4}\right)^\top, \qquad y_1^A = y_1^B = \left(\frac{3}{4},\; \frac{3}{4}\right)^\top$$

* **$c^* = \frac{1}{5}$ 耦合衰减破局**：通道 2 跨步差分 $y_{0,2} - y_{1,2} = \frac{3g}{5k_1}$ 精确消去 $b$ 与 $k_2$，世界 A 得 $\frac{9}{20}$，世界 B 得 $\frac{3}{20} \neq \frac{9}{20}$，两世界严格分离。

### 算例 H2（`ERRATUM-RANK-OT`：$K$ 秩亏但 $\mathcal{O}_2$ 满列秩）

* **参数设置**：$N = 3$，秩亏耦合矩阵 $K = \begin{bmatrix} 1 & 1 & 0 \\ 0 & 1 & 1 \\ 1 & 2 & 1 \end{bmatrix}$（$\operatorname{rank}(K) = 2 < 3$）。
* **两步变载荷**：$p_0 = (1, 0, 0)^\top$，$p_1 = (0, 1, 1)^\top$。堆叠矩阵 $\mathcal{O}_2(p_0, p_1) = \begin{bmatrix} K \operatorname{diag}(p_0) \\ K \operatorname{diag}(p_1) \end{bmatrix}$ 含上三角子阵 $\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 1 & 1 \end{bmatrix}$（行列式为 $1$），故 $\operatorname{rank}(\mathcal{O}_2) = 3 = N$，全场柔度 $s$ 唯一可辨识。

### 算例 G1（修正版：`ERRATUM-G1-STEP2`，$N = 4$ 全场辨识）

* **参数设置**：$N = 4$，$K$ 对角元为 $\frac{7}{10}$、非对角元为 $\frac{1}{10}$，$[k_{\min}, k_{\max}] = [1, 8]^4$，$S = 1$，$g = 2,\; b = \frac{1}{2}$，真实刚度 $x = (2, 4, 2, 8)^\top$，无噪基准。
* **5 步恢复（满足 $T \le N + 1$）**：
  * 第 0 步 $p^{(0)} = (4, 0, 0, 0)^\top$：通道 1 饱和 $y_{0,1} = \frac{5}{2}$，通道 2 线性 $y_{0,2} = \frac{13}{10}$；
  * 第 1 步 $p^{(1)} = (1, 0, 0, 0)^\top$：通道 1 线性 $y_{1,1} = \frac{6}{5}$，联立解出 $k_1 = 2,\; g = 2,\; b = \frac{1}{2}$；
  * 第 2 步 $p^{(2)} = (0, 2, 0, 0)^\top$：因 $d_1 = d_3 = d_4 = 0$，阵元 2 精确形变 $z_2^{(2)} = \frac{7}{10} \cdot \frac{2}{4} = \frac{7}{20}$，输出 $y_{2,2} = \frac{6}{5}$，独立解出 $k_2 = 4$；
  * 第 3、4 步分别施加 $p^{(3)} = (0, 0, 1, 0)^\top$ 与 $p^{(4)} = (0, 0, 0, 4)^\top$，依次独立解出 $k_3 = 2$ 与 $k_4 = 8$。

---

## 5. 显式适用域与负结果边界（Limitations）

为确保论文主张严格受限于数学证明边界，明确界定以下 4 类超域与负结果情形（均标记为 `NOT_APPLICABLE` 或 `COLLISION`，严禁外推）：

1. **超临界模型失配与噪声淹没（$\rho \ge \rho_{\text{crit}}$）**：当真实连续体失配与观测噪声之和超过临界值（$\rho \ge \rho_{\text{crit}}^{\text{sat}}$ 或 $\rho \ge \rho_{\text{crit}}^{\text{att}}$），或出现超出线性力包络 $\hat{\rho}_i(p_t)$ 的非光滑突变（如接触脱粘、材料屈服跳变）时，饱和台阶与差分信号将被最坏扰动淹没，认证宽度无法保证收敛。
2. **非静态跳变漂移（Time-Varying Calibration Drift）**：本理论体系（`AP-T-03` 至 `AP-T-13`）建立在 $T$ 步探索窗口内标定参数 $(g, b)$ 静态不变的假设之上。若传感器在单次短时探索序列内发生显著随机跳变或时变温漂（$g_t \neq g_{t'}$ 或 $b_t \neq b_{t'}$），跨步逆增益消元与差分消元律失效。
3. **强通道异质漂移（Large $\Delta_g, \Delta_b$）**：`AP-T-13` 仅对轻微通道异质漂移提供线性误差增量界 $\Delta_g S + \Delta_b$。若阵列各通道增益/偏置完全独立且差异巨大，跨通道耦合衰减器无法直接消去共享 $(g, b)$，必须退化为逐通道独立的同通道多步标定，步数开销随之上升。
4. **高维全饱和组合瓶颈**：在 $N$ 维阵列中，当多个通道同时处于饱和边界附近且需通过 MILP 进行双世界最坏碰撞直径（WCD）全局认证时，二元饱和指示变量数量随 $T \cdot N$ 增长，在密集强耦合与全饱和混合工况下存在组合求解复杂度瓶颈（需依赖稀疏局部耦合或逐阵元解耦激励策略缓解）。
