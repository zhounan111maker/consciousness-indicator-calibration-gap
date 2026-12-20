# 实验三 v2｜指标审计表：Butlin 清单映射 + 构念效度核查

- 日期：2026-12-20
- 目的：把 v2 的每一项指标写清楚——**它测的是什么构念、怎样计算、在什么条件下才适用、对应哪条 indicator property、不测什么**——避免把不同文献的操作化当成同一个构念。
- 状态：v1 审计；需要你在"Liu et al."一栏确认确切文献（见 §4）。

---

## 1. 三条使用规则（先写死，再谈映射）

1. **架构事实 ≠ 测得的指标**。例如"FULL 有 top-k 工作空间"是设计参数（0/1），不是从系统观测里测出来的指标；把它和 PCI 这样的数值指标混在一起做"属性计数"会人为抬高"属性满足度"。
2. **代理 ≠ 理论量**。PCI 代理不是 Φ；因果密度不是整合信息；任何"指标 → 意识概率"的换算都没有被独立校准过。
3. **名字相同 ≠ 构念相同**。例如 Phua (2025) 的 Ignition Sharpness（工作空间总激活的时间导数峰值）与我们的 ignition Hill n（读出层激活 vs 输入增益的 Hill 系数）不是同一个量。跨文献对齐必须写到公式一级。

---

## 2. Butlin et al. (2023, arXiv:2308.08708 / TiCS 2025) 14 条 indicator properties × 本 v2 的覆盖

| 属性 | 原文要点 | v2 是否测量 | 对应指标/操作化 | 覆盖程度与说明 |
|---|---|---|---|---|
| **RPT-1** | Input modules using algorithmic recurrence | 架构是（0/1）；动态有代理 | `recurrent`（架构）、`settling_steps`、`state_transition_rate`、`pci` | **部分**：架构层面有/无递归；动态层三个代理只说明"状态是否随时间演化"，不等于"输入模块用算法递归" |
| **RPT-2** | Input modules generating organised, integrated perceptual representations | 仅弱代理 | `causal_density`、`spread` | **弱**：测的是单位间有效连接/扰动扩散，不是"表征是否有组织、是否整合" |
| **GWT-1** | Multiple specialised systems operating in parallel (modules) | 否 | — | 本模型是"单一输入→核心→读出"，没有并行专用模块；不适用 |
| **GWT-2** | Limited capacity workspace (bottleneck + selective attention) | 架构是；动力学有影子 | 架构 `broadcast`（top-k=4/8）、`ignition_threshold`、`ignition_hill` | **弱**：瓶颈是设计参数；Hill 系数只是"激活 vs 增益"的陡峭度，不是"容量限制"或"选择性注意"的测量 |
| **GWT-3** | Global broadcast: information available to all modules | 否（未测） | — | 未直接测"广播可得性"；本实验没有多下游模块可探 |
| **GWT-4** | State-dependent attention; query modules in succession | 否 | — | 未测 |
| **HOT-1** | Generative, top-down or noisy perception modules | 否 | — | 模型无生成/自上而下部分 |
| **HOT-2** | Metacognitive monitoring distinguishing reliable representations from noise | 部分 | `metacog_auroc2`（置信度区分对/错的 type-2 ROC 面积） | **部分**：只测"置信度是否校准到正确性"，没有"可靠 vs 噪声"的显式标记，也没有监控机制本身 |
| **HOT-3** | Agency guided by belief-formation & action selection, updating on metacognition | 否 | — | 无行动/目标/信念更新（任务为单步监督分类） |
| **HOT-4** | Sparse and smooth coding generating a "quality space" | 否 | — | 未测 |
| **AST-1** | Predictive model of current attention state | 否 | — | 未测 |
| **PP-1** | Input modules using predictive coding | 否 | — | 模型不是预测编码架构 |
| **AE-1** | Agency: learning from feedback, goal pursuit | 否 | — | 监督学习、无目标/回报 |
| **AE-2** | Embodiment: modeling output–input contingencies | 否 | — | 无身体/输出-输入偶联 |

**覆盖率读数**：14 条中 **0 条完全测量**，**4 条部分覆盖**（RPT-1、RPT-2、GWT-2、HOT-2），**10 条未测**。
→ 所以本文**不能**说"测了 Butlin 的 indicator properties"，只能说"测了与 RPT/GWT/HOT-2 文献最接近的几个**过程层面的代理量**"。

---

## 3. 逐指标的构念效度审计（v2 的 8 个指标）

| 指标（v2 名称） | 测的对象（构念） | 计算公式 | 适用条件 | 不测什么 | 已知混淆 / 敏感性 |
|---|---|---|---|---|---|
| `acc` | 一级任务正确率（功能） | 2000 试次独立测试集，4 类 | 任意 | 二级意识、体验 | 测试集抽样（±0.005）；噪声 σ |
| `acc_sigma_*`（泛化） | 噪声鲁棒性 | σ ∈ {0.35,0.5,0.65,0.8,1.0} 各 2000 试次 | 任意 | 分布外泛化（只改噪声，不改结构） | 与训练 σ 相同；OOD 只此一维 |
| `metacog_auroc2` | 元认知敏感性（HOT-2 部分） | P(conf_correct > conf_incorrect)+½ties，置信度 = max softmax | 需有错误试次（准确率 < 100%） | "监控机制"本身；可靠/噪声的显式判别 | softmax 标定；蒸馏温度 T 影响置信度尺度（排名可能稳） |
| `pci` | 扰动后时空响应的复杂度（IIT-adjacent） | 步 2 加 N(0,1.5) 扰动 → 8×32 二值矩阵（>中位数）→ LZ76 × log2(n)/n | 需时间演化（FF 退化为"重复块"） | 不是 Φ；不测因果整合的程度 | 阈值（中位数）、扰动幅度 1.5、T=8、n_h |
| `causal_density` | 单位间线性有效连接的平均强度 | VAR(1): h_{t+1}≈A h_t（岭 λ=1e-2），mean off-diag \|A_ij\| | 需时间演化；线性假设 | 非线性因果、整合信息 | 采样长度 1024 试次、λ；FF 恒为 0 |
| `spread` | 局部扰动传播到多少其他单元（整合的扰动代理） | 扰动一半单元（步 2）→ 终态 \|Δh\|>0.1 的非扰动单元比例 | 需时间演化；需权重可扰动 | 不等于"信息整合"（只是传播） | 阈值 0.1、扰动方式 ±1、步数 |
| `ignition_hill` | 激活 vs 输入增益的 Hill 系数（"全或无"陡峭度，GWT-adjacent） | \|z(g)\| 均值 vs g∈[0,1.6] 17 档，拟合 y=y0+(ymax−y0)g^n/(k^n+g^n) | 需增益操纵；读出层单调解 | 不是"广播"；不是"点火事件检测" | 拟合初值/边界；种子间 SD 大（0.2–2.5）；窗口 17 点 |
| `ignition_threshold`（=Hill k） | 半最大激活时的输入增益（点火阈值代理） | 同上 Hill 拟合的 k | 同上 | 同上 | 同上 |
| `settling_steps` | 处理步内达到稳态所需步数 | 第一个满足 ‖h_t−h_{t−1}‖<0.01 的 t 的均值（≤T） | 需时间演化；FF=1 | 不是"意识持续时长" | 阈值 0.01；T=8 截断（FULL 常=8，未真正收敛） |
| `state_transition_rate` | 阈值化状态在步间的变化率 | 每步每单元 b_t≠b_{t−1} 的比例 | 需时间演化；FF=0 | 不测"状态转移"的语义内容 | 二值化阈值（每试次时间中位数） |

---

## 4. 与其它操作化体系的对齐（公式一级）

| 文献/体系 | 条目 | 定义 | 与 v2 的关系 |
|---|---|---|---|
| **Butlin et al. (2023/2025)** | 14 条 indicator properties（见 §2） | 定性/架构属性，无统一数值操作化 | v2 只对 RPT-1/2、GWT-2、HOT-2 有部分代理；**不能当作"Butlin 计数"** |
| **Phua (2025, arXiv:2512.19155)** | GBI（global broadcast index） | 工作空间槽两两相似度的 participation coefficient，对槽与时间取均值 | v2 **未实现**（我们的模型无多槽 → 若做，需把 top-k 单元当槽） |
| | Ignition Sharpness | 工作空间总激活范数的时间导数峰值 | **不同构念**：v2 的 `ignition_hill` 是"输入增益—激活"曲线的 Hill 系数；若要对齐需另算"时间导数峰值"（v2 未算） |
| | Type-2 AUROC | 置信度区分正误的 ROC 面积 | **同构念同公式**（我们的 `metacog_auroc2`） |
| | PCI-A | 扰动 + LZ 压缩的复杂度代理 | 思路相近，但 v2 的 `pci` 扰动的是核心 h、二值化用中位数、归一化 c·log2(n)/n；**细节不同，不能直接比较数值** |
| **"Evaluating Global Workspace Markers in Contemporary LLM Systems" (Preprints 202601.1683)** | M1–M6（central workspace；parallel modules；selection；capacity/bottleneck；persistence；goal-tracking） | 定性 satisfaction × confidence 评分 | 不用于数值对照；可作"GWT 属性是否在场"的定性检查表 |
| **GNWT 实验文献（Dehaene 等）** | ignition：全或无、非线性、阈值 | 神经/行为阈值与非线性 | v2 的 `ignition_hill`/`ignition_threshold` 是其在增益维度的弱代理 |
| **"Liu et al."** | ⚠️ **未核实** | — | 在本机网络检索（2026-12-20）中未能找到可确认的"Liu et al."工作空间指标清单；请给出确切文献（标题/年份/DOI），我再把这一行补成公式一级对照 |

---

## 5. 审计结论（写进论文的"Limitations / Measurement"段）

1. v2 的指标体系是**过程层面的代理**：5 项结构/动力指标（PCI、因果密度、扩散、点火 Hill n、点火阈值）+ 2 项动力指标（settling_steps、state_transition_rate）+ 1 项元认知指标（AUROC2）+ 行为（acc、泛化）。
2. 对应 Butlin 清单只能算 **部分覆盖 4/14**（RPT-1、RPT-2、GWT-2、HOT-2），其余 10 条未测——**绝不能**把"本实验指标分数"说成"Butlin indicator 满足数"。
3. 跨文献同名指标（如 Ignition Sharpness vs ignition Hill n）**不是同一构念**；任何"指标法"论文必须写到公式一级才可比。
4. 因此 v2 的可辩护主张只有一条：**这些过程指标不能被任务行为校准（既非必要也非充分）**——不是"这些指标没有意识相关性"，更不是"某系统有/无意识"。