# 实验三 v2（v1.2 冻结版）独立复现指南

本文件写给**没有参与实验的独立研究者**：不需要任何外部数据，全部输入由代码内种子生成；按下面命令可从零重建全部数字、图与统计。

## 1. 环境（已实测）

| 项 | 值 |
|---|---|
| OS | Linux 6.6.95 (x86_64) |
| Python | 3.12.11 |
| torch | 2.14.0+cu130（**只用 CPU**，不需要 GPU） |
| numpy | 2.5.4 |
| scipy | 1.17.1 |
| pandas | 2.2.3 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| matplotlib | 3.11.0 |
| 硬件 | 2 核 CPU，3 GB 内存（实测够用） |

依赖导入路径：`v2_lib.py` 会 `sys.path.insert` 上一级的 `exp3_silicon_ablation/` 并 `from exp3_lib import ...`——所以目录结构要保持 `consciousness_experiments/exp3_v2/` 与 `consciousness_experiments/exp3_silicon_ablation/` 同级（冻结包里两者都有）。

## 2. 数据（全部合成，无外部文件）

- 输入 8 维：视觉 one-hot 4 + 触觉 one-hot 4，各加 σ=0.35 高斯噪声；标签 y = (s + t) mod 4（单模态不含答案）。
- 训练集 20,000 条，`seed = 100 + s`（s=0..9，**每个种子不同**）；测试集 2,000 条，固定 `seed = 2026`（所有模型共用）；蒸馏无标签池 40,000 条，固定 `seed = 555`（所有学生共用）。
- 噪声泛化测试：σ ∈ {0.35, 0.50, 0.65, 0.80, 1.00} 各 2,000 条（同测试集 2026）。

## 3. 重建步骤（在 `exp3_v2/` 目录下执行）

```bash
cd consciousness_experiments/exp3_v2

python3 v2_run.py 10          # 主实验 10 条件 x 10 种子 = 100 模型，约 637 s
python3 analyze_v2.py         # -> results/stats_v2.json, summary_v2.csv, fig_v2_1..5
python3 analyze_v2_review.py  # -> results/stats_v2_review.json（审稿回应分析）
python3 v2b_run.py 10         # 2x2 新增格（A_FULL_DISTILL, FF_SELF_DISTILL），约 345 s
python3 analyze_v2b.py        # -> results/stats_v2b.json, anova_2x2_full.csv, fig_v2_6
python3 audit_consistency.py  # -> 必须打印 "19/19 checks passed"
```

`v2_run.py` / `v2b_run.py` 均可断点续跑（按 `condition+seed` 跳过已写入行），重跑请在空 `results/` 下进行，或先删旧的 `v2_results.jsonl` / `v2b_results.jsonl` / `v2_pairs.json`。

## 4. 确定性验证（本机已做）

在干净目录 `/tmp/repro_check_v2/`（无 `results/`）中重跑 `v2_run.py 1` 与 `v2b_run.py 1`（即 seed 0 的 12 个模型），与冻结的 `results/` 逐字段比对：

- 12 行 × 24 个数值字段 = **288 个数值字段，最大绝对差 = 0，失配 0**；
- `v2_pairs.json` seed 0 的 `agree_A_B = 0.917`、`agree_A_BWIDE = 0.9275` 一致。

说明：同机同版本下为**逐位可重现**；跨平台 / 不同 torch 版本可能因 BLAS 与浮点归约顺序差最后几位，判定标准建议用相对容差 1e-6 而不是逐位相等。

## 5. 独立重建后应看到的锚点数字（用于自查）

| 项 | 值 |
|---|---|
| A_FULL acc | .8765 ± .0048（n=10） |
| B_FF_DISTILL acc | .8743 ± .0045 |
| TOST（±1 pp）p | 3.4×10⁻⁴（差值 +0.22 pp，90% CI [−0.06, +0.50]） |
| PCI dz（A vs B） | 15.0（bootstrap 95% CI [10.9, 31.9]） |
| 因果密度 dz / spread dz | 14.6 / 6.05 |
| LOCO-CV R²：struct7 / all8 / metacog | −0.853 / 0.953 / 0.961 |
| 留一种子 AUC（A vs B） | 1.000 |
| OLS ΔR²（PCI，控制 acc + log params） | .718（R² .267 → .985） |
| 2×2 PCI：F_arch / F_train / F_int（df 1,36） | 6398.55 / 16.93 / 16.86 |
| 2×2 PCI 偏 η²：arch / train / int | .994 / .320 / .319 |
| 审计 | `audit_consistency.py` → 19/19 |

## 6. 文件与校验

- 冻结清单：`../exp3_v2_frozen/FROZEN_MANIFEST.md`（全部文件的 md5）。
- 关键产物：`results/v2_results.jsonl`（100 行）、`results/v2b_results.jsonl`（20 行）、`results/v2_pairs.json`、`results/stats_v2.json`、`results/stats_v2_review.json`、`results/stats_v2b.json`、`results/anova_2x2_full.csv`、`results/summary_v2.csv`、`results/audit_consistency.json`、`figures/fig_v2_1..6`。
- 文档：`REPORT_v2_中文.md`（v1.2，投稿候选稿）、`AUDIT_投稿前一致性核查.md`、`INDICATOR_AUDIT_指标审计表.md`、`PREREG_exp3_v2.md`。

## 7. 已知边界（复现者须知）

- 数值一致 ≠ 科学有效：19/19 只说明"报告数字 = 原始 jsonl 重算值"。
- "Liu et al." 指标清单未核实（审计表保留 ⚠️）。
- "蒸馏"是复合干预（数据量 + KL 项 + 教师软标签），2×2 只识别复合训练历史的效应。
- 所有结论不证明任何系统有/无意识。