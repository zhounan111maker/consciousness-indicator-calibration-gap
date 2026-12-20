# Functional competence does not calibrate consciousness-related structural measures

A controlled ablation + distillation study asking one question:

> **If two systems behave identically on a task, can consciousness-related structural indicators still tell them apart — and do those indicators track behaviour at all?**

Answer from 120 trained models over 10 seeds: **yes to the first, no to the second.**

| | |
|---|---|
| Accuracy (recurrent workspace vs. distilled feedforward) | **87.65 % vs 87.43 %** (Δ = +0.22 pp, TOST p = 3.4 × 10⁻⁴, 90 % CI [−0.06, +0.50] pp) |
| PCI proxy | **0.945 vs 0.491**, paired *dz* = **15.0**, bootstrap 95 % CI [10.9, 31.9] |
| Causal density | 0.059 vs 0.000, *dz* = 14.6 |
| Cross-architecture prediction of accuracy by structural indicators | **LOCO-CV R² = −0.85** |
| Architecture identification from indicators (not accuracy) | AUC = **1.00** (accuracy-only: 0.40) |
| ΔR² for PCI after controlling accuracy + log params | **.718** (R² .267 → .985) |
| Architecture × training ANOVA on PCI | F(1,36) = **6398.55**, partial η² = .994 |

The point is not that the indicators are meaningless — it is that **task performance cannot validate them**, in either direction: they are neither necessary nor sufficient for function, and they are not a substitute for a theory of consciousness.

---

## Why this experiment exists

Indicator-based approaches to machine consciousness (PCI, causal density, ignition measures, metacognition AUROC) are increasingly applied to AI systems, often with the implicit premise that a system which performs a task well and scores high on an indicator is a better candidate for consciousness. That premise has two halves, and both are testable:

1. **Can behaviour be held constant while structure varies?** If yes, indicator differences are not explained by performance differences.
2. **Do structural indicators predict behaviour across architectures?** If no, then behaviour cannot be used to calibrate them.

This repository reports a study designed so that a null result is as informative as a positive one.

## Design

A small synthetic task with no shortcut structure: 8-dimensional input (visual one-hot 4 + tactile one-hot 4, Gaussian noise σ = 0.35), target `y = (s + t) mod 4`. Neither modality alone carries the answer, so the network must integrate across modalities. Train 20 000 trials, 4 000 Adam steps, batch 256.

Ten conditions × 10 seeds (100 models), plus a 2×2 architecture × training-history extension of 2 further conditions × 10 seeds (20 models) — 120 in total:

| Condition | Recurrence | Broadcast (top-k = 4 of 8) | Training | Params |
|---|---|---|---|---|
| `A_FULL` | ✓ | ✓ | cross-entropy | 1900 |
| `B_FF_DISTILL` | ✗ | ✗ | distilled from `A_FULL` (KL T=2 + CE) | 452 |
| `FF_WIDE_DISTILL` | ✗ | ✗ | distilled from `A_FULL` | **1894** (param-matched to 1900) |
| `A_FULL_SMALL` | ✓ | ✓ | cross-entropy | **500** (param-matched to 452) |
| `A_FULL_DISTILL` | ✓ | ✓ | distilled from `A_FULL` | 1900 |
| `FF_SELF_DISTILL` | ✗ | ✗ | distilled from `FF_ONLY` | 452 |
| `NO_BROADCAST` | ✓ | ✗ | cross-entropy | 1476 |
| `NO_RECUR` | ✗ | ✓ | cross-entropy | 876 |
| `FF_ONLY` | ✗ | ✗ | cross-entropy | 452 |
| `SHUFFLED_FULL` | ✓ | ✓ | cross-entropy, **labels shuffled** | 1900 |
| `UNTRAINED_FULL` | ✓ | ✓ | none | 1900 |
| `UNTRAINED_FF` | ✗ | ✗ | none | 452 |

Indicators (all implemented in `exp3_v2/v2_lib.py`, definitions and construct-validity notes in `exp3_v2/INDICATOR_AUDIT_指标审计表.md`):

- **behaviour** — accuracy, accuracy under five noise levels (σ 0.35–1.00), metacognitive AUROC2
- **causal structure** — PCI proxy (perturb → binarise → LZ76), causal density (VAR(1) effective connectivity), perturbation spread
- **dynamics** — ignition Hill exponent *n* and threshold *k*, settling steps, state-transition rate

## Results

### 1. Behaviour is equivalent; structure is not

`A_FULL` vs `B_FF_DISTILL`, paired by seed (n = 10):

- accuracy .8765 ± .0048 vs .8743 ± .0045 → **Δ = +0.22 pp**, 90 % CI [−0.06, +0.50], **TOST p = 3.4 × 10⁻⁴** against a pre-specified ±1 pp equivalence bound
- argmax agreement 92.3 % — equivalence on *accuracy*, not identity of decisions
- PCI *dz* = 15.0, causal density *dz* = 14.6, spread *dz* = 6.05, state-transition rate *dz* = 31.2
- effect sizes use the **seed as the independent unit** (n = 10); test trials and within-model dynamics samples are never treated as replicates. Cluster bootstrap (4 000 resamples), sign consistency (10/10), and Wilcoxon exact tests all agree.

### 2. Parameter matching and behaviour matching do not remove the gap

| Contrast | Params | Accuracy | PCI |
|---|---|---|---|
| `A_FULL` vs `FF_WIDE_DISTILL` | 1900 vs **1894** | .8765 vs **.8838** (student *higher*) | .945 vs **.373**, *dz* = 19.3 |
| `A_FULL_SMALL` vs `FF_ONLY` | 500 vs **452** | .8632 vs .8743 | .997 vs **.491**, *dz* = 10.5 |

With the same parameter count and an equal-or-better student, PCI falls by more than half a point of its full range.

### 3. Structural indicators do not predict behaviour across architectures

Leave-one-condition-out cross-validation (10 held-out architecture conditions):

| Feature set | LOCO-CV R² | Seed-cluster bootstrap 95 % CI |
|---|---|---|
| structural 7 (no metacognition) | **−0.853** | [−1.429, +0.029] |
| PCI alone | −0.390 | [−0.406, −0.375] |
| all 8 | +0.953 | [+0.897, +0.974] |
| metacognitive AUROC2 alone | +0.961 | [+0.943, +0.973] |

The high *all-8* figure is entirely carried by metacognitive AUROC2, which is defined over confidence-versus-correctness and therefore contains behavioural information by construction. **The structural subset predicts worse than the grand mean.**

### 4. Indicators identify architecture, not consciousness

A vs B: AUC = 1.00 with indicators, 0.40 with accuracy alone; seed-held-out CV also 1.00, so this is not seed leakage.

But a feedforward student distilled from a *recursive* teacher differs from a feedforward student trained by cross-entropy — same architecture, same parameter count (452), same accuracy (.8743): **AUC = 0.86** (seed-held-out 0.89), driven by ignition threshold (single-feature AUC 0.78) and Hill *n* (0.70). These indicators are better described as an **architecture + training-history fingerprint** than as an architecture metric.

### 5. The 2×2 separates architecture from training history

Balanced design, n = 10 per cell, N = 40, all effects df = (1, 36):

| Dependent variable | Architecture F | p | partial η² | Training F | p | partial η² | Interaction F | p | partial η² |
|---|---|---|---|---|---|---|---|---|---|
| **PCI** | **6398.55** | 3.8×10⁻⁴² | **.994** | 16.93 | 2.2×10⁻⁴ | .320 | 16.86 | 2.2×10⁻⁴ | .319 |
| Causal density | 5636.79 | 3.7×10⁻⁴¹ | .994 | 78.97 | 1.3×10⁻¹⁰ | .687 | 78.97 | 1.3×10⁻¹⁰ | .687 |
| Spread | 645.18 | 1.4×10⁻²⁴ | .947 | 6.01 | .0192 | .143 | 6.01 | .0192 | .143 |
| Ignition threshold | 42.43 | 1.4×10⁻⁷ | .541 | 8.70 | .0056 | .195 | 6.14 | .0181 | .146 |
| Ignition Hill *n* | 17.19 | 2.0×10⁻⁴ | .323 | 0.35 | .558 | .010 | 0.72 | .401 | .020 |
| Metacognitive AUROC | 13.76 | 7.0×10⁻⁴ | .276 | 4.08 | .0508 | .102 | 7.58 | .0092 | .174 |

The training and interaction rows for PCI are numerically almost identical because **the training effect exists only in the recurrent cells**: distill − CE gives PCI +0.049 (95 % CI [0.027, 0.072], t(9) = 4.91, *dz* = 1.55) in recurrent networks and +0.000 (p = .99) in feedforward ones. All three feedforward cells sit at PCI .491–.494. Partial η² values are each relative to their own error term and **must not be summed**.

This confinement is indicator-specific, not a general property of the manipulation: in the feedforward cells the same protocol does move **ignition threshold** (−1.15, p = .020, *dz* = −0.90) and **Hill *n*** (+0.29, p = .035, *dz* = 0.78). Report per indicator, not as "training history does not matter".

Note the composite intervention: the "distillation" cells change the data pool (40 k unlabelled), the loss (KL term), and the teacher signal at once. What the 2×2 identifies is the effect of *this training protocol*, not of a distillation mechanism in isolation.

### 6. High indicators, no function

| Condition | PCI | Causal density | Accuracy |
|---|---|---|---|
| `SHUFFLED_FULL` | 1.084 | 0.106 | **.244** |
| `UNTRAINED_FULL` | 1.014 | 0.099 | **.249** |
| `A_FULL` (trained) | 0.945 | 0.059 | **.877** |

Chance is .25. Two systems with no task competence outscore the trained one on every structural measure.

## What this does **not** show

- It does not show that PCI, causal density, or ignition measures are unrelated to consciousness. It shows that **task performance cannot calibrate them**.
- It does not license any verdict about whether any system — biological or artificial — is conscious.
- It does not establish a causal role for recurrence. ΔR² = .718 after controlling accuracy and log-parameter count is a **robust association**; architecture, activation statistics, and optimisation path remain entangled.
- It does not cover large models, naturalistic tasks, or non-synthetic data. Parameters here range from 452 to 1900.
- Coverage of the Butlin et al. (2023) indicator-property list is partial by construction: **0 of 14 fully measured, 4 partially (RPT-1, RPT-2, GWT-2, HOT-2), 10 untested**. These scores are not a "Butlin count".
- Same-named indicators in other papers are not the same construct (e.g. Phua 2025's *Ignition Sharpness*, a peak time-derivative of workspace activation, is not this repository's *ignition Hill n*, a Hill coefficient of activation versus input gain). Any comparison must be made at the level of formulas.
- The "Liu et al." workspace-indicator framework referenced in the audit table **could not be verified** and is marked ⚠️ rather than filled in with a speculative citation.

## Repository layout

```
exp1_no_report_duration/   preregistration + runnable task (browser + PsychoPy) + power analysis  [not executed]
exp2_interoception/        preregistration + AID trial spec + power analysis                       [not executed]
exp3_silicon_ablation/     v1: 7 conditions x 10 seeds = 70 models; report, results, figures, FROZEN_MANIFEST.md
exp3_v2/                   v2 (frozen, submission candidate): 100 + 20 models,
                           REPORT_v2_中文.md, AUDIT_投稿前一致性核查.md, INDICATOR_AUDIT_指标审计表.md,
                           PREREG_exp3_v2.md, REPRODUCE_v2.md, FROZEN_MANIFEST.md
exp4_cogitate/             preregistration + analysis utilities for COGITATE secondary analysis     [not executed]
```

Only Experiment 3 was executed here — it needs no human participants, no lab equipment, and no external data. Experiments 1, 2, and 4 are shipped as preregistrations and runnable scaffolding; they require an EEG lab + IRB, a thermal stimulator + ECG + eyetracker, and COGITATE data access respectively.

## Reproduce

CPU only, 2 cores, ~3 GB RAM, ~17 minutes total.

```bash
pip install numpy scipy pandas scikit-learn statsmodels matplotlib torch

cd exp3_v2
python3 v2_run.py 10           # 100 models, ~637 s
python3 analyze_v2.py          # stats_v2.json, summary_v2.csv, fig_v2_1..5
python3 analyze_v2_review.py   # reviewer-response analyses
python3 v2b_run.py 10          # 2x2 cells, ~345 s
python3 analyze_v2b.py         # anova_2x2_full.csv, fig_v2_6
python3 audit_consistency.py   # must print: 19/19 checks passed
```

Verified environment: Python 3.12.11, torch 2.14.0 (CPU), numpy 2.5.4, scipy 1.17.1, pandas 2.2.3, scikit-learn 1.9.1, statsmodels 0.15.0, matplotlib 3.11.0, Linux x86_64.

`audit_consistency.py` recomputes 19 headline numbers from the raw JSONL and compares them with the saved statistics files and the report text: **19/19 pass**. Determinism was checked by re-running seed 0 in a clean directory — 12 models, 288 numeric fields, **maximum absolute difference 0**. Note that numeric consistency is not scientific validity, and a same-machine re-run is not an independent replication.

## Provenance

Both experiment stages are frozen with per-file MD5 manifests (`exp3_silicon_ablation/FROZEN_MANIFEST.md`, `exp3_v2/FROZEN_MANIFEST.md`). Analyses after freezing are additive only; the core analysis of v1.2 is not modified further. Reviewer-response revisions between v1.1 and v1.2 are itemised at the top of `exp3_v2/REPORT_v2_中文.md` and in `exp3_v2/AUDIT_投稿前一致性核查.md`.

## Citation

```bibtex
@misc{ma2026functional,
  author       = {Ma, Yipeng},
  title        = {Functional competence does not calibrate consciousness-related structural measures},
  year         = {2026},
  howpublished = {\url{https://github.com/zhounan111maker/consciousness-indicator-calibration-gap}},
  note         = {Independent Researcher. Code, data, and frozen manifests.}
}
```

See `CITATION.cff`.

## License

Code: MIT (`LICENSE`). Text, figures, and result data: CC BY 4.0 (`LICENSE-docs`).

## 中文摘要

本项目检验一个问题：**两个系统在任务上表现相同，内部结构指标是否仍然不同？这些指标又能否反过来预测表现？**

120 个模型、10 个种子的结果是：前者是，后者否。

- 递归工作空间与前馈蒸馏学生的准确率相差 **0.22 个百分点**（TOST p = 3.4×10⁻⁴，通过预注册的 ±1 pp 等效界），但 PCI 相差 **15 个 Cohen's dz**（.945 vs .491），因果密度 14.6 个 dz。
- 参数量匹配（1894 vs 1900）时，学生准确率反而更高，PCI 仍从 .945 掉到 .373（dz = 19.3）。
- 用结构指标跨架构预测准确率：**LOCO-CV R² = −0.85**（比用均值预测还差）。全部 8 指标 R² = 0.95 完全由元认知 AUROC 驱动，而该指标按定义就包含"置信度—正确性"的行为信息。
- 用指标区分架构：AUC = 1.00（留一种子仍 1.00）；只用准确率：0.40。但同架构同参数的两类前馈模型之间 AUC 也有 0.86 —— 指标是"架构 + 训练历史的指纹"，不只是架构度量。
- 2×2（架构 × 训练历史）：PCI 的架构效应偏 η² = .994，训练效应只出现在递归格（+0.049，dz = 1.55；前馈格 +0.000，p = .99）。
- 反向证据：标签打乱、完全未训练的递归网络 PCI 高达 1.08 / 1.01，准确率只有 .244 / .249（机会水平 .25）。

**边界**：这些结果只支持"功能能力不能校准意识相关的结构指标"，不支持"这些指标与意识无关"，更不能据此判断任何系统有无意识。实验一、二、四因需要被试、设备或外部数据，仅交付预注册与可运行脚手架。
