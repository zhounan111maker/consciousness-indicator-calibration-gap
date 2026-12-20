# 实验二｜AID 试次结构与数据规格（给程序员的清单）

## 条件编码
- `expected` ∈ {high, low}（cue 文字："接下来：较强" / "接下来：较弱"，cue 与刺激间隔 1.5–2.5 s）
- `delivered` ∈ {T_high, T_low}（个体化校准：评分 70 / 30 对应温度）
- `block` ∈ {report, noreport}
- `violation` = int(expected != delivered)
- 每区组 80 试次（4 条件各 20，随机顺序），report 与 noreport 区组各 2 个，区组顺序平衡

## 试次时间线（单试次）
| 时间 | 事件 | 记录 |
|---|---|---|
| 0 ms | cue 出现（文字 + 颜色框） | cue_onset (TTL) |
| 1500 ms | 注视十字，jitter 1500–2500 ms | — |
| t_stim | 热刺激 200 ms（基线 32°C，峰值 T，10°C/s） | stim_onset / stim_offset (TTL) |
| +200 ms 起 | report：强度 0–10、不适 0–10 评分（4000 ms）；noreport：无评分 | rating_intensity, rating_unpleasant, rt |
| +800 ms 起 | cover task：中央数字奇偶（F=奇 / J=偶），600–1200 ms 随机延迟后出现，最长 1500 ms | cover_key, cover_rt, cover_acc |
| 试次末 | "下一试次会有多强？" 0–10 预测（report 区组每试次；noreport 区组仅在区组末一次） | pred_next |
| ITI | 1000–1500 ms | — |

## 连续记录
ECG（1000 Hz）、瞳孔（≥60 Hz）、呼吸（≥100 Hz）全程连续；事件打点用 TTL/串口标记。

## 导出 CSV 列
`subject, block, block_idx, trial, trial_in_block, expected, delivered, temperature_c, violation,
cue_onset_ms, stim_onset_ms, stim_offset_ms, rating_intensity, rating_unpleasant, rating_rt_ms,
pred_next, cover_key, cover_rt_ms, cover_acc`

## 2AFC 辨别测试块（每个区组末）
连续给两个刺激：一个为 T_high、一个为 T_low（随机顺序），被试判断"第二个比第一个强还是弱"（F/J），20 试次 → 计算 d′（信号检测论）。

## 数据处理约定
- 前 20 试次（期望建立期）不进主要分析，但保留在 CSV 中（列 `is_warmup = trial_in_block < 20`）。
- HEP：R 波后 200–600 ms 均值；以 stimulus-locked 的 R 峰分段；剔除 RR 异常试次。
- 瞳孔：刺激前 500 ms 基线 → 刺激后 0.5–2 s 平均直径变化（%）。
- 心理物理：report 评分与 delivered 的个体化斜率进入 LMM 协变量。