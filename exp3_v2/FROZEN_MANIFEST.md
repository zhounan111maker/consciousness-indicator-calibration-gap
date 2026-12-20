# 实验三 v2（v1.2）冻结清单 — FROZEN_MANIFEST

- 冻结日期：2026-12-20
- 版本：v1.2（投稿候选版；此后不再改核心分析）
- 说明：本目录是 `exp3_v2/` 的逐文件副本。数值复现见 `REPRODUCE_v2.md`；
  一致性核查 `python3 audit_consistency.py` → 19/19 PASS；
  确定性验证：干净目录重跑 seed 0（12 模型、288 个数值字段），最大绝对差 = 0。

| 文件 | 字节 | md5 |
|---|---|---|
| `analyze_v2b.py` | 3934 | `d242052c9a90d2438ddf690fd3cdc04c` |
| `analyze_v2.py` | 16450 | `d3858d758dc8b6d5de04fa65f5c90cdd` |
| `analyze_v2_review.py` | 5406 | `603f5894bc6eaf9eeaf1b47ad1a079c4` |
| `audit_consistency.py` | 4668 | `65e1250f19f15f382da41c44be6ad31b` |
| `AUDIT_投稿前一致性核查.md` | 7356 | `2241bdd27a5d0f3ec70587616958d7a7` |
| `figures/fig_v2_1_equivalence_dissociation.png` | 122145 | `6cee46ccae242f7b15ea9044e9ea3dd2` |
| `figures/fig_v2_2_acc_vs_pci.png` | 92067 | `7fe3cf830618ee9bf232b6fcddfdfd42` |
| `figures/fig_v2_3_generalization.png` | 128683 | `789a8897217dc11050cfd077c9747e98` |
| `figures/fig_v2_4_loco_prediction.png` | 175896 | `579af1b86eddb14ee6cb98b6d59ecff8` |
| `figures/fig_v2_5_arch_classification.png` | 72989 | `5e9ed0685e42d6b0a087e3fa5373c795` |
| `figures/fig_v2_6_2x2_arch_training.png` | 58683 | `bcffdcd5e35701c610345a7b6e4b6e0f` |
| `INDICATOR_AUDIT_指标审计表.md` | 9560 | `c08f0dda4bec4e2228387235151ac0cb` |
| `PREREG_exp3_v2.md` | 5259 | `038807bc9a3be1773692418ffbcbe6e1` |
| `REPORT_v2_中文.md` | 18971 | `c48c1ffc0e5e9b8a98666dfc126a835a` |
| `REPRODUCE_v2.md` | 4557 | `6cba7af2a10f49517dfb91c7e33f354c` |
| `results/anova_2x2_full.csv` | 3990 | `19a0a37cd6c376b30d86404dd420ae55` |
| `results/audit_consistency.json` | 2097 | `9da4f719f851e7fc57c679d4002f9b8e` |
| `results/run_v2b.log` | 2499 | `9f72915097b2a0494bfbacb2d98e26f5` |
| `results/run_v2.log` | 12510 | `351ffe459993dc93a7949f8ff9ad6596` |
| `results/stats_v2b.json` | 2233 | `6eb7c18addc6049fbd962935cd8731c6` |
| `results/stats_v2.json` | 10302 | `8ead7f71035a9d88394915f35ac5b0b5` |
| `results/stats_v2_review.json` | 3546 | `07d374b9fe9a5e204c1258e9d15da2bc` |
| `results/summary_v2.csv` | 1584 | `163af45f4e00d95caefdc470fb0b47a7` |
| `results/v2b_results.jsonl` | 14987 | `5128f1afb6e55eeba2c295d88802cfed` |
| `results/v2_pairs.json` | 848 | `7232caaa5dbbab20e70e463972a25243` |
| `results/v2_results.jsonl` | 75367 | `2d7a0513e8786f246a7af7f8d5c9e9b4` |
| `v2b_run.py` | 2869 | `0e6c75003dd4be1195c8165eccb8809d` |
| `v2_lib.py` | 4036 | `3db45bd58ff093f763bcd5937d8ea17c` |
| `v2_run.py` | 3805 | `28c6ae39fe2c6f28a899ba450138df33` |
