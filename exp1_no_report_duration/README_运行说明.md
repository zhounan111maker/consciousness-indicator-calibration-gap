# 实验一目录：运行说明

## 文件
| 文件 | 说明 |
|---|---|
| `PREREG_实验一_无报告_刺激持续时间.md` | 预注册正文（先冻结、再采集） |
| `task_no_report_duration.html` | 浏览器版任务：双击即可运行；含配置页、6 区组、CSV 导出 |
| `task_psychopy.py` | PsychoPy 实验室版：含 64 导 EEG 触发器（并口 TTL）接口 |
| `power_exp1.py` | 功效分析复现代码 |

## 浏览器版怎么跑
1. 双击 `task_no_report_duration.html`（推荐 Chrome/Edge，全屏）。
2. 填被试编号，选择区组模式（`all` / `noreport` / `report`），每条件试次数默认 40。
3. 按提示操作：注视点颜色 F=蓝 / J=橙；报告区组再按 1–4 报朝向（0=没看见）。
4. 结束后点"下载数据 CSV"。

**校准**：默认 4° 偏心 ≈ 150 px（96 dpi、57 cm 视距、4 cm）。正式收集前请按显示器实际 dpi 与视距改 `CFG.ECC_PX`，并测一次帧率与呈现时长（页面会记录 `actual_stim_ms`）。

**局限**：浏览器 `setTimeout/rAF` 计时精度约 1 帧（16.7 ms @60 Hz），无硬件触发同步 → 只适合做**行为预试/程序演示**；EEG 采集必须用 `task_psychopy.py`（PsychoPy + 并口 TTL）。

## PsychoPy 版怎么跑
```bash
pip install psychopy
python task_psychopy.py
```
- 运行前把 `USE_TRIGGER = True`，并把 `PARALLEL_ADDRESS` 改成本实验室并口地址。
- 输出 CSV 在 `~/exp1_data/exp1_<sid>_<时间>.csv`，列与浏览器版一致。
- 注：本脚本在云主机上只做了语法检查（py_compile），未在 PsychoPy 运行时实测；首次运行请在实验室电脑上先跑 2 个试次核对时序与触发器。

## 数据列
`sid, report, duration(ms), trial, orientation(deg), side, fix_color, actual_stim_ms, color_key, color_rt, color_acc, orient_key, orient_rt, orient_acc, saw`