#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验一 PsychoPy 实验室版任务（含 TTL 触发接口）
=====================================================
- 2（报告：no-report / report）× 3（持续时间：100 / 500 / 2000 ms）被试内随机区组
- 刺激：4° 偏心 Gabor（0°/45°/90°/135°），2 cpd，对比度 80%，圆形孔径 2.5°
- 掩蔽：图案掩蔽 200 ms
- 颜色 cover task：注视点颜色（蓝/橙）二选一，F / J
- 报告区组：颜色判断后 4AFC 朝向（1-4），0 = 没看见
- 触发器：parallel port（地址在 PARALLEL_ADDRESS 配置），刺激 onset/offset 发送 TTL 脉冲
- 数据：CSV（psychopy.gui / 手动保存），列与浏览器版一致

运行前：pip install psychopy
若没有并口 / TTL，把 USE_TRIGGER = False（默认会自动捕获 ImportError）。
"""
import os, csv, time, random, math
from datetime import datetime

try:
    from psychopy import visual, core, event, gui
    HAVE_PSYCHOPY = True
except Exception as e:  # pragma: no cover
    HAVE_PSYCHOPY = False
    print("psychopy 未安装：", e)

USE_TRIGGER = False          # 有并口时改为 True
PARALLEL_ADDRESS = 0x378     # 并口地址（按实验室设备修改）
TRIG_STIM_ON = 1             # 刺激 onset 触发码
TRIG_STIM_OFF = 2            # 刺激 offset 触发码
TRIG_PROBE = 3               # 颜色探针触发码

DURATIONS = [0.100, 0.500, 2.000]
ORIENTS = [0, 45, 90, 135]
FIX_S = 0.600
MASK_S = 0.200
COLOR_MAX_S = 1.500
ORIENT_MAX_S = 2.000
ITI_RANGE = (0.500, 0.800)
ECC_DEG = 4.0
GABOR_SIZE_DEG = 2.5
SF_CPD = 2.0
CONTRAST = 0.8


def send_trig(code):
    if not USE_TRIGGER:
        return
    try:
        from psychopy import parallel
        port = parallel.ParallelPort(address=PARALLEL_ADDRESS)
        port.setData(code)
        core.wait(0.005)
        port.setData(0)
    except Exception as e:
        print("trigger failed:", e)


def make_gabor(win, ori):
    g = visual.GratingStim(win, tex="sin", mask="circle", units="deg",
                           size=GABOR_SIZE_DEG, sf=SF_CPD, contrast=CONTRAST,
                           ori=ori, pos=(ECC_DEG, 0), color=(1, 1, 1), colorSpace="rgb")
    return g


def make_mask(win):
    return visual.NoiseStim(win, units="deg", size=GABOR_SIZE_DEG, mask="circle",
                            pos=(ECC_DEG, 0), noiseType="binary", noiseFreq=0.15,
                            contrast=1.0, opacity=1.0)


def ask(sid):
    dlg = gui.Dlg(title="实验一：无报告 × 刺激持续时间")
    dlg.addField("被试编号:", sid)
    dlg.addField("区组模式 (all/noreport/report):", "all")
    dlg.addField("每条件试次数:", "40")
    dlg.addField("输出目录:", os.path.expanduser("~/exp1_data"))
    d = dlg.show()
    if not dlg.OK:
        core.quit()
    return d[0], d[1], int(d[2]), d[3]


def run_block(win, sid, report, duration, trials, out_writer, trigger_list):
    instr = ("只判断注视点颜色（F=蓝, J=橙）；光栅朝向不需要任何报告。"
             if not report else
             "先判断注视点颜色（F=蓝, J=橙），再报告光栅朝向：1=0° 2=45° 3=90° 4=135°，没看见按 0。")
    msg = visual.TextStim(win, text=instr + "\n\n按 空格 开始", height=0.5, wrapWidth=18,
                          color="white", font="Microsoft YaHei")
    msg.draw(); win.flip()
    event.waitKeys(keyList=["space"])
    for ti, ori in enumerate(trials):
        side = random.choice([-1, 1])
        fix_color = random.choice(["blue", "orange"])
        rgb = {"blue": (-0.6, -0.2, 1.0), "orange": (1.0, 0.45, -0.4)}[fix_color]
        gabor = make_gabor(win, ori)
        gabor.pos = (side * ECC_DEG, 0)
        mask = make_mask(win)
        mask.pos = (side * ECC_DEG, 0)
        fix = visual.Circle(win, radius=0.12, pos=(0, 0), fillColor=rgb, lineColor=(0, 0, 0))

        # 1) 注视点
        fix.draw(); win.flip(); core.wait(FIX_S)

        # 2) 刺激
        trigger_list.append(("stim_on", ti, core.getTime()))
        send_trig(TRIG_STIM_ON)
        t_on = core.getTime()
        fix.draw(); gabor.draw(); win.flip()
        core.wait(duration)
        t_off = core.getTime()
        send_trig(TRIG_STIM_OFF)
        trigger_list.append(("stim_off", ti, core.getTime()))

        # 3) 掩蔽
        fix.draw(); mask.draw(); win.flip(); core.wait(MASK_S)

        # 4) 颜色探针
        probe = visual.TextStim(win, text="注视点是什么颜色？  F=蓝   J=橙", height=0.6,
                                color="white", font="Microsoft YaHei")
        probe.draw(); win.flip()
        send_trig(TRIG_PROBE)
        t_p0 = core.getTime()
        keys = event.waitKeys(maxWait=COLOR_MAX_S, keyList=["f", "j"], timeStamped=True)
        if keys:
            k, t_k = keys[0]; color_key = k; color_rt = t_k - t_p0
        else:
            color_key, color_rt = None, None
        color_acc = int(color_key is not None and ((color_key == "f") == (fix_color == "blue")))

        # 5) 朝向探针
        orient_key = orient_rt = orient_acc = saw = None
        if report:
            probe.text = "光栅朝向？ 1=0° 2=45° 3=90° 4=135°  0=没看见"
            probe.draw(); win.flip()
            t_o0 = core.getTime()
            keys = event.waitKeys(maxWait=ORIENT_MAX_S, keyList=["0", "1", "2", "3", "4"], timeStamped=True)
            if keys:
                k, t_k = keys[0]; orient_key = k; orient_rt = t_k - t_o0
            else:
                orient_key = None; orient_rt = None
            saw = int(orient_key is not None and orient_key != "0")
            mapping = {"1": 0, "2": 45, "3": 90, "4": 135}
            orient_acc = int(saw and mapping.get(orient_key) == ori)

        # 6) ITI
        win.flip()
        core.wait(random.uniform(*ITI_RANGE))

        row = dict(sid=sid, report=int(report), duration=int(duration * 1000), trial=ti,
                   orientation=ori, side=side, fix_color=fix_color,
                   actual_stim_ms=round((t_off - t_on) * 1000, 1),
                   color_key=color_key, color_rt=color_rt, color_acc=color_acc,
                   orient_key=orient_key, orient_rt=orient_rt, orient_acc=orient_acc, saw=saw)
        out_writer.writerow(row)
    msg.text = "区组结束，休息一下\n\n按 空格 继续"
    msg.draw(); win.flip()
    event.waitKeys(keyList=["space"])


def main():
    if not HAVE_PSYCHOPY:
        raise SystemExit("请先安装 psychopy：pip install psychopy")
    sid, mode, tpc, outdir = ask("S01")
    os.makedirs(outdir, exist_ok=True)
    win = visual.Window(size=(1280, 800), fullscr=True, color=(0.5, 0.5, 0.5),
                        units="deg", checkTiming=True, allowGUI=False)
    blocks = []
    for report in [False, True]:
        for D in DURATIONS:
            if mode == "noreport" and report: continue
            if mode == "report" and not report: continue
            blocks.append((report, D))
    random.shuffle(blocks)

    outpath = os.path.join(outdir, f"exp1_{sid}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv")
    f = open(outpath, "w", newline="", encoding="utf-8")
    cols = ["sid", "report", "duration", "trial", "orientation", "side", "fix_color",
            "actual_stim_ms", "color_key", "color_rt", "color_acc",
            "orient_key", "orient_rt", "orient_acc", "saw"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    triggers = []
    for bi, (report, D) in enumerate(blocks):
        reps = int(math.ceil(tpc / len(ORIENTS)))
        trials = (ORIENTS * reps)[:tpc]
        random.shuffle(trials)
        run_block(win, sid, report, D, trials, w, triggers)
    f.close()
    win.close(); core.quit()
    print("saved:", outpath)


if __name__ == "__main__":
    main()