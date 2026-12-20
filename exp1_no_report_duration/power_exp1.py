"""Monte-Carlo power analysis for Experiment 1 (linear trend across durations).
主检验：被试内 3 水平（log2 持续时间）线性趋势，斜率 β_post 的单样本 t 检验，α=.05 双侧。
复现预注册 §2.2 表格：python3 power_exp1.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

def power_trend(n, d_per_octave, sd_subj=0.4, nsim=4000, alpha=0.05):
    octs = np.log2(np.array([0.1, 0.5, 2.0])); octs = octs - octs.mean()   # [-1.43, 0, 1.43]
    hits = 0
    for _ in range(nsim):
        slopes = rng.normal(d_per_octave, sd_subj, size=n)
        y = slopes[:, None] * octs[None, :] + rng.normal(0, 0.5, size=(n, 3))
        b = (y * octs).sum(1) / (octs ** 2).sum()
        tval = b.mean() / (b.std(ddof=1) / np.sqrt(n))
        hits += (2 * stats.t.sf(abs(tval), n - 1) < alpha)
    return hits / nsim

if __name__ == "__main__":
    print("Exp1 trend power (sd_subj=0.4, alpha=.05, 2-sided, nsim=4000)")
    print(f"{'n':>4} | " + " | ".join(f"d={d}" for d in [0.15, 0.25, 0.35]))
    for n in [20, 30, 40, 52]:
        print(f"{n:>4} | " + " | ".join(f"{power_trend(n, d):.2f}" for d in [0.15, 0.25, 0.35]))
