"""Monte-Carlo power analysis for Experiment 2 (paired comparison, violation vs consistent).
主检验：被试内配对 t（dz），α=.05 双侧。复现预注册 §2.2 表格：python3 power_exp2.py
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

def power_paired(n, dz, nsim=4000, alpha=0.05):
    hits = 0
    for _ in range(nsim):
        x = rng.normal(dz, 1.0, size=n)
        t, p = stats.ttest_1samp(x, 0)
        hits += (p < alpha)
    return hits / nsim

if __name__ == "__main__":
    print("Exp2 paired power (alpha=.05, 2-sided, nsim=4000)")
    print(f"{'n':>4} | " + " | ".join(f"dz={d}" for d in [0.4, 0.5, 0.6, 0.7]))
    for n in [24, 30, 34, 40, 44]:
        print(f"{n:>4} | " + " | ".join(f"{power_paired(n, d):.2f}" for d in [0.4, 0.5, 0.6, 0.7]))
