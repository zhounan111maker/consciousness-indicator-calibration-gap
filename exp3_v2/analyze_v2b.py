"""Analysis for the 2x2 (architecture x training history) add-on."""
import json
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

v2 = pd.read_json('results/v2_results.jsonl', lines=True)
v2b = pd.read_json('results/v2b_results.jsonl', lines=True)
df = pd.concat([v2, v2b], ignore_index=True)
IND = ['pci','causal_density','spread','ignition_hill','ignition_threshold','settling_steps','state_transition_rate','metacog_auroc2']
CELLS = {'A_FULL':'rec / CE', 'A_FULL_DISTILL':'rec / distill', 'FF_ONLY':'FF / CE', 'B_FF_DISTILL':'FF / distill (from FULL)', 'FF_SELF_DISTILL':'FF / distill (self)'}
out = {}

print('=== cell means (n=10 each) ===')
for c in CELLS:
    g = df[df.condition == c].sort_values('seed')
    print('%-16s acc=%.4f±%.4f pci=%.3f±%.3f cd=%.4f±%.4f spr=%.3f±%.3f thr=%.2f hill=%.2f meta=%.3f' % (
        c, g.acc.mean(), g.acc.std(), g.pci.mean(), g.pci.std(), g.causal_density.mean(), g.causal_density.std(),
        g.spread.mean(), g.spread.std(), g.ignition_threshold.mean(), g.ignition_hill.mean(), g.metacog_auroc2.mean()))

print('\n=== 2x2 ANOVA: arch (rec vs FF) x training (CE vs distill); n=40 ===')
sub = df[df.condition.isin(['A_FULL','A_FULL_DISTILL','FF_ONLY','B_FF_DISTILL'])].copy()
sub['arch'] = np.where(sub.condition.isin(['A_FULL','A_FULL_DISTILL']), 'rec', 'FF')
sub['train'] = np.where(sub.condition.isin(['A_FULL_DISTILL','B_FF_DISTILL']), 'distill', 'CE')
res2x2 = {}
for y in ['acc'] + IND:
    m = ols(f'{y} ~ C(arch) * C(train)', data=sub).fit()
    a = sm.stats.anova_lm(m, typ=2)
    res2x2[y] = {k: (float(a.loc[k, 'F']), float(a.loc[k, 'PR(>F)'])) for k in ['C(arch)', 'C(train)', 'C(arch):C(train)']}
    print('%-22s arch F=%8.2f p=%.3g | train F=%8.2f p=%.3g | interaction F=%8.2f p=%.3g' % (
        y, a.loc['C(arch)','F'], a.loc['C(arch)','PR(>F)'], a.loc['C(train)','F'], a.loc['C(train)','PR(>F)'],
        a.loc['C(arch):C(train)','F'], a.loc['C(arch):C(train)','PR(>F)']))
out['anova_2x2'] = res2x2

print('\n=== paired within-architecture training effects (10 seeds) ===')
for c1, c2 in [('A_FULL_DISTILL','A_FULL'), ('B_FF_DISTILL','FF_ONLY'), ('A_FULL_DISTILL','B_FF_DISTILL'), ('FF_SELF_DISTILL','FF_ONLY'), ('FF_SELF_DISTILL','B_FF_DISTILL')]:
    print('\n%s vs %s' % (c1, c2))
    for y in ['acc','pci','causal_density','spread','ignition_threshold','ignition_hill','metacog_auroc2']:
        d = df[df.condition == c1].sort_values('seed')[y].values - df[df.condition == c2].sort_values('seed')[y].values
        t, p = stats.ttest_rel(df[df.condition == c1].sort_values('seed')[y].values, df[df.condition == c2].sort_values('seed')[y].values)
        dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
        print('  %-20s %+.4f  dz=%+.2f p=%.3g' % (y, d.mean(), dz, p))

json.dump(out, open('results/stats_v2b.json','w'), indent=1, default=float)

# figure: 2x2 panel
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
cells = ['A_FULL', 'A_FULL_DISTILL', 'B_FF_DISTILL', 'FF_ONLY', 'FF_SELF_DISTILL']
cols = ['#1f77b4', '#17becf', '#d62728', '#ff7f0e', '#8464a0']
for ax, y, ttl in zip(axes, ['acc','pci','ignition_threshold'], ['accuracy','PCI proxy','ignition threshold (Hill k)']):
    means = [df[df.condition == c][y].mean() for c in cells]
    sds = [df[df.condition == c][y].std() for c in cells]
    ax.bar(range(len(cells)), means, yerr=sds, color=cols, capsize=3)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels(['rec/CE','rec/distill','FF/distill\n(from FULL)','FF/CE','FF/distill\n(self)'], fontsize=7)
    ax.set_title(ttl); ax.grid(axis='y', alpha=0.25)
    if y == 'acc': ax.set_ylim(0, 1.0)
plt.tight_layout(); plt.savefig('figures/fig_v2_6_2x2_arch_training.png', dpi=180); plt.close()
print('\nsaved results/stats_v2b.json, figures/fig_v2_6_2x2_arch_training.png')
