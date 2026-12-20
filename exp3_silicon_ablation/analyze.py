"""Analysis of Experiment 3: behavior vs theory-proxy indicators across ablations.
Run after exp3_run.py:  python3 analyze.py
Outputs: results/summary_table.md, results/stats.json, figures/fig1..fig3.png
"""
import json, itertools
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONDS = ['FULL', 'NO_BROADCAST', 'NO_RECUR', 'FF_ONLY', 'SHUFFLED_FULL', 'UNTRAINED_FULL', 'UNTRAINED_FF']
TRAINED = ['FULL', 'NO_BROADCAST', 'NO_RECUR', 'FF_ONLY']
LABEL = {'FULL': 'FULL (rec+bcast)', 'NO_BROADCAST': 'NO_BROADCAST (rec)', 'NO_RECUR': 'NO_RECUR (bcast)',
         'FF_ONLY': 'FF_ONLY', 'SHUFFLED_FULL': 'SHUFFLED_FULL', 'UNTRAINED_FULL': 'UNTRAINED_FULL', 'UNTRAINED_FF': 'UNTRAINED_FF'}
COLORS = {'FULL': '#1f77b4', 'NO_BROADCAST': '#2ca02c', 'NO_RECUR': '#ff7f0e', 'FF_ONLY': '#d62728',
          'SHUFFLED_FULL': '#9467bd', 'UNTRAINED_FULL': '#8c564b', 'UNTRAINED_FF': '#7f7f7f'}
IND = ['pci', 'causal_density', 'spread', 'ignition_hill', 'metacog_auroc2']

def d(a, b):
    return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))

df = pd.read_json('results/exp3_results.jsonl', lines=True)
df = df[df['condition'].isin(CONDS)]

# ---------- 1. summary table ----------
rows = []
for c in CONDS:
    g = df[df.condition == c]
    r = {'condition': c, 'n': len(g),
         'acc_mean': g.acc.mean(), 'acc_sd': g.acc.std(),
         'acc_visual_only': g.acc_visual_only.mean(), 'acc_tactile_only': g.acc_tactile_only.mean(),
         'pci_mean': g.pci.mean(), 'pci_sd': g.pci.std(),
         'cd_mean': g.causal_density.mean(), 'cd_sd': g.causal_density.std(),
         'spread_mean': g.spread.mean(), 'spread_sd': g.spread.std(),
         'hill_mean': g.ignition_hill.mean(), 'hill_sd': g.ignition_hill.std(),
         'meta_mean': g.metacog_auroc2.mean(), 'meta_sd': g.metacog_auroc2.std()}
    rows.append(r)
summary = pd.DataFrame(rows).set_index('condition').loc[CONDS]

def fmt_table(s):
    out = ["| condition | n | acc | acc(visual only) | PCI | causal density | spread | ignition Hill n | metacog AUROC2 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c, r in s.iterrows():
        out.append(f"| {c} | {int(r.n)} | {r.acc_mean:.3f}±{r.acc_sd:.3f} | {r.acc_visual_only:.3f} | {r.pci_mean:.3f}±{r.pci_sd:.3f} | {r.cd_mean:.3f}±{r.cd_sd:.3f} | {r.spread_mean:.3f}±{r.spread_sd:.3f} | {r.hill_mean:.2f}±{r.hill_sd:.2f} | {r.meta_mean:.3f}±{r.meta_sd:.3f} |")
    return "\n".join(out)

open('results/summary_table.md', 'w').write(fmt_table(summary) + "\n")
print(fmt_table(summary))

st = {}
# ---------- 2. behavior: are the 4 trained architectures matched? ----------
groups = [df[df.condition == c].acc.values for c in TRAINED]
F, p = stats.f_oneway(*groups)
st['acc_anova_trained'] = dict(F=float(F), p=float(p))
st['acc_range_trained'] = [float(df[df.condition == c].acc.mean()) for c in TRAINED]
a, b = df[df.condition == 'FULL'].acc.values, df[df.condition == 'FF_ONLY'].acc.values
t, pt = stats.ttest_ind(a, b, equal_var=False)
st['acc_full_vs_ff'] = dict(t=float(t), p=float(pt), cohen_d=d(a, b), diff_mean=float(a.mean() - b.mean()))
print("\nBehavior matched across trained architectures: ANOVA F=%.2f p=%.3f | FULL vs FF_ONLY: diff=%.3f d=%.2f p=%.3f"
      % (F, p, a.mean() - b.mean(), d(a, b), pt))

# ---------- 3. indicators: differences across trained conditions ----------
for ind in IND:
    gs = [df[df.condition == c][ind].dropna().values for c in TRAINED]
    F, p = stats.f_oneway(*gs)
    a, b = df[df.condition == 'FULL'][ind].dropna().values, df[df.condition == 'FF_ONLY'][ind].dropna().values
    st[f'ind_{ind}'] = dict(anova_F=float(F), anova_p=float(p), d_full_vs_ff=d(a, b),
                            means={c: float(df[df.condition == c][ind].mean()) for c in TRAINED})
    print(f"{ind:15s} ANOVA F={F:6.2f} p={p:.2e} | FULL vs FF d={d(a,b):+.2f}")

# ---------- 4. correlation across all models: does any indicator track accuracy? ----------
st['spearman_acc_vs_ind'] = {}
for ind in IND:
    sub = df.dropna(subset=[ind, 'acc'])
    rho, p = stats.spearmanr(sub.acc, sub[ind])
    st['spearman_acc_vs_ind'][ind] = dict(rho=float(rho), p=float(p), n=int(len(sub)))
    print(f"Spearman acc ~ {ind:15s}: rho={rho:+.2f} p={p:.3g}")

# ---------- 5. structural composite & 2x2 dissociation ----------
z = lambda x: (x - x.mean()) / x.std()
df['struct_composite'] = np.nanmean(np.vstack([z(df.pci), z(df.causal_density), z(df.spread)]), axis=0)
st['quadrants'] = {}
for c in CONDS:
    g = df[df.condition == c]
    hi_acc = (g.acc > 0.5).mean(); hi_struct = (g.struct_composite > 0).mean()
    st['quadrants'][c] = dict(p_hi_acc=float(hi_acc), p_hi_struct=float(hi_struct))
# correlation of composite with acc
rho, p = stats.spearmanr(df.acc, df.struct_composite)
st['spearman_acc_vs_composite'] = dict(rho=float(rho), p=float(p))

# ---------- 6. figures ----------
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, ind in zip(axes, IND):
    for c in CONDS:
        g = df[df.condition == c]
        ax.scatter(g.acc, g[ind], s=26, color=COLORS[c], alpha=0.8, label=LABEL[c])
    ax.set_xlabel('task accuracy')
    ax.set_ylabel({'pci': 'PCI proxy', 'causal_density': 'causal density', 'spread': 'perturbation spread',
                   'ignition_hill': 'ignition Hill n', 'metacog_auroc2': 'metacog AUROC2'}[ind])
    rho, _ = stats.spearmanr(df.acc, df[ind])
    ax.set_title(f'{ind}  (rho={rho:+.2f})')
    ax.grid(alpha=0.25)
axes[0].legend(fontsize=7, loc='center left', frameon=False)
plt.tight_layout(); plt.savefig('figures/fig1_accuracy_vs_indicators.png', dpi=180); plt.close()

# fig2: bars normalized per indicator
fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, ind in zip(axes, IND):
    means = [df[df.condition == c][ind].mean() for c in CONDS]
    sds = [df[df.condition == c][ind].std() for c in CONDS]
    ax.bar(range(len(CONDS)), means, yerr=sds, color=[COLORS[c] for c in CONDS], capsize=3)
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels(CONDS, rotation=40, ha='right', fontsize=8)
    ax.set_title(ind); ax.grid(alpha=0.25, axis='y')
plt.tight_layout(); plt.savefig('figures/fig2_condition_bars.png', dpi=180); plt.close()

# fig3: dissociation map (accuracy vs structural composite)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
for c in CONDS:
    g = df[df.condition == c]
    ax.scatter(g.acc, g.struct_composite, s=30, color=COLORS[c], alpha=0.85, label=LABEL[c])
ax.axhline(0, color='k', lw=0.8, ls='--'); ax.axvline(0.5, color='k', lw=0.8, ls='--')
ax.set_xlabel('task accuracy'); ax.set_ylabel('structural composite (z of PCI, causal density, spread)')
ax.set_title('Behavior vs structure: the 2x2 dissociation')
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig('figures/fig3_dissociation_quadrants.png', dpi=180); plt.close()

json.dump(st, open('results/stats.json', 'w'), indent=2, default=float)
print("\nsaved results/summary_table.md, results/stats.json, figures/*.png")
