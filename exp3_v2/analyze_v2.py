"""Analysis for Experiment 3 v2: equivalence (TOST), structural dissociation, prediction, classification, controls.
Run after v2_run.py:  python3 analyze_v2.py
"""
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, r2_score

IND = ['pci', 'causal_density', 'spread', 'ignition_hill', 'ignition_threshold',
       'settling_steps', 'state_transition_rate', 'metacog_auroc2']
CONDS = ['A_FULL', 'B_FF_DISTILL', 'FF_WIDE_DISTILL', 'A_FULL_SMALL', 'NO_BROADCAST',
         'NO_RECUR', 'FF_ONLY', 'SHUFFLED_FULL', 'UNTRAINED_FULL', 'UNTRAINED_FF']
COLORS = {'A_FULL': '#1f77b4', 'B_FF_DISTILL': '#d62728', 'FF_WIDE_DISTILL': '#ff9896',
          'A_FULL_SMALL': '#17becf', 'NO_BROADCAST': '#2ca02c', 'NO_RECUR': '#ff7f0e',
          'FF_ONLY': '#d62728', 'SHUFFLED_FULL': '#9467bd', 'UNTRAINED_FULL': '#8c564b', 'UNTRAINED_FF': '#7f7f7f'}

df = pd.read_json('results/v2_results.jsonl', lines=True)
df = df[df['condition'].isin(CONDS)]
pairs = json.load(open('results/v2_pairs.json')) if __import__('os').path.exists('results/v2_pairs.json') else {}
out = {}

def get(c, col):
    return df[df.condition == c].sort_values('seed')[col].values

def tost_paired(a, b, bound=0.01):
    d = np.asarray(a) - np.asarray(b)
    n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    t1 = (m + bound) / se; p1 = 1 - stats.t.cdf(t1, n - 1)
    t2 = (bound - m) / se; p2 = 1 - stats.t.cdf(t2, n - 1)
    ci90 = (m - stats.t.ppf(0.95, n - 1) * se, m + stats.t.ppf(0.95, n - 1) * se)
    return dict(mean_diff=float(m), sd_diff=float(sd), ci90=[float(ci90[0]), float(ci90[1])],
                t_low=float(t1), t_high=float(t2), p_tost=float(max(p1, p2)), n=int(n))

print('=' * 70)
print('P1: Behavior equivalence  A_FULL vs B_FF_DISTILL  (TOST bound = +-0.01)')
a, b = get('A_FULL', 'acc'), get('B_FF_DISTILL', 'acc')
tost = tost_paired(a, b, 0.01)
tost['mean_A'] = float(a.mean()); tost['mean_B'] = float(b.mean())
tost['ttest_p'] = float(stats.ttest_rel(a, b).pvalue)
tost['cohen_dz'] = float((a - b).mean() / (a - b).std(ddof=1))
out['P1_tost_A_vs_B'] = tost
print('  acc A: %.4f±%.4f | B: %.4f±%.4f | diff=%.4f, 90%%CI=[%.4f, %.4f], p_TOST=%.4g' %
      (a.mean(), a.std(), b.mean(), b.std(), tost['mean_diff'], tost['ci90'][0], tost['ci90'][1], tost['p_tost']))
print('  paired t p=%.4g, dz=%.2f' % (tost['ttest_p'], tost['cohen_dz']))

# A vs FF_WIDE_DISTILL (param-matched)
a, bw = get('A_FULL', 'acc'), get('FF_WIDE_DISTILL', 'acc')
out['P1_extra_A_vs_BWIDE'] = tost_paired(a, bw, 0.01)
print('  A vs FF_WIDE_DISTILL: diff=%.4f, 90%%CI=[%.4f, %.4f], p_TOST=%.4g' % (
    out['P1_extra_A_vs_BWIDE']['mean_diff'], *out['P1_extra_A_vs_BWIDE']['ci90'], out['P1_extra_A_vs_BWIDE']['p_tost']))
# agreement
if pairs:
    ag = [v.get('agree_A_B', np.nan) for v in pairs.values()]
    agw = [v.get('agree_A_BWIDE', np.nan) for v in pairs.values()]
    out['agreement_A_B'] = float(np.nanmean(ag)); out['agreement_A_BWIDE'] = float(np.nanmean(agw))
    print('  argmax agreement A-B: %.4f | A-BWIDE: %.4f' % (out['agreement_A_B'], out['agreement_A_BWIDE']))

# generalization TOST per sigma
print('  Generalization (acc at noise sigma), A vs B:')
out['P1_sigma'] = {}
for s in ['0.50', '0.65', '0.80', '1.00']:
    c = f'acc_sigma_{s}'
    r = tost_paired(get('A_FULL', c), get('B_FF_DISTILL', c), 0.01)
    r['mean_A'] = float(get('A_FULL', c).mean()); r['mean_B'] = float(get('B_FF_DISTILL', c).mean())
    out['P1_sigma'][s] = r
    print('    sigma=%s: A=%.3f B=%.3f diff=%.4f p_TOST=%.4g' % (s, r['mean_A'], r['mean_B'], r['mean_diff'], r['p_tost']))

print('=' * 70)
print('P2: Structure/dynamics  A_FULL vs B_FF_DISTILL (paired, Holm over 8 indicators)')
rows = []; pvals = []
for ind in IND:
    x, y = get('A_FULL', ind), get('B_FF_DISTILL', ind)
    d = x - y
    se = d.std(ddof=1) / np.sqrt(len(d))
    t, p = stats.ttest_rel(x, y)
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.inf
    rows.append(dict(indicator=ind, A_mean=x.mean(), A_sd=x.std(), B_mean=y.mean(), B_sd=y.std(),
                     diff=d.mean(), dz=dz, t=t, p=p))
    pvals.append(p)
rows = pd.DataFrame(rows)
# Holm
order = np.argsort(pvals); m = len(pvals); holm = np.empty(m)
for rank, idx in enumerate(order):
    holm[idx] = min(1.0, max((m - rank) * pvals[idx], holm[order[rank - 1]]) if rank > 0 else (m - rank) * pvals[idx])
rows['p_holm'] = holm
print(rows.round(4).to_string(index=False))
out['P2'] = rows.to_dict(orient='records')

print('=' * 70)
print('P3: Can indicators predict behavior across architectures?')
sp = {}
for ind in IND:
    sub = df.dropna(subset=[ind, 'acc'])
    rho, p = stats.spearmanr(sub.acc, sub[ind])
    sp[ind] = dict(rho=float(rho), p=float(p))
out['P3_spearman'] = sp
for k, v in sp.items():
    print('  Spearman acc ~ %-22s rho=%+.2f p=%.3g' % (k, v['rho'], v['p']))

X = df[IND].values; y = df['acc'].values; groups = df['condition'].values
# LOCO-CV (leave one condition out)
pred = np.full(len(df), np.nan)
for tr, te in LeaveOneGroupOut().split(X, y, groups):
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    pipe.fit(X[tr], y[tr]); pred[te] = pipe.predict(X[te])
loco_r2 = r2_score(y, pred); loco_mae = np.mean(np.abs(y - pred))
out['P3_loco_r2'] = float(loco_r2); out['P3_loco_mae'] = float(loco_mae)
print('  LOCO-CV (10 conditions): out-of-fold R2 = %.3f, MAE = %.3f' % (loco_r2, loco_mae))
# seed-level CV (leave one seed out)
pred2 = np.full(len(df), np.nan)
for tr, te in LeaveOneGroupOut().split(X, y, df['seed'].values):
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)); pipe.fit(X[tr], y[tr]); pred2[te] = pipe.predict(X[te])
out['P3_seedcv_r2'] = float(r2_score(y, pred2))
print('  leave-one-seed-out CV (in-distribution): R2 = %.3f' % out['P3_seedcv_r2'])
# also within trained conditions only (accuracy 0.84-0.89): does indicator predict tiny variations?
tr_mask = df.condition.isin(['A_FULL', 'NO_BROADCAST', 'NO_RECUR', 'FF_ONLY', 'B_FF_DISTILL', 'FF_WIDE_DISTILL', 'A_FULL_SMALL'])
sp_trained = {}
for ind in IND:
    rho, p = stats.spearmanr(df.loc[tr_mask, 'acc'], df.loc[tr_mask, ind])
    sp_trained[ind] = dict(rho=float(rho), p=float(p))
out['P3_spearman_trained_only'] = sp_trained
print('  Trained-only models (n=%d): ' % tr_mask.sum() + ', '.join('%s %+.2f' % (k, v['rho']) for k, v in sp_trained.items()))

print('=' * 70)
print('P4: Can indicators identify architecture class? (not consciousness!)')
def classify(df, c1, c2, feats):
    sub = df[df.condition.isin([c1, c2])].copy()
    Xc = sub[feats].values; yc = (sub.condition == c1).astype(int).values
    preds = np.zeros(len(sub)); probs = np.zeros(len(sub))
    loo = LeaveOneOut()
    ok = True
    for tr, te in loo.split(Xc):
        if len(np.unique(yc[tr])) < 2: ok = False; break
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        pipe.fit(Xc[tr], yc[tr]); preds[te] = pipe.predict(Xc[te]); probs[te] = pipe.predict_proba(Xc[te])[:, 1]
    if not ok: return None
    return dict(bal_acc=float(balanced_accuracy_score(yc, preds)), auc=float(roc_auc_score(yc, probs)), n=len(sub))

p4 = {}
for c1, c2 in [('A_FULL', 'B_FF_DISTILL'), ('A_FULL', 'FF_WIDE_DISTILL'), ('A_FULL', 'NO_BROADCAST'),
               ('A_FULL', 'UNTRAINED_FULL'), ('B_FF_DISTILL', 'FF_ONLY')]:
    r_ind = classify(df, c1, c2, IND)
    r_acc = classify(df, c1, c2, ['acc'])
    p4[f'{c1}_vs_{c2}'] = dict(indicators=r_ind, acc_only=r_acc)
    print('  %s vs %s: indicators -> bal_acc=%.2f AUC=%.2f | acc-only -> bal_acc=%.2f AUC=%.2f' % (
        c1, c2, r_ind['bal_acc'], r_ind['auc'], r_acc['bal_acc'], r_acc['auc']))
out['P4'] = p4

print('=' * 70)
print('P5: Independent effect after controlling accuracy, params, training steps')
# (a) A_FULL vs FF_WIDE_DISTILL: params matched (1900 vs 1894), acc equivalent, same steps
def logit_auc(sub, feats):
    Xc = sub[feats].values; yc = (sub.condition == 'A_FULL').astype(int).values
    probs = np.zeros(len(sub))
    for tr, te in LeaveOneOut().split(Xc):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        pipe.fit(Xc[tr], yc[tr]); probs[te] = pipe.predict_proba(Xc[te])[:, 1]
    return float(roc_auc_score(yc, probs)), float(((probs > 0.5).astype(int) == yc).mean())

sub = df[df.condition.isin(['A_FULL', 'FF_WIDE_DISTILL'])].copy()
sub['log_params'] = np.log(sub.n_params)
r_ctrl = logit_auc(sub, ['acc', 'log_params'])
r_full = logit_auc(sub, ['acc', 'log_params'] + IND)
print('  A vs FF_WIDE (params matched): controls(acc, log params) AUC=%.2f acc=%.2f | +indicators AUC=%.2f acc=%.2f' % (*r_ctrl, *r_full))
out['P5_logistic_A_vs_BWIDE'] = dict(controls=r_ctrl, controls_plus_indicators=r_full)

# (b) OLS on all trained models: each indicator ~ acc + log_params + recurrent + broadcast
import statsmodels.api as sm
trained = df[df.train_steps > 0].copy()
trained['log_params'] = np.log(trained.n_params)
ols_out = {}
for ind in ['pci', 'causal_density', 'spread', 'ignition_hill', 'ignition_threshold', 'metacog_auroc2']:
    Xr = trained[['acc', 'log_params', 'recurrent', 'broadcast']].astype(float)
    Xr = sm.add_constant(Xr)
    res = sm.OLS(trained[ind].astype(float), Xr).fit()
    ols_out[ind] = {k: dict(coef=float(res.params[k]), p=float(res.pvalues[k])) for k in res.params.index}
    ols_out[ind]['R2'] = float(res.rsquared)
    print('  OLS %-18s ~ acc + log_params + rec + bcast (n=%d): R2=%.2f | acc b=%+.2f p=%.2g | rec b=%+.2f p=%.2g | bcast b=%+.2f p=%.2g' % (
        ind, len(trained), res.rsquared, res.params['acc'], res.pvalues['acc'], res.params['recurrent'],
        res.pvalues['recurrent'], res.params['broadcast'], res.pvalues['broadcast']))
out['P5_ols_trained'] = ols_out

json.dump(out, open('results/stats_v2.json', 'w'), indent=1, default=float)

# summary table by condition
tab = df.groupby('condition')[['acc', 'pci', 'causal_density', 'spread', 'ignition_hill', 'ignition_threshold',
                                'settling_steps', 'state_transition_rate', 'metacog_auroc2', 'n_params']].agg(['mean', 'std']).round(3)
tab.to_csv('results/summary_v2.csv')
print('\nsaved results/stats_v2.json, results/summary_v2.csv')

# ---------------- figures ----------------
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# fig 1: equivalence + dissociation
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
d = get('A_FULL', 'acc') - get('B_FF_DISTILL', 'acc')
seeds = get('A_FULL', 'seed') if 'seed' in df.columns else np.arange(len(d))
ax.axhspan(-0.01, 0.01, color='#cfe8cf', alpha=0.6, label='equivalence bounds ±1 pp')
ax.scatter(np.arange(len(d)), d * 100, color='#1f77b4', zorder=3)
ax.axhline(d.mean() * 100, color='k', lw=1.2)
ax.errorbar(len(d) + 0.5, d.mean() * 100, yerr=[[d.mean() * 100 - tost['ci90'][0] * 100], [tost['ci90'][1] * 100 - d.mean() * 100]],
            fmt='o', color='k', capsize=4)
ax.set_xlim(-1, len(d) + 1.5); ax.set_xlabel('seed'); ax.set_ylabel('accuracy difference (A - B), pp')
ax.set_title('A_FULL vs B_FF_DISTILL: TOST p=%.3g' % tost['p_tost'])
ax.legend(fontsize=8, frameon=False)
ax = axes[1]
r2 = rows.set_index('indicator').reindex(IND)
raw = r2['dz'].values.astype(float)
vals = np.clip(np.nan_to_num(raw, nan=0.0), -11, 11)
colors = ['#d62728' if v > 0 else '#1f77b4' for v in vals]
ax.bar(np.arange(len(IND)), vals, color=colors)
for i, v in enumerate(raw):
    lab = ('>1000' if v > 1000 else ('%+.2f' % v))
    ax.text(i, (11.3 if v > 11 else (-11.8 if v < -11 else v + (0.3 if v >= 0 else -0.9))), lab, ha='center', fontsize=7)
ax.set_ylim(-12.5, 13.5)
ax.set_xticks(np.arange(len(IND))); ax.set_xticklabels(IND, rotation=35, ha='right', fontsize=8)
ax.set_ylabel("paired Cohen's dz (A vs B), clipped at +-11")
ax.set_title('structural difference at equivalent behavior')
ax.axhline(0, color='k', lw=0.6)
ax.grid(axis='y', alpha=0.25)
plt.tight_layout(); plt.savefig('figures/fig_v2_1_equivalence_dissociation.png', dpi=180); plt.close()

# fig 2: accuracy vs PCI (all conditions)
fig, ax = plt.subplots(figsize=(7.5, 5))
for c in CONDS:
    g = df[df.condition == c]
    ax.scatter(g.acc, g.pci, s=36, color=COLORS[c], label=c, alpha=0.85)
ax.set_xlabel('task accuracy'); ax.set_ylabel('PCI proxy'); ax.set_title('v2: behavior vs PCI (10 conditions x 10 seeds)')
ax.legend(fontsize=7, frameon=False, ncol=2); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig('figures/fig_v2_2_acc_vs_pci.png', dpi=180); plt.close()

# fig 3: generalization curves
fig, ax = plt.subplots(figsize=(7.2, 4.8))
sig = [0.35, 0.50, 0.65, 0.80, 1.00]
for c in ['A_FULL', 'B_FF_DISTILL', 'FF_WIDE_DISTILL', 'A_FULL_SMALL', 'NO_BROADCAST', 'NO_RECUR', 'FF_ONLY']:
    g = df[df.condition == c]
    ys = [g['acc'] if s == 0.35 else g[f'acc_sigma_{s:.2f}'] for s in sig]
    ys = np.array([np.asarray(v) for v in ys])
    ax.errorbar(sig, ys.mean(1), yerr=ys.std(1) / np.sqrt(ys.shape[1]), marker='o', capsize=3, label=c, color=COLORS[c])
ax.set_xlabel('noise sigma at test'); ax.set_ylabel('accuracy'); ax.set_title('Generalization across noise (mean ± SEM)')
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig('figures/fig_v2_3_generalization.png', dpi=180); plt.close()

# fig 4: LOCO prediction -- structural vs metacog feature sets
STRUCT7 = [c for c in IND if c != 'metacog_auroc2']
def loco_pred(feats):
    Xf = df[feats].values; p = np.full(len(df), np.nan)
    for tr, te in LeaveOneGroupOut().split(Xf, y, groups):
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)); pipe.fit(Xf[tr], y[tr]); p[te] = pipe.predict(Xf[te])
    return p, r2_score(y, p)
p_struct, r2_struct = loco_pred(STRUCT7)
p_meta, r2_meta = loco_pred(['metacog_auroc2'])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]
names = ['all 8\n(incl. metacog)', 'metacog\nonly', 'structural\nonly (7)', 'PCI only']
vals = [loco_r2, r2_meta, r2_struct, float(r2_score(y, np.full(len(y), np.nan)) if False else 0)]
# PCI only
p_pci, r2_pci = loco_pred(['pci'])
vals = [loco_r2, r2_meta, r2_struct, r2_pci]
bars = ax.bar(range(4), vals, color=['#7f7f7f', '#9467bd', '#d62728', '#d62728'])
for i, v in enumerate(vals):
    ax.text(i, v + (0.03 if v >= 0 else -0.09), '%.2f' % v, ha='center', fontsize=9)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel('LOCO-CV R2 (predicting accuracy)'); ax.set_ylim(-1.1, 1.15)
ax.set_title('Cross-architecture behavior prediction by feature set')
ax.grid(axis='y', alpha=0.25)
ax = axes[1]
for c in CONDS:
    m = df.condition.values == c
    ax.scatter(y[m], p_struct[m], s=40, color=COLORS[c], label=c, alpha=0.85)
ax.plot([0.2, 0.9], [0.2, 0.9], 'k--', lw=0.8)
ax.set_xlabel('actual accuracy'); ax.set_ylabel('predicted accuracy (LOCO-CV, structural only)')
ax.set_title('Structural indicators: R2=%.2f' % r2_struct)
ax.legend(fontsize=6.5, frameon=False, ncol=2); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig('figures/fig_v2_4_loco_prediction.png', dpi=180); plt.close()
out['P3_loco_struct_r2'] = float(r2_struct); out['P3_loco_metacog_r2'] = float(r2_meta); out['P3_loco_pci_r2'] = float(r2_pci)
json.dump(out, open('results/stats_v2.json', 'w'), indent=1, default=float)

# fig 5: architecture classification
fig, ax = plt.subplots(figsize=(8, 4))
labels = list(p4.keys())
ind_auc = [p4[k]['indicators']['auc'] for k in labels]
acc_auc = [p4[k]['acc_only']['auc'] for k in labels]
x = np.arange(len(labels)); w = 0.38
ax.bar(x - w / 2, ind_auc, w, label='indicators (8)', color='#d62728')
ax.bar(x + w / 2, acc_auc, w, label='accuracy only', color='#7f7f7f')
ax.axhline(0.5, color='k', ls=':', lw=1)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
ax.set_ylabel('AUC (LOOCV)'); ax.set_ylim(0, 1.05)
ax.set_title('Architecture identification, NOT consciousness recognition')
ax.legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig('figures/fig_v2_5_arch_classification.png', dpi=180); plt.close()
print('figures saved')
