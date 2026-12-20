"""Review-response analyses for v2:
  R1: P2 verification (paired unit = seed, sign consistency, Wilcoxon, bootstrap CI of dz)
  R2: P3 LOCO-CV R2 with cluster bootstrap over seeds (struct-only, all-8, metacog-only, pci-only)
  R3: P4 architecture classification under leave-one-seed-out (seed-held-out) CV vs LOOCV
"""
import json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, roc_auc_score, balanced_accuracy_score

rng = np.random.default_rng(7)
df = pd.read_json('results/v2_results.jsonl', lines=True)
IND = ['pci','causal_density','spread','ignition_hill','ignition_threshold','settling_steps','state_transition_rate','metacog_auroc2']
STRUCT = [c for c in IND if c != 'metacog_auroc2']
out = {}

def arr(c, col):
    return df[df.condition == c].sort_values('seed')[col].values.astype(float)

print('='*72); print('R1  P2 verification: paired unit = seed (n=10)')
rows=[]
for ind in IND:
    a, b = arr('A_FULL', ind), arr('B_FF_DISTILL', ind)
    d = a - b
    dz = d.mean()/d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    try:
        w = stats.wilcoxon(a, b).pvalue
    except Exception:
        w = np.nan
    sign = int((d > 0).sum())
    # bootstrap 95% CI of dz over seeds
    dzs = []
    for _ in range(4000):
        idx = rng.integers(0, len(d), len(d))
        dd = d[idx]
        s = dd.std(ddof=1)
        dzs.append(dd.mean()/s if s > 0 else np.nan)
    lo, hi = np.nanpercentile(dzs, [2.5, 97.5])
    rows.append(dict(indicator=ind, A=a.mean(), B=b.mean(), dz=dz, dz_lo=lo, dz_hi=hi, sign_consistent=sign, wilcoxon_p=w, t_p=stats.ttest_rel(a,b).pvalue))
r1 = pd.DataFrame(rows)
print(r1.round(4).to_string(index=False))
out['R1'] = r1.to_dict(orient='records')

print('='*72); print('R2  P3: LOCO-CV R2 with cluster bootstrap over seeds (B=1000)')
def loco_r2(sub, feats):
    X, y, g = sub[feats].values, sub['acc'].values, sub['condition'].values
    p = np.full(len(sub), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)); pipe.fit(X[tr], y[tr]); p[te] = pipe.predict(X[te])
    return r2_score(y, p)

seed_ids = np.sort(df.seed.unique())
sub0 = df[['acc'] + IND + ['condition', 'seed']].copy()
res = {}
for name, feats in [('all8', IND), ('struct7', STRUCT), ('metacog_only', ['metacog_auroc2']), ('pci_only', ['pci'])]:
    point = loco_r2(sub0, feats)
    boots = []
    for _ in range(1000):
        pick = rng.choice(seed_ids, size=len(seed_ids), replace=True)
        parts = []
        for k, s in enumerate(pick):
            part = sub0[sub0.seed == s].copy(); part['seed_b'] = k; parts.append(part)
        bs = pd.concat(parts)
        # rename condition group to be unique per bootstrap draw so LOCO treats each (condition, seed_b) draw
        # simpler: keep condition groups (models with duplicated seeds pooled)
        bs['acc_x'] = bs['acc']
        p = np.full(len(bs), np.nan)
        X, y, g = bs[feats].values, bs['acc'].values, bs['condition'].values
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)); pipe.fit(X[tr], y[tr]); p[te] = pipe.predict(X[te])
        boots.append(r2_score(y, p))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    res[name] = dict(point=float(point), lo=float(lo), hi=float(hi), boot_mean=float(np.mean(boots)), boot_sd=float(np.std(boots)))
    print('  %-12s R2=%+.3f  boot 95%%CI [%+.3f, %+.3f]  (sd %.3f)' % (name, point, lo, hi, np.std(boots)))
out['R2'] = res

print('='*72); print('R3  P4: architecture classification — LOOCV vs seed-held-out CV')
def clf_cv(sub, feats, group):
    X, y = sub[feats].values, (sub['condition'] == sub['condition'].iloc[0]).astype(int).values
    # ensure label 1 = first condition (sorted alphabetically issue avoided by using explicit classes)
    y = (sub['condition'].values == sorted(sub['condition'].unique())[0]).astype(int)
    preds = np.zeros(len(sub)); probs = np.zeros(len(sub))
    if group is None:
        splits = LeaveOneOut().split(X)
    else:
        splits = LeaveOneGroupOut().split(X, y, sub[group].values)
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2: continue
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        pipe.fit(X[tr], y[tr]); preds[te] = pipe.predict(X[te]); probs[te] = pipe.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, probs), balanced_accuracy_score(y, preds)

for c1, c2 in [('A_FULL','B_FF_DISTILL'), ('A_FULL','FF_WIDE_DISTILL'), ('A_FULL','NO_BROADCAST'), ('B_FF_DISTILL','FF_ONLY')]:
    sub = df[df.condition.isin([c1, c2])].copy()
    a_loo, b_loo = clf_cv(sub, IND, None)
    a_seed, b_seed = clf_cv(sub, IND, 'seed')
    print('  %s vs %s: LOOCV AUC=%.3f bal_acc=%.2f | seed-held-out AUC=%.3f bal_acc=%.2f' % (c1, c2, a_loo, b_loo, a_seed, b_seed))
    out.setdefault('R3', {})[f'{c1}_vs_{c2}'] = dict(loocv_auc=float(a_loo), loocv_balacc=float(b_loo), seed_heldout_auc=float(a_seed), seed_heldout_balacc=float(b_seed))

json.dump(out, open('results/stats_v2_review.json','w'), indent=1, default=float)
print('saved results/stats_v2_review.json')
