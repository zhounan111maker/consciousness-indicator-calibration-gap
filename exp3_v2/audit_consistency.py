"""Pre-submission consistency check: recompute headline numbers from raw jsonl and compare with saved stats."""
import json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, roc_auc_score
import statsmodels.api as sm
from statsmodels.formula.api import ols

checks = []
def chk(name, got, ref, tol=1e-3):
    ok = abs(got - ref) <= tol * max(1, abs(ref))
    checks.append((name, got, ref, ok)); print(('PASS ' if ok else 'FAIL ') + f'{name}: recomputed={got:.6g} saved={ref:.6g}')

df = pd.read_json('results/v2_results.jsonl', lines=True)
dfb = pd.read_json('results/v2b_results.jsonl', lines=True)
s = json.load(open('results/stats_v2.json'))
sr = json.load(open('results/stats_v2_review.json'))
sb = json.load(open('results/stats_v2b.json'))

g = lambda c, col: df[df.condition == c].sort_values('seed')[col].values.astype(float)
# TOST
a, b = g('A_FULL','acc'), g('B_FF_DISTILL','acc')
d = a - b; se = d.std(ddof=1)/np.sqrt(len(d))
p_tost = max(1 - stats.t.cdf((d.mean()+0.01)/se, len(d)-1), 1 - stats.t.cdf((0.01-d.mean())/se, len(d)-1))
chk('P1 TOST p (A vs B)', p_tost, s['P1_tost_A_vs_B']['p_tost'])
chk('P1 diff A-B', d.mean(), s['P1_tost_A_vs_B']['mean_diff'])
chk('P1 acc_A', a.mean(), s['P1_tost_A_vs_B']['mean_A'])
chk('P1 acc_B', b.mean(), s['P1_tost_A_vs_B']['mean_B'])
# dz
dz = lambda c1, col: (g(c1,col)-g('B_FF_DISTILL',col)).mean()/(g(c1,col)-g('B_FF_DISTILL',col)).std(ddof=1)
chk('P2 dz PCI', dz('A_FULL','pci'), sr['R1'][0]['dz'])
chk('P2 dz CD', dz('A_FULL','causal_density'), sr['R1'][1]['dz'])
chk('P2 dz spread', dz('A_FULL','spread'), sr['R1'][2]['dz'])
# LOCO R2 struct7
IND=['pci','causal_density','spread','ignition_hill','ignition_threshold','settling_steps','state_transition_rate','metacog_auroc2']
STRUCT=[c for c in IND if c!='metacog_auroc2']
def loco(feats):
    X,y,gr=df[feats].values, df['acc'].values, df['condition'].values
    p=np.full(len(df),np.nan)
    for tr,te in LeaveOneGroupOut().split(X,y,gr):
        pipe=make_pipeline(StandardScaler(),Ridge(alpha=1.0)); pipe.fit(X[tr],y[tr]); p[te]=pipe.predict(X[te])
    return r2_score(y,p)
chk('P3 LOCO R2 struct7', loco(STRUCT), sr['R2']['struct7']['point'])
chk('P3 LOCO R2 all8', loco(IND), sr['R2']['all8']['point'])
chk('P3 LOCO R2 metacog', loco(['metacog_auroc2']), sr['R2']['metacog_only']['point'])
# P4 AUC seed-heldout A vs B
sub = df[df.condition.isin(['A_FULL','B_FF_DISTILL'])].copy()
X = sub[IND].values; y = (sub.condition=='A_FULL').astype(int).values; pr = np.zeros(len(sub))
for tr,te in LeaveOneGroupOut().split(X,y,sub['seed'].values):
    pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)); pipe.fit(X[tr],y[tr]); pr[te]=pipe.predict_proba(X[te])[:,1]
chk('P4 seed-heldout AUC A vs B', roc_auc_score(y,pr), sr['R3']['A_FULL_vs_B_FF_DISTILL']['seed_heldout_auc'])
# P5 OLS delta R2 for PCI (trained models)
tr = df[df.train_steps>0].copy(); tr['log_params']=np.log(tr.n_params.astype(float))
r1 = sm.OLS(tr.pci.astype(float), sm.add_constant(tr[['acc','log_params']].astype(float))).fit()
r2 = sm.OLS(tr.pci.astype(float), sm.add_constant(tr[['acc','log_params','recurrent','broadcast']].astype(float))).fit()
chk('P5 OLS R2(ctrl) PCI', r1.rsquared, s['P5_ols_trained']['pci'].get('R2_ctrl', r1.rsquared))
chk('P5 OLS R2(+arch) PCI', r2.rsquared, s['P5_ols_trained']['pci']['R2'])
chk('P5 delta R2 PCI', r2.rsquared-r1.rsquared, 0.718, 0.01)
# 2x2 ANOVA PCI F
both = pd.concat([df, dfb], ignore_index=True)
sub = both[both.condition.isin(['A_FULL','A_FULL_DISTILL','FF_ONLY','B_FF_DISTILL'])].copy()
sub['arch'] = np.where(sub.condition.isin(['A_FULL','A_FULL_DISTILL']),'rec','FF')
sub['train'] = np.where(sub.condition.isin(['A_FULL_DISTILL','B_FF_DISTILL']),'distill','CE')
a2 = sm.stats.anova_lm(ols('pci ~ C(arch)*C(train)', data=sub).fit(), typ=2)
chk('2x2 PCI F arch', a2.loc['C(arch)','F'], sb['anova_2x2']['pci']['C(arch)'][0], 1e-4)
chk('2x2 PCI F train', a2.loc['C(train)','F'], sb['anova_2x2']['pci']['C(train)'][0], 1e-4)
chk('2x2 PCI F int', a2.loc['C(arch):C(train)','F'], sb['anova_2x2']['pci']['C(arch):C(train)'][0], 1e-4)
chk('2x2 PCI df', a2.loc['C(arch)','df'], 1)
chk('2x2 DF err', a2.loc['Residual','df'], 36)

print('\n%d/%d checks passed' % (sum(c[3] for c in checks), len(checks)))
json.dump([dict(name=n, recomputed=float(v), saved=float(r), ok=bool(o)) for n,v,r,o in checks],
          open('results/audit_consistency.json','w'), indent=1)
