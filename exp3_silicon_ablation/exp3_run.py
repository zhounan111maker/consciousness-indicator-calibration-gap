"""Run Experiment 3: 7 conditions x N seeds, save per-model metrics to results/exp3_results.jsonl"""
import json, os, sys, time, torch
from exp3_lib import *

torch.set_num_threads(2)
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = 'results/exp3_results.jsonl'
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r['condition'], r['seed']))

xt, yt = make_data(2000, seed=999)
CONDS = [
    ('FULL',            lambda s: train_model(True,  True,  seed=s)),
    ('NO_BROADCAST',    lambda s: train_model(True,  False, seed=s)),
    ('NO_RECUR',        lambda s: train_model(False, True,  seed=s)),
    ('FF_ONLY',         lambda s: train_model(False, False, seed=s)),
    ('UNTRAINED_FULL',  lambda s: untrained_model(True,  True,  seed=s)),
    ('UNTRAINED_FF',    lambda s: untrained_model(False, False, seed=s)),
    ('SHUFFLED_FULL',   lambda s: train_model(True,  True,  seed=s, shuffle_labels=True)),
]
t0 = time.time()
for name, fn in CONDS:
    for s in range(N_SEEDS):
        if (name, s) in done: continue
        m = fn(s)
        r = evaluate(m, xt, yt, seed=s)
        r.update(condition=name, seed=s, n_params=sum(p.numel() for p in m.parameters()))
        with open(OUT, 'a') as f: f.write(json.dumps(r) + '\n')
        print(f"{name:16s} seed={s} acc={r['acc']:.3f} pci={r['pci']:.3f} cd={r['causal_density']:.3f} spread={r['spread']:.3f} hill={r['ignition_hill']:.2f} meta={r['metacog_auroc2']:.3f} [{time.time()-t0:.0f}s]", flush=True)
print("DONE", time.time()-t0)
