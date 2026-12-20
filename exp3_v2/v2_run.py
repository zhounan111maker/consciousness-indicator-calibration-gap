"""Experiment 3 v2 runner: 10 conditions x N seeds, with distillation + param-matched controls.
Outputs results/v2_results.jsonl (one line per model) and results/v2_pairs.json (agreement).
"""
import json, os, sys, time
import torch
from v2_lib import *

torch.set_num_threads(2)
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = 'results/v2_results.jsonl'
PAIRS = 'results/v2_pairs.json'
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r['condition'], r['seed']))

xt, yt = make_data(2000, seed=TEST_SEED)
pairs = json.load(open(PAIRS)) if os.path.exists(PAIRS) else {}
t0 = time.time()

def add_record(name, seed, model, steps, distill_flag, recurrent, broadcast, extra=None):
    r = evaluate_v2(model, xt, yt)
    r.update(condition=name, seed=seed, n_params=sum(p.numel() for p in model.parameters()),
             train_steps=steps, distilled=int(distill_flag), recurrent=int(recurrent), broadcast=int(broadcast))
    if extra: r.update(extra)
    with open(OUT, 'a') as f: f.write(json.dumps(r) + '\n')
    print(f"{name:18s} s={seed} acc={r['acc']:.3f} pci={r['pci']:.3f} cd={r['causal_density']:.3f} spread={r['spread']:.3f} hill={r['ignition_hill']:.2f} thr={r['ignition_threshold']:.2f} settle={r['settling_steps']:.1f} trans={r['state_transition_rate']:.3f} meta={r['metacog_auroc2']:.3f} [{time.time()-t0:.0f}s]", flush=True)

for s in range(N_SEEDS):
    key = ('A_FULL', s)
    if key in done and ('B_FF_DISTILL', s) in done and ('FF_WIDE_DISTILL', s) in done and ('A_FULL_SMALL', s) in done:
        continue
    teacher = train_model(True, True, seed=s) if ('A_FULL', s) not in done else None
    if teacher is not None:
        add_record('A_FULL', s, teacher, 4000, False, True, True)
    # teacher must exist for distillation; retrain if needed (deterministic)
    if ('B_FF_DISTILL', s) not in done or ('FF_WIDE_DISTILL', s) not in done or ('A_FULL_SMALL', s) not in done:
        if teacher is None:
            teacher = train_model(True, True, seed=s)
    if ('B_FF_DISTILL', s) not in done:
        b = distill(teacher, n_h=32, seed=s)
        add_record('B_FF_DISTILL', s, b, 4000, True, False, False)
        with torch.no_grad():
            agree = float((teacher(xt).argmax(1) == b(xt).argmax(1)).float().mean().item())
        pairs.setdefault(str(s), {})['agree_A_B'] = agree
    if ('FF_WIDE_DISTILL', s) not in done:
        bw = distill(teacher, n_h=135, seed=s)
        add_record('FF_WIDE_DISTILL', s, bw, 4000, True, False, False)
        with torch.no_grad():
            agree = float((teacher(xt).argmax(1) == bw(xt).argmax(1)).float().mean().item())
        pairs.setdefault(str(s), {})['agree_A_BWIDE'] = agree
    if ('A_FULL_SMALL', s) not in done:
        sm = make_trained(True, True, n_h=12, seed=s)
        add_record('A_FULL_SMALL', s, sm, 4000, False, True, True)
    json.dump(pairs, open(PAIRS, 'w'), indent=1)
    # remaining v1-style conditions (cheap, done last per seed)
    for name, fn, rec, brd in [
        ('NO_BROADCAST', lambda: train_model(True, False, seed=s), True, False),
        ('NO_RECUR', lambda: train_model(False, True, seed=s), False, True),
        ('FF_ONLY', lambda: train_model(False, False, seed=s), False, False),
        ('SHUFFLED_FULL', lambda: train_model(True, True, seed=s, shuffle_labels=True), True, True),
    ]:
        if (name, s) in done: continue
        add_record(name, s, fn(), 4000, False, rec, brd)
    for name, fn, rec, brd in [
        ('UNTRAINED_FULL', lambda: untrained_model(True, True, seed=s), True, True),
        ('UNTRAINED_FF', lambda: untrained_model(False, False, seed=s), False, False),
    ]:
        if (name, s) in done: continue
        add_record(name, s, fn(), 0, False, rec, brd)

print("DONE", time.time() - t0)
