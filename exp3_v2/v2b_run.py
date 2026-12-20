"""v2b: 2x2 design (architecture x training history) to disentangle architecture vs distillation effect.
New cells (10 seeds each):
  A_FULL_DISTILL   : recurrent FULL student distilled from A_FULL teacher (same protocol as B_FF_DISTILL)
  FF_SELF_DISTILL  : FF student distilled from FF_ONLY (CE) teacher  -> distillation without recursive teacher
Existing cells from v2 (same seeds, same protocol): A_FULL (rec, CE), FF_ONLY (FF, CE), B_FF_DISTILL (FF, distill from FULL).
"""
import json, os, sys, time
import torch
import torch.nn.functional as F
from v2_lib import *

torch.set_num_threads(2)
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = 'results/v2b_results.jsonl'
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r['condition'], r['seed']))
xt, yt = make_data(2000, seed=TEST_SEED)
t0 = time.time()

def distill_arch(teacher, recurrent, n_h, seed, steps=4000, T=2.0, alpha=0.5, sigma=0.35, n_unlab=40000):
    torch.manual_seed(1000 + seed)
    student = Net(recurrent=recurrent, broadcast=recurrent, T=8, n_h=n_h)
    xd, yd = make_data(n_unlab, seed=555, sigma=sigma)
    with torch.no_grad():
        tprob = F.softmax(teacher(xd) / T, dim=1)
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, n_unlab, (256,))
        logits = student(xd[idx])
        ce = F.cross_entropy(logits, yd[idx])
        kl = F.kl_div(F.log_softmax(logits / T, dim=1), tprob[idx], reduction='batchmean') * (T * T)
        loss = alpha * ce + (1 - alpha) * kl
        opt.zero_grad(); loss.backward(); opt.step()
    return student

def add(name, seed, model, distill_flag, rec, brd):
    r = evaluate_v2(model, xt, yt)
    r.update(condition=name, seed=seed, n_params=sum(p.numel() for p in model.parameters()),
             train_steps=4000, distilled=int(distill_flag), recurrent=int(rec), broadcast=int(brd))
    with open(OUT, 'a') as f: f.write(json.dumps(r) + '\n')
    print(f"{name:17s} s={seed} acc={r['acc']:.3f} pci={r['pci']:.3f} cd={r['causal_density']:.3f} spread={r['spread']:.3f} hill={r['ignition_hill']:.2f} thr={r['ignition_threshold']:.2f} settle={r['settling_steps']:.1f} trans={r['state_transition_rate']:.3f} meta={r['metacog_auroc2']:.3f} [{time.time()-t0:.0f}s]", flush=True)

for s in range(N_SEEDS):
    if ('A_FULL_DISTILL', s) in done and ('FF_SELF_DISTILL', s) in done:
        continue
    teacher = train_model(True, True, seed=s)
    if ('A_FULL_DISTILL', s) not in done:
        d1 = distill_arch(teacher, True, 32, s)
        add('A_FULL_DISTILL', s, d1, True, True, True)
    teacher_ff = train_model(False, False, seed=s)
    if ('FF_SELF_DISTILL', s) not in done:
        d2 = distill_arch(teacher_ff, False, 32, s)
        add('FF_SELF_DISTILL', s, d2, True, False, False)
print("DONE", time.time() - t0)
