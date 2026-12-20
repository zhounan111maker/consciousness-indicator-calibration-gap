"""Experiment 3 v2 library: functional-equivalence distillation + extended indicator battery.

Extends e3 v1 (exp3_v2 imports ../exp3_silicon_ablation/exp3_lib.py, read-only).
New in v2:
  - distill(): FF student distilled from FULL teacher (KL on soft labels + CE)
  - param-matched controls: FF_WIDE_DISTILL (h=146, 1898 params ~ FULL 1900), FULL_SMALL (h=12, 500 params ~ FF 452)
  - dynamical indicators: ignition_threshold (Hill k), settling_steps, state_transition_rate
  - generalization curve over noise levels
"""
import os, sys, math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'exp3_silicon_ablation'))
from exp3_lib import (Net, make_data, train_model, untrained_model, trajectories,
                      ind_pci, ind_causal_density, ind_spread, ind_ignition, ind_metacog,
                      _hill, evaluate)

TEST_SEED = 2026          # independent test set for v2
SIGMAS = [0.35, 0.50, 0.65, 0.80, 1.00]


def _fit_ce(model, seed, steps=4000, sigma=0.35):
    xtr, ytr = make_data(20000, seed=100 + seed, sigma=sigma)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(xtr), (256,))
        loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def make_trained(recurrent, broadcast, n_h=32, seed=0, steps=4000):
    torch.manual_seed(seed)
    m = Net(recurrent=recurrent, broadcast=broadcast, T=8, n_h=n_h)
    return _fit_ce(m, seed, steps)


def distill(teacher, n_h=32, seed=0, steps=4000, T=2.0, alpha=0.5, sigma=0.35, n_unlab=40000):
    """Distill an FF student from the teacher: loss = alpha*CE + (1-alpha)*KL(T=2)."""
    torch.manual_seed(1000 + seed)
    student = Net(recurrent=False, broadcast=False, T=8, n_h=n_h)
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


def ind_dynamics(model, x, n_trials=256):
    """Dynamical layer: ignition threshold (Hill k), settling steps, state-transition rate."""
    with torch.no_grad():
        _, hs, ws = model(x[:n_trials], return_states=True)
    hs = torch.stack(hs, 0)                    # T,B,H
    T = hs.shape[0]
    # settling: first step t where ||h_t - h_{t-1}|| < 0.01 for all subsequent steps
    d = (hs[1:] - hs[:-1]).norm(dim=-1)        # T-1,B
    settle = []
    for b in range(n_trials):
        t_conv = T
        for t in range(d.shape[0]):
            if d[t, b] < 0.01:
                t_conv = t + 1; break
        settle.append(t_conv)
    # state transitions: binary pattern (above per-trial median over time) changes across steps
    thr = hs.median(dim=0).values              # B,H
    bstate = (hs > thr.unsqueeze(0)).float()   # T,B,H
    trans = (bstate[1:] != bstate[:-1]).float().mean(dim=-1).mean(dim=0).mean().item()
    out = dict(settling_steps=float(np.mean(settle)), state_transition_rate=float(trans))
    return out


def generalization(model, seed=TEST_SEED, n=2000):
    out = {}
    for s in SIGMAS:
        xt, yt = make_data(n, seed=seed, sigma=s)
        with torch.no_grad():
            out[f'acc_sigma_{s:.2f}'] = float((model(xt).argmax(1) == yt).float().mean().item())
    return out


def evaluate_v2(model, xt, yt):
    out = evaluate(model, xt, yt, seed=0)
    out.update(ind_dynamics(model, xt))
    out['ignition_threshold'] = out.get('ignition_k', float('nan'))
    out.update(generalization(model))
    return out
