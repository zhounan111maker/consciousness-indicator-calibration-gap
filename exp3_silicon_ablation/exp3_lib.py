"""Experiment 3: silicon 'ablation - indicator' experiment.

Task: cross-modal binding. Visual one-hot shape s (4) + tactile one-hot texture t (4)
      with Gaussian noise; answer = (s + t) mod 4 (requires conjunction of both modalities).
Models: core h (32 tanh units) with optional recurrence (W_rec), optional global
        workspace bottleneck w (8 ReLU units, top-k=4, reads from h and broadcasts back to h;
        when present, the readout reads ONLY from w).
Conditions: FULL, NO_BROADCAST, NO_RECUR, FF_ONLY, UNTRAINED_FULL, UNTRAINED_FF, SHUFFLED_FULL.
Indicators (proxies of the theories' structural commitments):
  pci            perturbational complexity (LZ76 of post-perturbation binary spatiotemporal pattern)
  causal_density mean off-diagonal |A_ij| of a fitted VAR(1) on core units
  spread         fraction of non-perturbed units reached by a local perturbation (integration)
  ignition_hill  Hill coefficient of recruitment curve vs input gain (GWT-style all-or-none)
  metacog_auroc2 type-2 ROC area of softmax confidence discriminating correct vs incorrect
"""
import numpy as np, torch, math
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit

# ----------------------------- task -----------------------------------------
def make_data(n, seed=0, sigma=0.35):
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 4, (n,), generator=g)
    t = torch.randint(0, 4, (n,), generator=g)
    xv = F.one_hot(s, 4).float()
    xt = F.one_hot(t, 4).float()
    x = torch.cat([xv + sigma * torch.randn(n, 4, generator=g),
                   xt + sigma * torch.randn(n, 4, generator=g)], 1)
    y = (s + t) % 4
    return x, y

# ----------------------------- model ----------------------------------------
class Net(nn.Module):
    def __init__(self, recurrent=True, broadcast=True, T=8, n_in=8, n_h=32, n_w=8, k=4, n_out=4):
        super().__init__()
        self.recurrent, self.broadcast = recurrent, broadcast
        self.T, self.n_h, self.n_w, self.k = T, n_h, n_w, k
        self.W_in = nn.Linear(n_in, n_h)
        self.b = nn.Parameter(torch.zeros(n_h))
        if recurrent:
            self.W_rec = nn.Linear(n_h, n_h, bias=False)
        if broadcast:
            self.W_ws = nn.Linear(n_h, n_w)
            self.W_bw = nn.Linear(n_w, n_h, bias=False)
            self.W_out = nn.Linear(n_w, n_out)
        else:
            self.W_out = nn.Linear(n_h, n_out)

    def step(self, x, h, w):
        pre = self.W_in(x) + self.b
        if self.recurrent:
            pre = pre + self.W_rec(h)
            if self.broadcast:
                pre = pre + self.W_bw(w)
        h = torch.tanh(pre)
        if self.broadcast:
            wr = F.relu(self.W_ws(h))
            topk = torch.topk(wr, self.k, dim=-1)
            w = torch.zeros_like(wr)
            w.scatter_(-1, topk.indices, topk.values)
        else:
            w = None
        return h, w

    def forward(self, x, return_states=False, perturb_step=None, perturb_vec=None):
        B = x.shape[0]
        h = torch.zeros(B, self.n_h)
        w = torch.zeros(B, self.n_w) if self.broadcast else None
        hs, ws = [], []
        for t in range(self.T):
            h, w = self.step(x, h, w)
            if perturb_step is not None and t == perturb_step:
                h = h + perturb_vec
            hs.append(h)
            ws.append(w)
        logits = self.W_out(w if self.broadcast else h)
        if return_states:
            return logits, hs, ws
        return logits

# ----------------------------- training -------------------------------------
def train_model(recurrent=True, broadcast=True, seed=0, steps=4000, sigma=0.35, T=8,
                shuffle_labels=False):
    torch.manual_seed(seed)
    m = Net(recurrent=recurrent, broadcast=broadcast, T=T)
    xtr, ytr = make_data(20000, seed=100 + seed, sigma=sigma)
    if shuffle_labels:
        g = torch.Generator().manual_seed(777 + seed)
        ytr = ytr[torch.randperm(len(ytr), generator=g)]
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(xtr), (256,))
        loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return m

def untrained_model(recurrent=True, broadcast=True, seed=0, T=8):
    torch.manual_seed(seed)
    return Net(recurrent=recurrent, broadcast=broadcast, T=T)

# ----------------------------- helpers ---------------------------------------
def trajectories(model, x):
    with torch.no_grad():
        logits, hs, ws = model(x, return_states=True)
    hs = torch.stack(hs, 0)                                   # T,B,H
    ws = torch.stack(ws, 0) if ws[0] is not None else None    # T,B,W or None
    return logits, hs, ws

def lz76(bits):
    s = ''.join('1' if b else '0' for b in bits)
    n = len(s)
    if n == 0: return 0
    i, l, c = 0, 1, 1
    while i + l <= n:
        if s[i:i + l] in s[0:i + l - 1]:
            l += 1
        else:
            c += 1
            i += l
            l = 1
    return c

# ----------------------------- indicators ------------------------------------
def ind_pci(model, x, n_trials=64, seed=0):
    torch.manual_seed(seed)
    _, hs0, _ = trajectories(model, x[:n_trials])            # T,B,H
    thr = hs0.median(dim=1).values                           # B,H  (median over time per trial-unit)
    _, hs0all, _ = trajectories(model, x[:512])
    thr = hs0all.median(dim=0).values.median(dim=0).values   # H  (global median over trials & time)
    pert = 1.5 * torch.randn(n_trials, model.n_h)
    with torch.no_grad():
        _, hsp, _ = model(x[:n_trials], return_states=True, perturb_step=2, perturb_vec=pert)
    hsp = torch.stack(hsp, 0)                                # T,B,H
    vals = []
    for j in range(n_trials):
        bits = (hsp[:, j, :] > thr[None, :]).reshape(-1).tolist()
        c = lz76(bits)
        n = len(bits)
        vals.append(c * math.log2(n) / n)
    return float(np.mean(vals))

def ind_causal_density(model, x, n_trials=1024, ridge=1e-2):
    _, hs, _ = trajectories(model, x[:n_trials])
    H0 = hs[:-1].reshape(-1, model.n_h)
    H1 = hs[1:].reshape(-1, model.n_h)
    H0 = H0 - H0.mean(0, keepdim=True)
    H1 = H1 - H1.mean(0, keepdim=True)
    A = torch.linalg.solve(H0.T @ H0 + ridge * torch.eye(model.n_h), H0.T @ H1)  # (H,H)
    off = A - torch.diag(torch.diag(A))
    cd = off.abs().mean().item()
    dens = (off.abs() > 0.05).float().mean().item()
    return float(cd), float(dens)

def ind_spread(model, x, n_trials=128, seed=0, thr=0.1):
    torch.manual_seed(seed)
    _, hs0, _ = trajectories(model, x[:n_trials])
    base = hs0[-1]
    mask = torch.rand(n_trials, model.n_h) < 0.5
    pv = torch.where(mask, torch.rand(n_trials, model.n_h) * 2 - 1, torch.zeros(n_trials, model.n_h))
    with torch.no_grad():
        _, hsp, _ = model(x[:n_trials], return_states=True, perturb_step=2, perturb_vec=pv)
    hsp = torch.stack(hsp, 0)
    delta = (hsp[-1] - base).abs()
    nonpert = (~mask).float()
    spread = ((delta > thr).float() * nonpert).sum(1) / nonpert.sum(1)
    return float(spread.mean().item())

def _hill(g, y0, ymax, k, n):
    return y0 + (ymax - y0) * g ** n / (k ** n + g ** n)

def ind_ignition(model, x, n_trials=512):
    gains = np.linspace(0.0, 1.6, 17)
    ys = []
    for g in gains:
        with torch.no_grad():
            _, hs, ws = model(x[:n_trials] * float(g), return_states=True)
            z = ws[-1] if ws[0] is not None else hs[-1]
            ys.append(z.abs().mean().item())
    ys = np.array(ys)
    try:
        p0 = [ys[0], ys[-1], 0.6, 2.0]
        popt, _ = curve_fit(_hill, gains, ys, p0=p0,
                            bounds=([0, 0, 0.02, 0.2], [5, 5, 5, 20]), maxfev=20000)
        return float(popt[3]), float(popt[2])
    except Exception:
        return float('nan'), float('nan')

def ind_metacog(model, x, y):
    with torch.no_grad():
        logits = model(x)
        p = F.softmax(logits, 1)
        conf = p.max(1).values
        pred = logits.argmax(1)
    correct = (pred == y).numpy()
    conf = conf.numpy()
    if correct.sum() == 0 or (~correct).sum() == 0:
        return float('nan')
    cc = conf[correct]; ce = conf[~correct]
    auroc2 = ((cc[:, None] > ce[None, :]).sum() + 0.5 * (cc[:, None] == ce[None, :]).sum()) / (len(cc) * len(ce))
    return float(auroc2)

# ----------------------------- one model, all indicators ----------------------
def evaluate(model, xt, yt, seed=0):
    with torch.no_grad():
        logits = model(xt)
        pred = logits.argmax(1)
        acc = (pred == yt).float().mean().item()
        p = F.softmax(logits, 1)
    # modality-lesion accuracy: zero out visual or tactile channels
    xv0 = xt.clone(); xv0[:, :4] = 0
    xt0 = xt.clone(); xt0[:, 4:] = 0
    with torch.no_grad():
        acc_vonly = (model(xv0).argmax(1) == yt).float().mean().item()
        acc_tonly = (model(xt0).argmax(1) == yt).float().mean().item()
    cd, dens = ind_causal_density(model, xt)
    out = dict(acc=float(acc), acc_visual_only=float(acc_vonly), acc_tactile_only=float(acc_tonly),
               pci=ind_pci(model, xt, seed=seed),
               causal_density=cd, causal_density_frac=dens,
               spread=ind_spread(model, xt, seed=seed))
    ih, ik = ind_ignition(model, xt)
    out['ignition_hill'] = ih; out['ignition_k'] = ik
    out['metacog_auroc2'] = ind_metacog(model, xt, yt)
    return out
