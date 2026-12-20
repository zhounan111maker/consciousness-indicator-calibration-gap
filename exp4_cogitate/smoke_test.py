"""Synthetic-data smoke test for analysis_utils (run before touching real COGITATE data)."""
import numpy as np
from analysis_utils import lz76, lzc_normalized, causal_density, sliding_decoder, cluster_permutation_1samp

rng = np.random.default_rng(0)
# 1) LZ
print("LZ constant:", lz76([0] * 64), "| LZ random:", lz76(list(rng.integers(0, 2, 64))))
# 2) causal density: coupled vs independent
T, N = 2000, 8
A = 0.35 * rng.normal(0, 1, (N, N)) / np.sqrt(N)   # random dense coupling
A = A + 0.5 * np.eye(N)
X = np.zeros((T, N))
for t in range(1, T):
    X[t] = A @ X[t - 1] + rng.normal(0, 0.3, N)
print("causal density coupled:", causal_density(X))
print("causal density iid    :", causal_density(rng.normal(0, 1, (T, N))))
# 3) sliding decoder: planted signal in time window 20..30
n_tr, n_ch, n_t = 300, 6, 60
X = rng.normal(0, 1, (n_tr, n_ch, n_t))
y = rng.integers(0, 3, n_tr)
sig = rng.normal(0, 1, (3, n_ch, 10))
X[:, :, 20:30] += sig[y] * 1.2
centers, acc = sliding_decoder(X, y, win=10, step=10, cv=3)
print("decoder centers:", centers)
print("decoder bal acc:", np.round(acc, 2))
# 4) cluster permutation: planted effect in 30..39
vals = rng.normal(0, 1, (30, 100))
vals[:, 30:40] += 0.8
print("cluster perm:", cluster_permutation_1samp(vals, n_perm=200))
