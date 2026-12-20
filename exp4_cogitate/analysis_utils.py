"""Reusable primitives for COGITATE secondary analysis (Experiment 4).

All functions operate on plain numpy arrays so they can be unit-tested on synthetic data
before the real COGITATE bundles are downloaded.
"""
import numpy as np


def lz76(bits):
    """LZ76 complexity of a binary sequence (1-D array/list of 0/1)."""
    s = ''.join('1' if b else '0' for b in bits)
    n = len(s)
    if n == 0:
        return 0
    i, l, c = 0, 1, 1
    while i + l <= n:
        if s[i:i + l] in s[0:i + l - 1]:
            l += 1
        else:
            c += 1
            i += l
            l = 1
    return c


def lzc_normalized(bits):
    """LZ complexity normalized: c * log2(n) / n  (Casali-style normalization)."""
    n = len(bits)
    if n < 2:
        return 0.0
    return lz76(bits) * np.log2(n) / n


def causal_density(X, lag=1, ridge=1e-2):
    """VAR(lag) effective-connectivity density on a single session's time series.

    X : (n_time, n_units)
    returns (mean_abs_offdiag_coef, fraction_significant_like)
    """
    X = np.asarray(X, dtype=float)
    H0 = X[:-lag].reshape(-1, X.shape[1])
    H1 = X[lag:].reshape(-1, X.shape[1])
    H0 = H0 - H0.mean(0, keepdims=True)
    H1 = H1 - H1.mean(0, keepdims=True)
    A = np.linalg.solve(H0.T @ H0 + ridge * np.eye(X.shape[1]), H0.T @ H1).T  # A[i,j]: j -> i
    off = A - np.diag(np.diag(A))
    return float(np.abs(off).mean()), float((np.abs(off) > 0.05).mean())


def sliding_decoder(X, y, win=10, step=5, clf_factory=None, cv=5, seed=0):
    """Time-resolved decoding of labels y from X (trials, channels, time).

    X : (n_trials, n_channels, n_times); y : (n_trials,)
    returns (centers, mean_balanced_accuracy_per_window)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if clf_factory is None:
        clf_factory = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    n_trials, n_ch, n_t = X.shape
    centers, accs = [], []
    for t0 in range(0, n_t - win + 1, step):
        xw = X[:, :, t0:t0 + win].reshape(n_trials, -1)
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        sc = cross_val_score(clf_factory(), xw, y, cv=skf, scoring='balanced_accuracy')
        centers.append(t0 + win / 2)
        accs.append(sc.mean())
    return np.array(centers), np.array(accs)


def cluster_permutation_1samp(values, n_perm=1000, alpha=0.05, seed=0):
    """Cluster-based permutation test on a 1-D statistic across time (one-sample vs 0).

    values : (n_subjects, n_times) — already subject-level effects (or decoding minus chance)
    returns dict(cluster_mass_threshold, null_max_mass, p_clusters)
    Simplified 1-D temporal clustering with a fixed cluster-forming threshold.
    """
    from scipy import stats
    values = np.asarray(values, dtype=float)
    n_subj, n_t = values.shape
    t_obs, _ = stats.ttest_1samp(values, 0.0, axis=0)
    thr = stats.t.ppf(1 - 0.05 / 2, df=n_subj - 1)  # cluster forming p<.05 two-sided

    def clusters(tvals):
        sig = np.abs(tvals) > thr
        cl, start = [], None
        for i, s in enumerate(sig):
            if s and start is None:
                start = i
            if (not s) and start is not None:
                cl.append((start, i - 1)); start = None
        if start is not None:
            cl.append((start, n_t - 1))
        return cl

    obs = clusters(t_obs)
    obs_mass = [np.abs(t_obs[a:b + 1]).sum() for a, b in obs]
    rng = np.random.default_rng(seed)
    null_max = []
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=(n_subj, 1))
        tp, _ = stats.ttest_1samp(values * signs, 0.0, axis=0)
        cl = clusters(tp)
        null_max.append(max([np.abs(tp[a:b + 1]).sum() for a, b in cl], default=0.0))
    null_max = np.array(null_max)
    pvals = [float((null_max >= m).mean()) for m in obs_mass]
    return dict(clusters=obs, cluster_mass=obs_mass, p_clusters=pvals, null_max_null=float(np.percentile(null_max, 95)))
