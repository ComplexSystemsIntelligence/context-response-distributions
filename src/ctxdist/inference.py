"""Inference for paired response clouds: two-sample tests, noise floors and intervals."""
import numpy as np

from .geometry import K_DEFAULT, L_logradius, cosdist, mean_pairwise, pair_stats, unit


def _euclid(X):
    G = X @ X.T
    sq = np.diag(G)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))


def energy_stat(Dx, n):
    """Energy distance from a pooled Euclidean distance matrix; the first ``n`` rows are sample X."""
    X, Y, XY = Dx[:n, :n], Dx[n:, n:], Dx[:n, n:]
    m = len(Y)
    return 2 * XY.mean() - X.sum() / (n * (n - 1)) - Y.sum() / (m * (m - 1))


def mmd2_u(Kp, n):
    """Unbiased squared maximum mean discrepancy from a pooled kernel matrix."""
    X, Y, XY = Kp[:n, :n], Kp[n:, n:], Kp[:n, n:]
    m = len(Y)
    return ((X.sum() - np.trace(X)) / (n * (n - 1)) + (Y.sum() - np.trace(Y)) / (m * (m - 1)) - 2 * XY.mean())


def perm_tests(Vb, Vc, n_perm=2000, seed=1, k=K_DEFAULT):
    """Label-permutation tests of a baseline and a contextual cloud.

    Tests the energy distance, MMD^2 (Gaussian kernel, median heuristic), the change in
    spread (two-sided) and the change in local log-radius (two-sided).

    Returns
    -------
    dict
        Observed statistics ``energy, mmd2, dMPD, dL`` and permutation p-values
        ``p_energy, p_mmd, p_dMPD, p_dL``.
    """
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    P = np.vstack([Vb, Vc])
    n, N = len(Vb), len(Vb) + len(Vc)
    E = _euclid(P)
    med = np.median(E[np.triu_indices(N, 1)])
    sig2 = med ** 2 if med > 0 else 1.0
    Kp = np.exp(-E ** 2 / (2 * sig2))
    Dp = cosdist(P)

    def stats(idx):
        a, b = idx[:n], idx[n:]
        Da, Db = Dp[np.ix_(a, a)], Dp[np.ix_(b, b)]
        return (energy_stat(E[np.ix_(idx, idx)], n), mmd2_u(Kp[np.ix_(idx, idx)], n),
                mean_pairwise(Db) - mean_pairwise(Da), L_logradius(Db, k) - L_logradius(Da, k))
    obs = stats(np.arange(N))
    null = np.array([stats(rng.permutation(N)) for _ in range(n_perm)])
    p = [(1 + np.sum(null[:, 0] >= obs[0])) / (n_perm + 1),
         (1 + np.sum(null[:, 1] >= obs[1])) / (n_perm + 1),
         (1 + np.sum(np.abs(null[:, 2]) >= abs(obs[2]))) / (n_perm + 1),
         (1 + np.sum(np.abs(null[:, 3]) >= abs(obs[3]))) / (n_perm + 1)]
    return dict(energy=obs[0], p_energy=p[0], mmd2=obs[1], p_mmd=p[1], dMPD=obs[2], p_dMPD=p[2], dL=obs[3], p_dL=p[3])


def split_half_floor(Vb, Vc, R=1000, seed=2, k=K_DEFAULT):
    """Split-half noise floor of the spread and log-radius differences.

    Baseline-versus-baseline differences from random 20/20 splits give the floor (95th
    percentile of their absolute value); baseline-versus-context differences at the same
    sample size show how often a context exceeds it.
    """
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    n = len(Vb)
    h = n // 2

    def d(A, B):
        DA, DB = cosdist(A), cosdist(B)
        return mean_pairwise(DB) - mean_pairwise(DA), L_logradius(DB, k) - L_logradius(DA, k)
    bb, bc = [], []
    for _ in range(R):
        i = rng.permutation(n)
        bb.append(d(Vb[i[:h]], Vb[i[h:]]))
        j = rng.permutation(len(Vc))
        bc.append(d(Vb[i[:h]], Vc[j[:h]]))
    bb, bc = np.array(bb), np.array(bc)
    fS, fL = np.percentile(np.abs(bb[:, 0]), 95), np.percentile(np.abs(bb[:, 1]), 95)
    return dict(floor_dMPD_95=float(fS), floor_dL_95=float(fL),
                med_dMPD_ctx=float(np.median(bc[:, 0])), med_dL_ctx=float(np.median(bc[:, 1])),
                frac_dMPD_above_floor=float(np.mean(np.abs(bc[:, 0]) > fS)),
                frac_dL_above_floor=float(np.mean(np.abs(bc[:, 1]) > fL)))


def spread_ratio_ci(Vb, Vc, B=2000, seed=0, level=95):
    """Percentile bootstrap interval of the spread ratio S_C / S_0 (clouds resampled independently)."""
    Vb, Vc = unit(Vb), unit(Vc)
    Db, Dc = cosdist(Vb), cosdist(Vc)
    rng = np.random.default_rng(seed)
    nb, nc = len(Vb), len(Vc)
    out = []
    for _ in range(B):
        ib, ic = rng.integers(0, nb, nb), rng.integers(0, nc, nc)
        mb = Db[np.ix_(ib, ib)][np.triu_indices(nb, 1)].mean()
        mc = Dc[np.ix_(ic, ic)][np.triu_indices(nc, 1)].mean()
        out.append(mc / mb if mb > 0 else np.nan)
    a = (100 - level) / 2
    return np.nanpercentile(out, [a, 100 - a])


KEYS = ["GA", "GL", "GE", "C05", "J05", "dMPD", "dMCD"]


def resample_ci(q, Vb, Vc, B=2000, seed=0, replace=True, m=None, k=K_DEFAULT):
    """Percentile intervals of the descriptor changes under within-condition resampling.

    With ``replace=False`` and ``m < n`` the clouds are subsampled without replacement,
    which avoids the artificial duplicates that the bootstrap adds.
    """
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    nb, nc = len(Vb), len(Vc)
    mb = nb if m is None else m
    mc = nc if m is None else m
    vals = {kk: [] for kk in KEYS}
    for _ in range(B):
        ib = rng.integers(0, nb, mb) if replace else rng.choice(nb, mb, replace=False)
        ic = rng.integers(0, nc, mc) if replace else rng.choice(nc, mc, replace=False)
        s = pair_stats(q, Vb[ib], Vc[ic], k=k)
        for kk in KEYS:
            vals[kk].append(s[kk])
    return {kk: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for kk, v in vals.items()}


def holm(pvals):
    """Holm step-down adjustment of a family of p-values."""
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj
