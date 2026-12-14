"""Geometric descriptors and inference for paired response clouds (revision R1, JIIS).

All computations use float64 on re-normalised embeddings. Definitions follow the
manuscript (Eqs. 3-7); additions requested by the reviewers are marked [R1.x]/[R2.x].
"""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import DBSCAN

K_DEFAULT, DELTA_DEFAULT, BINS = 5, 1e-10, 10


def unit(V):
    V = np.asarray(V, dtype=np.float64)
    return V / np.linalg.norm(V, axis=-1, keepdims=True)


def cosdist(V):
    S = np.clip(V @ V.T, -1.0, 1.0)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


# ---------------- descriptors of one cloud ----------------
def alignment(q, V):
    return float(np.mean(V @ q))


def L_logradius(D, k=K_DEFAULT, delta=DELTA_DEFAULT):
    r = np.sort(D, axis=1)[:, k]
    return float(np.mean(np.log(r + delta)))


def mst_edges(D):
    Doff = D + 1e-9
    np.fill_diagonal(Doff, 0.0)
    T = minimum_spanning_tree(Doff).toarray()
    return T[T > 0].ravel() - 1e-9


def HE_pair(Db, Dc, bins=BINS):
    eb, ec = mst_edges(Db), mst_edges(Dc)
    if np.concatenate([eb, ec]).size == 0 or np.ptp(np.concatenate([eb, ec])) == 0:
        return 0.0, 0.0
    edges = np.histogram_bin_edges(np.concatenate([eb, ec]), bins=bins)
    def H(e):
        p, _ = np.histogram(e, bins=edges)
        if p.sum() == 0:
            return 0.0
        p = p / p.sum(); p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    return H(eb), H(ec)


def n_clusters(D, k=K_DEFAULT):
    eps = float(np.mean(np.sort(D, axis=1)[:, k]))
    if eps <= 0:
        eps = 1e-12
    lab = DBSCAN(eps=eps, min_samples=k, metric='precomputed').fit_predict(D)
    return len(set(lab) - {-1})


def mean_pairwise(D):
    """[R1.1, R2.1] mean pairwise cosine dissimilarity (directly readable spread)."""
    n = len(D)
    return float(D[np.triu_indices(n, 1)].mean())


def centroid_dist(V):
    """[R1.1] mean cosine dissimilarity to the normalised centroid."""
    c = V.mean(0); c = c / np.linalg.norm(c)
    return float(np.mean(1.0 - V @ c))


# ---------------- paired comparison ----------------
def pair_stats(q, Vb, Vc, k=K_DEFAULT, delta=DELTA_DEFAULT, qc=None):
    Vb, Vc = unit(Vb), unit(Vc)
    Db, Dc = cosdist(Vb), cosdist(Vc)
    A0, AC = alignment(q, Vb), alignment(q, Vc)
    Lb, Lc = L_logradius(Db, k, delta), L_logradius(Dc, k, delta)
    Hb, Hc = HE_pair(Db, Dc)
    GL = (Lb - Lc) / abs(Lb) if Lb != 0 else np.nan
    GE = (Hb - Hc) / Hb if Hb > 0 else np.nan
    GA = (AC - A0) / A0
    C = 0.5 * GL + 0.5 * GE
    out = dict(A0=A0, AC=AC, GA=GA, Lb=Lb, Lc=Lc, GL=GL, HEb=Hb, HEc=Hc, GE=GE, C05=C, J05=GA + 0.5 * C,
               Kb=n_clusters(Db, k), Kc=n_clusters(Dc, k),
               MPDb=mean_pairwise(Db), MPDc=mean_pairwise(Dc),
               MCDb=centroid_dist(Vb), MCDc=centroid_dist(Vc))
    out['dMPD'] = out['MPDc'] - out['MPDb']
    out['rMPD'] = out['dMPD'] / out['MPDb'] if out['MPDb'] > 0 else np.nan
    out['dMCD'] = out['MCDc'] - out['MCDb']
    if qc is not None:   # [R2.8] similarity to the composed prompt
        out['AQC_b'] = alignment(unit(qc), Vb); out['AQC_c'] = alignment(unit(qc), Vc)
    return out


# ---------------- two-sample tests [R2.1] ----------------
def _euclid(X):
    G = X @ X.T
    sq = np.diag(G)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))


def energy_stat(Dx, n):
    """Energy distance from a pooled Euclidean distance matrix; first n rows = sample X."""
    X = Dx[:n, :n]; Y = Dx[n:, n:]; XY = Dx[:n, n:]
    m = len(Y)
    return 2 * XY.mean() - X.sum() / (n * (n - 1)) - Y.sum() / (m * (m - 1))


def mmd2_u(Kp, n):
    X = Kp[:n, :n]; Y = Kp[n:, n:]; XY = Kp[:n, n:]
    m = len(Y)
    return ((X.sum() - np.trace(X)) / (n * (n - 1)) + (Y.sum() - np.trace(Y)) / (m * (m - 1)) - 2 * XY.mean())


def perm_tests(Vb, Vc, n_perm=2000, seed=1, k=K_DEFAULT):
    """Label-permutation tests for energy distance, MMD^2 (Gaussian kernel, median heuristic),
    the change in mean pairwise dissimilarity and the change in local log-radius."""
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    P = np.vstack([Vb, Vc]); n = len(Vb); N = len(P)
    E = _euclid(P)
    med = np.median(E[np.triu_indices(N, 1)])
    sig2 = med ** 2 if med > 0 else 1.0
    Kp = np.exp(-E ** 2 / (2 * sig2))
    Dp = cosdist(P)
    def stats(idx):
        Eb = E[np.ix_(idx, idx)]; Kb = Kp[np.ix_(idx, idx)]
        a, b = idx[:n], idx[n:]
        Da, Db_ = Dp[np.ix_(a, a)], Dp[np.ix_(b, b)]
        return (energy_stat(Eb, n), mmd2_u(Kb, n), mean_pairwise(Db_) - mean_pairwise(Da),
                L_logradius(Db_, k) - L_logradius(Da, k))
    obs = stats(np.arange(N))
    null = np.array([stats(rng.permutation(N)) for _ in range(n_perm)])
    p = [(1 + np.sum(null[:, 0] >= obs[0])) / (n_perm + 1),
         (1 + np.sum(null[:, 1] >= obs[1])) / (n_perm + 1),
         (1 + np.sum(np.abs(null[:, 2]) >= abs(obs[2]))) / (n_perm + 1),
         (1 + np.sum(np.abs(null[:, 3]) >= abs(obs[3]))) / (n_perm + 1)]
    return dict(energy=obs[0], p_energy=p[0], mmd2=obs[1], p_mmd=p[1],
                dMPD=obs[2], p_dMPD=p[2], dL=obs[3], p_dL=p[3])


def split_half_floor(Vb, Vc, R=1000, seed=2, k=K_DEFAULT):
    """[R2.1] noise floor: baseline-vs-baseline differences from random 20/20 splits,
    compared with baseline-vs-context differences at the same sample size (20 vs 20)."""
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    n = len(Vb); h = n // 2
    def d(A, B):
        DA, DB = cosdist(A), cosdist(B)
        return (mean_pairwise(DB) - mean_pairwise(DA), L_logradius(DB, k) - L_logradius(DA, k))
    bb, bc = [], []
    for _ in range(R):
        i = rng.permutation(n)
        bb.append(d(Vb[i[:h]], Vb[i[h:]]))
        j = rng.permutation(len(Vc))
        bc.append(d(Vb[i[:h]], Vc[j[:h]]))
    bb, bc = np.array(bb), np.array(bc)
    return dict(floor_dMPD_95=float(np.percentile(np.abs(bb[:, 0]), 95)),
                floor_dL_95=float(np.percentile(np.abs(bb[:, 1]), 95)),
                med_dMPD_ctx=float(np.median(bc[:, 0])), med_dL_ctx=float(np.median(bc[:, 1])),
                frac_dMPD_above_floor=float(np.mean(np.abs(bc[:, 0]) > np.percentile(np.abs(bb[:, 0]), 95))),
                frac_dL_above_floor=float(np.mean(np.abs(bc[:, 1]) > np.percentile(np.abs(bb[:, 1]), 95))))


# ---------------- resampling intervals [R1.3] ----------------
KEYS = ['GA', 'GL', 'GE', 'C05', 'J05', 'dMPD', 'dMCD']


def resample_ci(q, Vb, Vc, B=2000, seed=0, replace=True, m=None, k=K_DEFAULT):
    rng = np.random.default_rng(seed)
    Vb, Vc = unit(Vb), unit(Vc)
    nb, nc = len(Vb), len(Vc)
    mb = nb if m is None else m; mc = nc if m is None else m
    vals = {kk: [] for kk in KEYS}
    for _ in range(B):
        ib = rng.integers(0, nb, mb) if replace else rng.choice(nb, mb, replace=False)
        ic = rng.integers(0, nc, mc) if replace else rng.choice(nc, mc, replace=False)
        s = pair_stats(q, Vb[ib], Vc[ic], k=k)
        for kk in KEYS:
            vals[kk].append(s[kk])
    return {kk: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for kk, v in vals.items()}


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
