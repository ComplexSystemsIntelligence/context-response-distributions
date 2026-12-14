"""Geometric descriptors of response clouds.

A *response cloud* is the set of embedding vectors of the records that one generator
produced for one prompt (here 40 records). All descriptors work on re-normalised vectors
in double precision and on cosine dissimilarities ``d(u, v) = 1 - u.v``.
"""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import DBSCAN

K_DEFAULT = 5          # neighbour rank of the local radius and of the DBSCAN core condition
DELTA_DEFAULT = 1e-10  # guard inside the logarithm of the local radius
BINS = 10              # histogram bins of the MST edge-length entropy


def unit(V):
    """Rows of ``V`` scaled to unit length, as float64."""
    V = np.asarray(V, dtype=np.float64)
    return V / np.linalg.norm(V, axis=-1, keepdims=True)


def cosdist(V):
    """Matrix of cosine dissimilarities between the (unit) rows of ``V``."""
    S = np.clip(V @ V.T, -1.0, 1.0)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def alignment(q, V):
    """Question similarity A: mean cosine similarity of the responses to the question ``q``."""
    return float(np.mean(V @ q))


def mean_pairwise(D):
    """Spread S: mean pairwise cosine dissimilarity of a cloud."""
    n = len(D)
    return float(D[np.triu_indices(n, 1)].mean())


def centroid_dist(V):
    """Mean cosine dissimilarity of the responses to their normalised centroid."""
    c = V.mean(0)
    c = c / np.linalg.norm(c)
    return float(np.mean(1.0 - V @ c))


def L_logradius(D, k=K_DEFAULT, delta=DELTA_DEFAULT):
    """Local dispersion L: mean log distance to the k-th nearest neighbour.

    Identical records give zero radii, so ``delta`` keeps the logarithm finite; clouds with
    many duplicates are dominated by ``log(delta)``.
    """
    r = np.sort(D, axis=1)[:, k]
    return float(np.mean(np.log(r + delta)))


def mst_edges(D):
    """Edge lengths of the minimum spanning tree of a cloud (zero lengths kept)."""
    Doff = D + 1e-9
    np.fill_diagonal(Doff, 0.0)
    T = minimum_spanning_tree(Doff).toarray()
    return T[T > 0].ravel() - 1e-9


def HE_pair(Db, Dc, bins=BINS):
    """Entropy H_E (bits) of the MST edge lengths of two clouds on common histogram bins."""
    eb, ec = mst_edges(Db), mst_edges(Dc)
    both = np.concatenate([eb, ec])
    if both.size == 0 or np.ptp(both) == 0:
        return 0.0, 0.0
    edges = np.histogram_bin_edges(both, bins=bins)

    def H(e):
        p, _ = np.histogram(e, bins=edges)
        if p.sum() == 0:
            return 0.0
        p = p / p.sum()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    return H(eb), H(ec)


def n_clusters(D, k=K_DEFAULT):
    """Number of DBSCAN clusters, with eps set to the mean k-th neighbour distance."""
    eps = float(np.mean(np.sort(D, axis=1)[:, k]))
    eps = eps if eps > 0 else 1e-12
    lab = DBSCAN(eps=eps, min_samples=k, metric="precomputed").fit_predict(D)
    return len(set(lab) - {-1})


def pair_stats(q, Vb, Vc, k=K_DEFAULT, delta=DELTA_DEFAULT, qc=None):
    """All descriptors of a baseline cloud ``Vb`` and a contextual cloud ``Vc``.

    Parameters
    ----------
    q : array
        Embedding of the bare question.
    Vb, Vc : array of shape (n, d)
        Record embeddings under the baseline and the contextual prompt.
    k, delta : int, float
        Neighbour rank and guard of the local log-radius.
    qc : array, optional
        Embedding of the composed (context + question) prompt.

    Returns
    -------
    dict
        ``A0, AC, GA`` question similarity and its relative change; ``Lb, Lc, GL`` local
        log-radius and the relative contraction gain; ``HEb, HEc, GE`` MST edge entropy and
        its gain; ``C05`` and ``J05`` the composite scores; ``Kb, Kc`` cluster counts;
        ``MPDb, MPDc, dMPD, rMPD`` spread, its change and relative change (spread ratio
        = 1 + rMPD); ``MCDb, MCDc, dMCD`` centroid dissimilarity; ``AQC_b, AQC_c``
        similarity to the composed prompt when ``qc`` is given.
    """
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
    out["dMPD"] = out["MPDc"] - out["MPDb"]
    out["rMPD"] = out["dMPD"] / out["MPDb"] if out["MPDb"] > 0 else np.nan
    out["dMCD"] = out["MCDc"] - out["MCDb"]
    if qc is not None:
        out["AQC_b"] = alignment(unit(qc), Vb)
        out["AQC_c"] = alignment(unit(qc), Vc)
    return out
