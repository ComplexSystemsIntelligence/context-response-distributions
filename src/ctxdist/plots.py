"""Figures of the study (matplotlib)."""
import numpy as np
import matplotlib.pyplot as plt

from .entities import family
from .geometry import cosdist, unit

#: colour of each generator (Okabe-Ito)
GEN_COLOURS = {"gemini-2.5-flash": "#0072B2", "claude-sonnet-5-5": "#D55E00",
               "gemini-3.5-flash-lite": "#56B4E9", "gemma-4-31b-it": "#009E73"}
GEN_LABELS = {"gemini-2.5-flash": "Gemini 2.5 Flash", "claude-sonnet-5-5": "Claude Sonnet 5.5",
              "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite", "gemma-4-31b-it": "Gemma 4 31B"}
#: colour of each kind of context
KIND_COLOURS = {"informative": "#285780", "incompatible mandate": "#CC79A7", "valid narrow mandate": "#E69F00",
                "irrelevant": "#8C8C8C", "irrelevant (length-matched)": "#B0B0B0"}
BASE_COLOUR, CTX_COLOUR = "#6E8CA8", "#D55E00"
ORDER = [("1a", "1a bicycle frame"), ("1b", "1b heat-exchanger tube"), ("1c", "1c hip stem"),
         ("2a", "2a bearing faults"), ("2b", "2b remaining useful life"), ("2c", "2c grid anomalies"),
         ("C2", "C2 sensor requirements"), ("C3", "C3 incompatible mandate"), ("C5", "C5 valid narrow mandate"),
         ("C4", "C4 irrelevant"), ("C6", "C6 irrelevant, length-matched"), ("C7", "C7 irrelevant, length-matched")]


def style():
    """A light, readable matplotlib style for the figures of the documentation."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#E6EBF0", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
                         "figure.dpi": 110, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def spread_forest(spread, ax=None, order=ORDER, generators=None):
    """Spread ratio S_C/S_0 with 95% bootstrap interval for every generator and comparison.

    Filled markers: Holm-adjusted spread test significant; open markers: not significant.
    """
    ax = ax or plt.subplots(figsize=(6.4, 5.6))[1]
    gens = generators or [g for g in GEN_COLOURS if g in set(spread.generator)]
    for i, (cid, _) in enumerate(order):
        for j, g in enumerate(gens):
            row = spread[(spread.generator == g) & (spread.id == cid)]
            if row.empty:
                continue
            r = row.iloc[0]
            y = i + (j - (len(gens) - 1) / 2) * 0.17
            ax.plot([r.ratio_lo, r.ratio_hi], [y, y], color=GEN_COLOURS[g], lw=1.1)
            ax.scatter([r.ratio], [y], s=22, zorder=3, edgecolor=GEN_COLOURS[g],
                       facecolor=GEN_COLOURS[g] if r.direction != "n.s." else "white")
    ax.axvline(1, color="0.35", lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8", "16"])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab for _, lab in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Spread ratio, context / baseline")
    for g in gens:
        ax.scatter([], [], color=GEN_COLOURS[g], s=22, label=GEN_LABELS[g])
    ax.legend(loc="lower right", fontsize=8)
    return ax


CRITERIA = [("1b corrosion, baseline", "1b corrosion, context", "1b corrosion requirement"),
            ("2b all three, baseline", "2b all three, context", "2b intervals, budget,\nexplanation"),
            ("C1 Ex + IP67 + 4-20 mA stated", "C2 Ex + IP67 + 4-20 mA stated", "C2 Ex rating, IP67,\n4-20 mA stated")]


def constraint_dumbbell(cons, ax=None, n=40):
    """Share of records meeting the stated constraints, baseline (open) to context (filled)."""
    ax = ax or plt.subplots(figsize=(4.2, 3.2))[1]
    gens = [g for g in GEN_COLOURS if g in cons.index]
    for yy, (b, c, _) in enumerate(CRITERIA):
        for j, g in enumerate(gens):
            y = yy + (j - (len(gens) - 1) / 2) * 0.2
            vb, vc = cons.loc[g, b] / n, cons.loc[g, c] / n
            ax.plot([vb, vc], [y, y], color=GEN_COLOURS[g], lw=1.1)
            ax.scatter([vb], [y], s=20, facecolor="white", edgecolor=GEN_COLOURS[g], zorder=3)
            ax.scatter([vc], [y], s=22, color=GEN_COLOURS[g], zorder=3)
    ax.set_yticks(range(len(CRITERIA)))
    ax.set_yticklabels([c[2] for c in CRITERIA])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel("Share of records meeting the constraints")
    return ax


def mds2(D):
    """Classical multidimensional scaling of a dissimilarity matrix to two dimensions."""
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    X = U[:, idx] * np.sqrt(np.maximum(w[idx], 0))
    return X * np.sign(X[np.argmax(np.abs(X), axis=0), range(2)])


def cloud_map(study, g, cid, ax=None, annotate=3, jitter=0.004, seed=0):
    """Baseline and contextual clouds of one comparison in a common two-dimensional map.

    The map is classical MDS of the pooled cosine dissimilarities (so distances in the map
    approximate the dissimilarities the descriptors use); identical records are jittered
    slightly so that their multiplicity stays visible. The most frequent entity families of
    each cloud are written next to their records.
    """
    ax = ax or plt.subplots(figsize=(5, 4.4))[1]
    c = study.comparison(cid)
    Vb, Vc = study.clouds(g, cid)
    P = unit(np.vstack([Vb, Vc]))
    X = mds2(cosdist(P))
    X = X + np.random.default_rng(seed).normal(0, jitter, X.shape)
    n = len(Vb)
    sk = study.conditions[c.baseline]["schema"]
    ax.scatter(*X[:n].T, s=26, color=BASE_COLOUR, alpha=0.75, edgecolor="white", lw=0.4, label="baseline")
    ax.scatter(*X[n:].T, s=26, color=CTX_COLOUR, alpha=0.75, edgecolor="white", lw=0.4, label="with context")
    if annotate:
        placed = []
        span = np.ptp(X, axis=0).max()
        for part, cond, col in [(X[:n], c.baseline, BASE_COLOUR), (X[n:], c.context, CTX_COLOUR)]:
            fams = [family(r, sk, use_second=(sk == "material")) for r in study.records(g, cond)]
            top = [f for f in sorted(set(fams), key=fams.count, reverse=True) if fams.count(f) >= 2][:annotate]
            for f in top:
                m = part[[i for i, x in enumerate(fams) if x == f]].mean(0).copy()
                m[1] += 0.06 * span
                while any(abs(m[1] - p[1]) < 0.06 * span and abs(m[0] - p[0]) < 0.45 * span for p in placed):
                    m[1] -= 0.065 * span
                placed.append(m.copy())
                ax.annotate(f"{f} ({fams.count(f)})", m, fontsize=7.5, color=col, fontweight="bold", ha="center",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(f"{cid}: {GEN_LABELS[g]}", loc="left")
    return ax


def energy_by_kind(spread, ax=None):
    """Energy distance of every comparison, grouped by the kind of context."""
    ax = ax or plt.subplots(figsize=(5.6, 3.2))[1]
    groups = [("informative", "informative"), ("incompatible mandate", "incompatible\nmandate"),
              ("valid narrow mandate", "valid narrow\nmandate"), ("irrelevant", "irrelevant")]
    rng = np.random.default_rng(0)
    for i, (k, _) in enumerate(groups):
        d = spread[spread.kind.str.startswith(k)]
        for g, gd in d.groupby("generator"):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(gd)), gd.energy, s=26, color=GEN_COLOURS[g], alpha=0.9,
                       edgecolor="white", lw=0.4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab for _, lab in groups])
    ax.set_ylabel("Energy distance")
    ax.grid(axis="x", visible=False)
    for g in GEN_COLOURS:
        if g in set(spread.generator):
            ax.scatter([], [], color=GEN_COLOURS[g], s=26, label=GEN_LABELS[g])
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax
