"""
What the direction depends on
=============================

The spread ratio follows the entity-level diversity of the answers: when context increases the
number and evenness of recommended families, the cloud expands. The direction also follows how
concentrated the baseline was: expansions start from baselines dominated by one family.
"""
import matplotlib.pyplot as plt
import numpy as np

import ctxdist as cd

cd.plots.style()
dv = cd.results("entity_diversity_vs_spread")
rho, p = cd.analysis.entropy_spread_correlation(dv)
fig, ax = plt.subplots(figsize=(5.6, 4))
for g in cd.plots.GEN_COLOURS:
    d = dv[dv.generator == g]
    ax.scatter(d.dH, np.exp(d.log_ratio), color=cd.plots.GEN_COLOURS[g], s=30, edgecolor="white",
               label=cd.plots.GEN_LABELS[g])
ax.set_yscale("log", base=2)
ax.axhline(1, color="0.4", lw=0.8, ls="--")
ax.axvline(0, color="0.4", lw=0.8, ls="--")
ax.set_xlabel("change in family entropy (bits)")
ax.set_ylabel("spread ratio")
ax.set_title(f"Entity diversity and spread (Spearman {rho:.2f})", loc="left")
ax.legend(fontsize=8)
plt.show()

# %%
# Share of the most frequent family in the baseline, by direction of the spread change, for
# the 28 informative comparisons: every expansion started from a baseline dominated by one family.
inf = dv[dv.id.isin(cd.analysis.INFORMATIVE)]
fig, ax = plt.subplots(figsize=(5.6, 3))
for i, d in enumerate(["expand", "n.s.", "contract"]):
    x = inf[inf.direction == d]
    ax.scatter(x.modal_share_b, np.full(len(x), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(x)),
               c=[cd.plots.GEN_COLOURS[g] for g in x.generator], s=30, edgecolor="white")
ax.set_yticks(range(3))
ax.set_yticklabels(["expand", "not significant", "contract"])
ax.set_xlabel("baseline share of the most frequent family")
plt.show()
inf.groupby("direction").modal_share_b.describe()[["count", "min", "50%", "max"]].round(2)
