"""Summary figures for the README and the results page (docs/_static/fig_*.png and figures/)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ctxdist as cd  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "_static")
cd.plots.style()
s = cd.Study()
sp = cd.results("spread_all_generators")
cons = cd.results("constraints").set_index("Unnamed: 0")
dv = cd.results("entity_diversity_vs_spread")

# spread ratio and constraint satisfaction (Fig. 1 of the article)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.6), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.55))
cd.plots.spread_forest(sp, ax=ax)
ax.set_title("Context moves spread in both directions", loc="left")
cd.plots.constraint_dumbbell(cons, ax=bx)
bx.set_title("...while constraint satisfaction rises", loc="left")
fig.savefig(os.path.join(OUT, "fig_spread_constraints.png"), dpi=150)
fig.savefig(os.path.join(ROOT, "figures", "spread_and_constraints.png"), dpi=200)
fig.savefig(os.path.join(ROOT, "figures", "spread_and_constraints.pdf"))
plt.close(fig)

# expansion and contraction
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
cd.plots.cloud_map(s, "gemini-2.5-flash", "2b", ax=axs[0])
axs[0].set_title("2b remaining useful life: context spreads", loc="left")
cd.plots.cloud_map(s, "gemini-2.5-flash", "2c", ax=axs[1])
axs[1].set_title("2c grid anomalies: context focuses", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_clouds.png"), dpi=150)
plt.close(fig)

# energy distance by kind of context and entity diversity vs spread
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw=dict(wspace=0.75))
cd.plots.energy_by_kind(sp, ax=ax)
ax.set_title("Irrelevant context moves the distribution least", loc="left")
for g in cd.plots.GEN_COLOURS:
    d = dv[dv.generator == g]
    bx.scatter(d.dH, np.exp(d.log_ratio), color=cd.plots.GEN_COLOURS[g], s=30, edgecolor="white", label=cd.plots.GEN_LABELS[g])
bx.set_yscale("log", base=2)
bx.axhline(1, color="0.4", lw=0.8, ls="--")
bx.axvline(0, color="0.4", lw=0.8, ls="--")
bx.set_xlabel("change in family entropy (bits)")
bx.set_ylabel("spread ratio")
bx.set_title("Spread follows entity diversity", loc="left")
fig.savefig(os.path.join(OUT, "fig_energy_entities.png"), dpi=150)
plt.close(fig)
print("figures written")
