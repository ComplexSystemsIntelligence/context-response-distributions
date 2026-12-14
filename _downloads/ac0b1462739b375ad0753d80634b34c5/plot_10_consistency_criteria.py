"""
Consistency is not usefulness
=============================

Self-consistency (agreement on one answer) and embedding consistency (1 - spread) are common
proxies for reliability. For the sensor prompts they rank the contexts differently from the
constraint checks: mandates win on agreement whether or not the mandated product fits, and an
irrelevant context often looks more consistent than the informative requirements C2.
"""
import matplotlib.pyplot as plt
import numpy as np

import ctxdist as cd

cd.plots.style()
cs = cd.results("consistency_criteria")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
conds = ["C1", "C2", "C3", "C5", "C4", "C6", "C7"]
for ax, col, lab in [(axs[0], "agreement", "family agreement"), (axs[1], "emb_consistency", "embedding consistency")]:
    for j, g in enumerate(cd.plots.GEN_COLOURS):
        d = cs[cs.generator == g].set_index("condition").reindex(conds)
        ax.bar(np.arange(len(conds)) + (j - 1.5) * 0.2, d[col], 0.2, color=cd.plots.GEN_COLOURS[g],
               label=cd.plots.GEN_LABELS[g])
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_title(lab, loc="left")
axs[0].legend(fontsize=8, ncol=2)
plt.show()

# %%
cs.pivot(index="condition", columns="generator", values=["agreement", "emb_consistency", "J05"]).round(3).reindex(conds)
