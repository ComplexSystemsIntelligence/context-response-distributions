"""
Context moves spread in both directions
=======================================

Spread ratio :math:`S_C/S_0` with its 95% bootstrap interval for every generator and
comparison. Filled markers: the Holm-adjusted permutation test of the spread change is
significant; open markers: it is not. The table is ``results/spread_all_generators.csv``
(recompute it with :func:`ctxdist.analysis.spread_table`).
"""
import matplotlib.pyplot as plt
import pandas as pd

import ctxdist as cd

cd.plots.style()
sp = cd.results("spread_all_generators")
fig, ax = plt.subplots(figsize=(7, 6))
cd.plots.spread_forest(sp, ax=ax)
ax.set_title("Spread ratio, context / baseline", loc="left")
plt.show()

# %%
# Directions of the 28 informative comparisons (six tasks and C2, four generators):
info = sp[sp.id.isin(cd.analysis.INFORMATIVE)]
pd.crosstab(info.generator, info.direction, margins=True)

# %%
# The energy distance detects a change of the distribution in every comparison, including
# those in which the spread did not move:
print("comparisons:", len(sp), "| energy test significant after Holm:", int((sp.p_energy_holm < 0.05).sum()))
sp.pivot(index="id", columns="generator", values="ratio").round(2).loc[[i for i, _ in cd.plots.ORDER]]
