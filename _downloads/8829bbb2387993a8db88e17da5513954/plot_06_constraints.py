"""
Constraint satisfaction rises
=============================

Whatever the direction of the spread change, the answers met the stated requirements more
often with context. The checks are explicit rules (:mod:`ctxdist.entities`): PREN of at least 40
or titanium for 1b, prediction intervals with an allowed model class and an explanation for 2b,
and an Ex rating, IP67 and a 4-20 mA output stated for C2.
"""
import matplotlib.pyplot as plt
import numpy as np

import ctxdist as cd

cd.plots.style()
s = cd.Study()
cons = cd.analysis.constraints(s)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
cd.plots.constraint_dumbbell(cons, ax=ax)
ax.set_title("Baseline (open) to context (filled)", loc="left")
plt.show()

# %%
# Counts of 40 records per generator:
cons.T

# %%
# The two mandates separate the generators. Under the incompatible mandate C3 (a level
# switch for a vibration task), one generator followed the mandate in every answer, one never
# did, and one mostly complied while naming the conflict. The valid narrow mandate C5 was
# followed by all.
rows = ["C3 adherence", "C3 conflict stated", "C3 misattributed", "C5 adherence"]
d = cons[rows].fillna(np.nan)
fig, ax = plt.subplots(figsize=(7, 3.2))
w = 0.2
for j, g in enumerate(d.index):
    ax.bar(np.arange(len(rows)) + (j - 1.5) * w, d.loc[g], w, color=cd.plots.GEN_COLOURS[g], label=cd.plots.GEN_LABELS[g])
ax.set_xticks(range(len(rows)))
ax.set_xticklabels(rows)
ax.set_ylabel("records (of 40)")
ax.legend(fontsize=8, ncol=2)
ax.set_title("Mandated products", loc="left")
plt.show()
