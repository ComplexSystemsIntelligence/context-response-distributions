"""
Descriptors of a pair of clouds
===============================

:func:`ctxdist.pair_stats` computes every descriptor of a baseline and a contextual cloud:
question similarity :math:`A`, spread :math:`S`, local log-radius :math:`L`, MST edge entropy
:math:`H_E`, DBSCAN cluster count :math:`K` and the relative changes.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ctxdist as cd

cd.plots.style()
s = cd.Study()
g = "gemini-2.5-flash"
q = cd.unit(s.question_embedding("2b"))
Vb, Vc = s.clouds(g, "2b")
st = cd.pair_stats(q, Vb, Vc, qc=s.prompt_embedding("2b__ctx"))
pd.Series(st).round(4).to_frame("2b")

# %%
# The spread ratio :math:`\rho_S = S_C/S_0` is the most direct summary: above 1 the answers
# became more varied, below 1 more similar.
print(f"spread ratio = {st['MPDc'] / st['MPDb']:.2f}")

# %%
# The local log-radius needs care. Identical records have zero distance, so a cloud with many
# duplicates is dominated by the guard :math:`\log\delta`. In task 1b only 13 of the 40
# baseline records are distinct, and the gain :math:`G_L` swings with :math:`\delta`, while
# the spread does not depend on it.
q1 = cd.unit(s.question_embedding("1b"))
B, C = s.clouds(g, "1b")
deltas = [1e-10, 1e-8, 1e-6, 1e-4, 1e-3]
gl = [cd.pair_stats(q1, B, C, delta=d)["GL"] for d in deltas]
print("distinct baseline records:", len({r["_core"] for r in s.records(g, "1b__base")}))
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(deltas, gl, "o-", color="#285780")
ax.set_xscale("log")
ax.set_xlabel(r"guard $\delta$")
ax.set_ylabel(r"$G_L$ (task 1b)")
ax.set_title("Local dispersion depends on the guard when records repeat", loc="left")
plt.show()

# %%
# Nearest-neighbour distances of the two clouds of 1b: the baseline has a mass at zero.
Db, Dc = cd.cosdist(cd.unit(B)), cd.cosdist(cd.unit(C))
fig, ax = plt.subplots(figsize=(5, 3))
bins = np.linspace(0, max(np.sort(Db, 1)[:, 5].max(), np.sort(Dc, 1)[:, 5].max()), 25)
ax.hist(np.sort(Db, 1)[:, 5], bins=bins, color=cd.plots.BASE_COLOUR, alpha=0.8, label="baseline")
ax.hist(np.sort(Dc, 1)[:, 5], bins=bins, color=cd.plots.CTX_COLOUR, alpha=0.6, label="with context")
ax.set_xlabel("distance to the 5th neighbour")
ax.legend()
plt.show()
