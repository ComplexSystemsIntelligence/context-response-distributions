"""
Irrelevant context changes little
=================================

The irrelevant notes C4, C6 and C7 (two of them as long as the informative context C2) moved
the distribution far less than informative context, and rarely changed the spread.
"""
import matplotlib.pyplot as plt

import ctxdist as cd

cd.plots.style()
sp = cd.results("spread_all_generators")
fig, ax = plt.subplots(figsize=(6.4, 3.4))
cd.plots.energy_by_kind(sp, ax=ax)
ax.set_title("Energy distance between baseline and context", loc="left")
plt.show()

# %%
irr = sp[sp.kind.str.startswith("irrelevant")]
print(f"informative energy distance: {sp[sp.kind == 'informative'].energy.min():.3f}-{sp[sp.kind == 'informative'].energy.max():.3f}")
print(f"irrelevant energy distance:  {irr.energy.min():.3f}-{irr.energy.max():.3f}")
irr[["generator", "id", "ratio", "ratio_lo", "ratio_hi", "direction"]].round(2)
