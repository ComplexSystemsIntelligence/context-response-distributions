"""
Two-sample tests and noise floors
=================================

Forty answers per prompt give a noisy picture of a distribution. Label-permutation tests ask
whether two clouds differ more than random relabelling would produce; the split-half floor
shows how much the spread changes between two halves of the same baseline.
"""
import matplotlib.pyplot as plt
import numpy as np

import ctxdist as cd
from ctxdist.inference import _euclid, energy_stat

cd.plots.style()
s = cd.Study()
g = "gemini-2.5-flash"

# %%
# Energy distance and its permutation null for the informative context C2 and the irrelevant
# context C4 (500 permutations here; the study uses 2000).
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
rng = np.random.default_rng(0)
for ax, cid in zip(axs, ["C2", "C4"]):
    Vb, Vc = s.clouds(g, cid)
    P = cd.unit(np.vstack([Vb, Vc]))
    E = _euclid(P)
    obs = energy_stat(E, 40)
    null = [energy_stat(E[np.ix_(i, i)], 40) for i in (rng.permutation(80) for _ in range(500))]
    ax.hist(null, bins=30, color="#C9D6E3")
    ax.axvline(obs, color=cd.plots.CTX_COLOUR, lw=2)
    ax.set_title(f"{cid}: energy distance {obs:.3f}", loc="left")
    ax.set_xlabel("energy distance under relabelling")
plt.show()

# %%
# Both contexts change the distribution, but the irrelevant one far less. The spread test and
# the split-half floor tell whether the *spread* moved:
for cid in ["C2", "C3", "C4"]:
    Vb, Vc = s.clouds(g, cid)
    t = cd.perm_tests(Vb, Vc, n_perm=500)
    f = cd.split_half_floor(Vb, Vc, R=300)
    print(f"{cid}: dS = {t['dMPD']:+.4f}, p = {t['p_dMPD']:.3f}; split-half floor = {f['floor_dMPD_95']:.4f}; "
          f"share of 20/20 contrasts above the floor = {f['frac_dMPD_above_floor']:.2f}")

# %%
# The spread ratio with a bootstrap interval:
for cid in ["2b", "2c", "C4"]:
    lo, hi = cd.spread_ratio_ci(*s.clouds(g, cid), B=500)
    Vb, Vc = s.clouds(g, cid)
    S0, SC = cd.mean_pairwise(cd.cosdist(cd.unit(Vb))), cd.mean_pairwise(cd.cosdist(cd.unit(Vc)))
    print(f"{cid}: spread ratio {SC / S0:.2f}  [{lo:.2f}, {hi:.2f}]")
