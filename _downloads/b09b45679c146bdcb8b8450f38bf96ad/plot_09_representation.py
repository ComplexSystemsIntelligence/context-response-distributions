"""
Robustness to extraction and embedding
======================================

The spread result for Gemini 2.5 Flash recomputed on four other representations: entity-only
texts (E2: entity and grade or variant; E1: entity only), the records of an alternative
extractor (Claude Sonnet 5.5) and a second, open-source embedding model (bge-small-en-v1.5).
Colours mark the direction (Holm-adjusted spread test), numbers the spread ratio.
"""
import matplotlib.pyplot as plt
import numpy as np

import ctxdist as cd

cd.plots.style()
rb = cd.results("robustness_representation_gemini-2.5-flash")
R = rb.pivot(index="id", columns="representation", values="ratio")
D = rb.pivot(index="id", columns="representation", values="direction")
cols = ["records", "entity E2", "entity E1", "alternative extractor", "bge-small-en-v1.5"]
R, D = R[cols], D[cols]
code = {"expand": 1, "n.s.": 0, "contract": -1}
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.imshow(D.replace(code).values.astype(float), cmap="PuOr_r", vmin=-1.6, vmax=1.6, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, f"{R.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=20, ha="right")
ax.set_yticks(range(len(R)))
ax.set_yticklabels(R.index)
ax.grid(False)
ax.set_title("Spread ratio by representation (orange: expand, purple: contract)", loc="left")
plt.show()

# %%
# Agreement of the two extractors on the entity family of each record:
ag = cd.results("extractor_agreement_gemini-2.5-flash")
print(f"mean agreement {ag.agreement.mean():.2f} (range {ag.agreement.min():.2f}-{ag.agreement.max():.2f})")
