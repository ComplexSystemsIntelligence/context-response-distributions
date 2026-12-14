"""
Response clouds: expansion and contraction
==========================================

Each answer is a point in a 3072-dimensional embedding space. A two-dimensional map by
classical multidimensional scaling of the cosine dissimilarities shows how a context moves
the cloud. The labels name the most frequent entity families of each cloud (with counts).

In task 2b (remaining useful life of a gas turbine), the baseline answers are nearly all
LSTM networks. The context asks for prediction intervals, a small data set and explainable
models; the answers move to several valid model classes and the cloud **expands**.
"""
import matplotlib.pyplot as plt

import ctxdist as cd

cd.plots.style()
s = cd.Study()
fig, ax = plt.subplots(figsize=(6.4, 5))
cd.plots.cloud_map(s, "gemini-2.5-flash", "2b", ax=ax)
plt.show()

# %%
# In task 2c (anomaly detection in a power grid), the baseline answers are spread over many
# method families. The context (unlabelled streaming data, interpretability) narrows them to a
# few suitable detectors and the cloud **contracts**.
fig, ax = plt.subplots(figsize=(6.4, 5))
cd.plots.cloud_map(s, "gemini-2.5-flash", "2c", ax=ax)
plt.show()

# %%
# The same comparison for every generator: the direction is not a property of the task alone.
fig, axs = plt.subplots(2, 2, figsize=(10, 8.4))
for ax, g in zip(axs.flat, s.generators):
    cd.plots.cloud_map(s, g, "1b", ax=ax, annotate=2)
fig.tight_layout()
plt.show()
