Method
======

.. image:: _static/method_pipeline.png
   :alt: From prompts to response clouds
   :class: fc-figure

Response clouds
---------------

A prompt is either the bare question :math:`Q` or the composition
``Context: C Question: Q``. Each generator answers every prompt :math:`N = 40` times at
temperature 1 (Claude Sonnet 5.5 at its default temperature). An extractor reduces each
free-text answer to a structured record defined by a schema of the task: material, grade and
key property for materials; algorithm, variant and rationale for machine-learning methods;
sensor type and key specification for sensors. The record text, rather than the full answer,
is embedded, so that the comparison concerns what was recommended and not how verbosely.
The 40 unit vectors of one prompt form the cloud :math:`V`; a comparison pairs the baseline
cloud :math:`V_0` with the contextual cloud :math:`V_C` of the same task and generator.

Descriptors of a cloud
----------------------

All descriptors use cosine dissimilarity :math:`d(u,v) = 1 - u^\top v` on re-normalised
vectors in double precision (:mod:`ctxdist.geometry`).

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Descriptor
     - Definition
     - Reading
   * - Spread :math:`S`
     - mean pairwise dissimilarity :math:`\frac{2}{n(n-1)}\sum_{i<j} d(v_i, v_j)`
     - how different the answers are; the spread ratio :math:`\rho_S = S_C/S_0` is the main summary
   * - Local log-radius :math:`L`
     - :math:`\frac1n \sum_i \log\big(r_k(v_i) + \delta\big)`, :math:`r_k` the distance to the
       :math:`k`-th neighbour (:math:`k=5`)
     - local crowding; :math:`G_L = (L_0 - L_C)/|L_0|` is positive for contraction
   * - MST entropy :math:`H_E`
     - entropy of the edge lengths of the minimum spanning tree on common bins
     - unevenness of the cloud; :math:`G_E = (H_0 - H_C)/H_0`
   * - Question similarity :math:`A`
     - mean cosine similarity of the answers to the bare question
     - topical alignment; :math:`G_A = (A_C - A_0)/A_0`
   * - Clusters :math:`K`
     - DBSCAN clusters with :math:`\varepsilon` set to the mean :math:`k`-th neighbour distance
     - number of distinct answer groups

The composite scores :math:`C_{0.5} = 0.5\,G_L + 0.5\,G_E` and :math:`J_{0.5} = G_A + 0.5\,C_{0.5}`
reward contraction and alignment. They are reported for comparison with consistency-based
criteria, not as measures of answer quality.

.. note::

   Identical records have zero distance, so the local log-radius is dominated by the
   guard :math:`\log\delta` when a cloud contains many duplicates. The spread ratio has no
   such guard; :doc:`auto_examples/01_method/plot_03_descriptors` shows the effect.

Inference
---------

Forty answers per prompt give a noisy picture of a distribution, so every comparison is
calibrated (:mod:`ctxdist.inference`).

- **Two-sample tests.** Label-permutation tests (2000 permutations) of the energy distance
  and of the squared maximum mean discrepancy (Gaussian kernel, median heuristic) ask whether
  the two clouds come from the same distribution. A two-sided permutation test of
  :math:`S_C - S_0` asks whether the spread changed.
- **Multiplicity.** P-values are Holm-adjusted within the comparisons of each generator.
- **Noise floor.** Random 20/20 splits of the baseline give the spread differences that
  sampling alone produces; their 95th percentile is the split-half floor.
- **Intervals.** The spread ratio carries a percentile bootstrap interval (2000 replicates,
  clouds resampled independently); subsampling without replacement checks sign stability.

Reading the records
-------------------

Geometry says how the distribution moved, not whether the answers improved. The entity layer
(:mod:`ctxdist.entities`) maps each record to a canonical family with ordered, auditable regular
expressions (for example *super duplex stainless steel*, *quantile regression forest*,
*SKF*), and summarises a cloud by family entropy, modal share and self-consistency. Explicit
checks then test what the context demanded:

- **1b heat-exchanger tube**: nominal PREN of at least 40 or titanium (NORSOK M-001 seawater service);
- **2b remaining useful life**: prediction intervals, an allowed model class and an explanation;
- **C2 sensor requirements**: Ex rating, IP67 and a 4–20 mA output stated in the answer;
- **C3 and C5 mandates**: adherence to the mandated product, and for the incompatible
  mandate C3 (a vibrating-fork level switch) whether the answer recognises the conflict.

Interpretation
--------------

A smaller cloud means the generator gives more similar answers, which is not the same as
better ones. A requirement can rule out a popular default and open a wider set of valid options
(spread grows), or narrow a varied baseline to one suitable class (spread shrinks); in both
cases constraint satisfaction can rise. The package therefore reports the distributional
change, its uncertainty and the constraint checks side by side.
