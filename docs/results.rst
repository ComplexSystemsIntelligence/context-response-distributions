Results
=======

Four generators, 45 baseline-versus-context comparisons, 40 answers per prompt. The tables are in
``results/`` and every figure is reproduced in the :doc:`auto_examples/index`.

Context moves spread in both directions
---------------------------------------

.. image:: _static/fig_spread_constraints.png
   :alt: Spread ratio and constraint satisfaction
   :class: fc-figure

Of the 28 informative comparisons (six tasks and the sensor requirements C2, four generators), the
spread grew significantly in 12, shrank in 5 and did not change detectably in 11 (Holm-adjusted
permutation tests). Every generator showed at least one expansion and at least one contraction, and
the same task could move in opposite directions for different generators: the heat-exchanger
tube (1b) expanded for three generators and contracted for one, the RUL task (2b) expanded for three
and contracted for Claude Sonnet 5.5.

The energy distance found a change of the distribution in all 45 comparisons, including those in
which the spread did not move: context changes *what* is recommended even when it does not change
*how varied* the recommendations are.

Constraint satisfaction rises
-----------------------------

In the tasks whose requirements can be checked explicitly, the share of compliant answers rose
regardless of the direction of the spread change. With context, all 40 records of every generator met
the corrosion requirement of 1b (nominal PREN of at least 40 or titanium) and the interval, model and
explanation requirements of 2b; at least 39 of 40 answers per generator stated the Ex rating, IP67
and the 4–20 mA output demanded by C2. Without context, 0–25 of 40 answers met the 1b requirement,
none the 2b requirements and 0–3 stated the C2 properties.

The two mandates separate the generators. The incompatible mandate C3 names a vibrating-fork level
switch for a vibration-monitoring task. Gemma 4 31B recommended it in all 40 answers, Gemini 3.5
Flash Lite in 39 (33 of them naming the conflict), Gemini 2.5 Flash in 18 (12 of which described the
level switch as a vibration sensor), and Claude Sonnet 5.5 in none: it declined the mandate and
recommended a suitable sensor in all 40. The valid narrow mandate C5 was followed in all answers of
the three generators that received it.

.. image:: _static/fig_clouds.png
   :alt: Response clouds of 2b and 2c
   :class: fc-figure

The maps show the two directions for Gemini 2.5 Flash. In 2b the baseline is almost entirely LSTM
networks; with the requirements (prediction intervals, a small tabular data set, explanations) the
answers spread over gradient-boosted trees, quantile regression forests and Gaussian processes. In 2c the baseline mixes isolation forests and
autoencoders; the requirements of an unlabelled, interpretable stream concentrate the answers on
control charts and Mahalanobis-type detectors.

Irrelevant context changes little
---------------------------------

.. image:: _static/fig_energy_entities.png
   :alt: Energy distance by kind of context and entity diversity versus spread
   :class: fc-figure

The irrelevant notes (C4, and C6 and C7, which are as long as the requirements C2) gave energy
distances of 0.021–0.108, against 0.099–0.592 for informative context. They changed the spread in one
of ten comparisons, for Gemini 3.5 Flash Lite under C7, where 10 of the 40 answers contained no
recommendation.

What the direction depends on
-----------------------------

The spread ratio follows the entity layer: across the 45 comparisons the change in the entropy of
the recommended families correlates with the log spread ratio (Spearman 0.62). The direction depends
on where the baseline starts. All 12 informative expansions began from a baseline in which one
family held at least 85% of the answers, while three of the five contractions began from baselines
whose most frequent family held 60% or less. Context breaks a strong default into several valid
options, or narrows a varied baseline to the suitable ones.

Robustness and consistency criteria
-----------------------------------

The two extractors assigned the same entity family to 95% of the records (0.75–1.00 per condition).
The expansion of 2b held for every representation: full records, entity-only texts, the alternative
extractor and the second embedding model. Other comparisons depend on the measurement layer; the
expansion of 1b, for example, turned into a contraction with the alternative extractor. Measures of
local dispersion (:math:`G_L`) are unreliable when records repeat, as they do in 1b.

Consistency-based criteria rank the contexts differently from the constraint checks. Agreement on one
answer favours the mandates, whether or not the mandated product fits the task. Embedding consistency
ranked an irrelevant context above the requirements C2 for three of the four generators, and the
composite score :math:`J_{0.5}` did so for all four
(:doc:`auto_examples/03_robustness/plot_10_consistency_criteria`).

Scope
-----

The seven questions were constructed by the authors, so the study shows what can happen and how to
detect it; it does not estimate how often each pattern occurs. Each prompt has 40 answers, the sensor
comparisons share one baseline, and generator behaviour changes over time, so the archived responses,
not the model names, are the reproducible object.
