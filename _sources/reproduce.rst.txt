Reproducing the results
=======================

Notebook
--------

The notebook ``notebooks/context_response_distributions.ipynb`` contains the complete
implementation in readable cells (descriptors, tests, entity families and constraint checks)
and recomputes every table and figure of the article from the archived data, with the outputs
shown. It runs locally or in Google Colab, where its first cell fetches the data.

.. image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/ComplexSystemsIntelligence/context-response-distributions/blob/main/notebooks/context_response_distributions.ipynb
   :alt: Open in Colab

The archived release is `doi:10.5281/zenodo.25177185 <https://doi.org/10.5281/zenodo.25177185>`_.

A full run (2000 permutations and 2000 bootstrap replicates per comparison) takes about ten
minutes on a laptop. No model API is called.

Script
------

The same tables, computed with the package:

.. code-block:: bash

   python tools/reproduce_results.py      # writes results/*.csv

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Table
     - Content
   * - ``spread_all_generators.csv``
     - spread ratio with interval, spread and energy tests, :math:`G_L`, :math:`G_E`, :math:`J_{0.5}` for all 45 comparisons
   * - ``descriptors_and_tests_<generator>.csv``
     - every descriptor, test statistic, p-value and noise floor of a generator
   * - ``constraints.csv``
     - counts of records that meet the stated constraints, and mandate outcomes
   * - ``entity_diversity_vs_spread.csv``
     - entity families, entropy and modal share next to the spread ratio
   * - ``consistency_criteria.csv``
     - family agreement, embedding consistency and :math:`J_{0.5}` for the sensor prompts
   * - ``robustness_representation_gemini-2.5-flash.csv``
     - the spread result for entity-only texts, the alternative extractor and bge-small
   * - ``sensitivity_local_dispersion_gemini-2.5-flash.csv``
     - :math:`G_L` for :math:`k`, :math:`\delta` and unique records
   * - ``bootstrap_intervals_gemini-2.5-flash.csv``
     - percentile intervals of all descriptor changes
   * - ``extractor_agreement_gemini-2.5-flash.csv``
     - agreement of the two extractors on entity families
   * - ``lengths.csv``
     - prompt and response lengths

Collecting new data
-------------------

``ctxdist.collect`` runs the pipeline on new generators or prompts: add the generator or the
condition to ``data/study.json`` and run

.. code-block:: bash

   python -m ctxdist.collect generate <generator>
   python -m ctxdist.collect extract <generator>
   python -m ctxdist.collect embed <generator>

Each stage is resumable and logs to ``data/collection.log``.
