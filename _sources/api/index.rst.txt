API reference
=============

.. currentmodule:: ctxdist

Data access
-----------

.. autosummary::
   :toctree: generated

   Study
   Comparison
   results
   fetch_data
   find_data

Geometry of response clouds
---------------------------

.. autosummary::
   :toctree: generated

   geometry.pair_stats
   geometry.mean_pairwise
   geometry.L_logradius
   geometry.HE_pair
   geometry.n_clusters
   geometry.alignment
   geometry.centroid_dist
   geometry.cosdist
   geometry.unit

Inference
---------

.. autosummary::
   :toctree: generated

   inference.perm_tests
   inference.split_half_floor
   inference.spread_ratio_ci
   inference.resample_ci
   inference.energy_stat
   inference.mmd2_u
   inference.holm

Entity families and constraint checks
-------------------------------------

.. autosummary::
   :toctree: generated

   entities.family
   entities.designation
   entities.diversity
   entities.check_1b
   entities.check_2b
   entities.check_c2
   entities.check_mandate

Analyses of the study
---------------------

.. autosummary::
   :toctree: generated

   analysis.descriptors
   analysis.tests
   analysis.floors
   analysis.spread_table
   analysis.constraints
   analysis.diversity_vs_geometry
   analysis.consistency
   analysis.lengths

Figures
-------

.. autosummary::
   :toctree: generated

   plots.style
   plots.spread_forest
   plots.constraint_dumbbell
   plots.cloud_map
   plots.energy_by_kind
   plots.mds2

Data collection
---------------

.. automodule:: ctxdist.collect
   :no-members:

.. autosummary::
   :toctree: generated

   generate
   extract
   embed
