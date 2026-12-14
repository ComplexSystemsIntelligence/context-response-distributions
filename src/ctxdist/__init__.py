"""ctxdist: how context reshapes the distribution of LLM recommendations.

Repeated responses of a language model to the same question form a *response cloud* in
embedding space. ctxdist compares the cloud obtained with a bare question to the cloud
obtained when context is added: spread and local dispersion, two-sample tests against
permutation and split-half noise floors, entity-level diversity and explicit checks of
the constraints that the context states.
"""
from . import analysis, entities, geometry, inference, plots
from .entities import diversity, family
from .geometry import cosdist, mean_pairwise, pair_stats, unit
from .inference import holm, perm_tests, split_half_floor, spread_ratio_ci
from .study import EMBEDDERS, GENERATORS, Comparison, Study, fetch_data, find_data, results

__version__ = "1.0.0"

__all__ = ["Study", "Comparison", "results", "GENERATORS", "EMBEDDERS", "fetch_data", "find_data",
           "pair_stats", "perm_tests", "split_half_floor", "spread_ratio_ci", "holm",
           "unit", "cosdist", "mean_pairwise", "family", "diversity",
           "geometry", "inference", "entities", "analysis", "plots"]
