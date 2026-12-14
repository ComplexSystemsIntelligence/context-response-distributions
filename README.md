<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/context-response-distributions/main/docs/_static/banner.png" alt="ctxdist: how context reshapes the distribution of LLM recommendations"></p>

# How context shapes LLM recommendations

[![tests](https://github.com/ComplexSystemsIntelligence/context-response-distributions/actions/workflows/tests.yml/badge.svg)](https://github.com/ComplexSystemsIntelligence/context-response-distributions/actions/workflows/tests.yml)
[![docs](https://img.shields.io/badge/docs-method%20%2B%20gallery-285780)](https://complexsystemsintelligence.github.io/context-response-distributions)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25177185.svg)](https://doi.org/10.5281/zenodo.25177185)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ComplexSystemsIntelligence/context-response-distributions/blob/main/notebooks/context_response_distributions.ipynb)
[![code: MIT](https://img.shields.io/badge/code-MIT-009E73.svg)](LICENSE)
[![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-D55E00.svg)](https://creativecommons.org/licenses/by/4.0/)

Ask a language model the same engineering question forty times and you get forty answers that are
similar but not identical; in embedding space they form a **response cloud**. Adding context to the
question, such as requirements, a mandated product or notes unrelated to the task, moves this cloud
and changes its shape. **ctxdist** measures that change and reads it together with what the answers
actually recommend.

This repository holds the method, its Python implementation, the complete data and the results of
the article

> J. Abonyi, B. Nagy, Z. Süle. *How Context Shapes LLM Recommendations: An Embedding-Based Analysis of
> Response Distributions.* Journal of Intelligent Information Systems (2026).

**Documentation, method and example gallery:** https://complexsystemsintelligence.github.io/context-response-distributions

## The method

<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/context-response-distributions/main/docs/_static/method_pipeline.png" alt="From prompts to response clouds" width="100%"></p>

Each prompt (a bare question, or the same question with context) is answered 40 times. An extractor
reduces every answer to a structured record (material, method or sensor with its key property), the
records are embedded, and the baseline and contextual clouds are compared:

| | What it measures | How |
|---|---|---|
| **Spread ratio** $S_C/S_0$ | how varied the answers are | mean pairwise cosine dissimilarity, bootstrap interval |
| **Local dispersion** $G_L$, **MST entropy** $G_E$ | crowding and unevenness of the cloud | $k$-NN log-radius, minimum spanning tree |
| **Two-sample tests** | whether the distribution changed | energy distance, MMD, permutation tests, Holm adjustment |
| **Noise floors** | what sampling alone produces | split-half baseline contrasts |
| **Entity layer** | what is recommended | canonical families, diversity, self-consistency |
| **Constraint checks** | whether the answers satisfy the context | PREN ≥ 40, prediction intervals, Ex/IP67/4–20 mA, mandates |

## The study

Seven selection questions (bicycle frame, offshore heat-exchanger tube, hip implant stem, bearing-fault
detection, remaining useful life of a gas turbine, power-grid anomaly detection, vibration sensor for a
chemical plant), 19 prompts with informative, mandating and irrelevant contexts, and four generators
from three model families: Gemini 2.5 Flash, Claude Sonnet 5.5, Gemini 3.5 Flash Lite and Gemma 4 31B.
In total 2 920 answers and 45 baseline-versus-context comparisons.

## Results

<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/context-response-distributions/main/docs/_static/fig_spread_constraints.png" alt="Spread ratio and constraint satisfaction" width="100%"></p>

- **Context moves spread in both directions.** Of 28 informative comparisons, spread grew in 12, shrank
  in 5 and did not change detectably in 11. Every generator showed both directions, and the same task
  could move in opposite directions for different generators.
- **Constraint satisfaction rises regardless.** With context, all generators met the corrosion
  requirement of the heat-exchanger task and the interval, model and explanation requirements of the
  RUL task in 40 of 40 answers.
- **The distribution always moves.** The energy distance detected a change in all 45 comparisons;
  irrelevant notes moved it far less (0.021–0.108) than informative context (0.099–0.592).
- **The direction follows the baseline.** Every informative expansion started from a baseline in which
  one answer family held at least 85% of the answers; most contractions narrowed a varied baseline. The
  change in entity diversity tracks the spread ratio (Spearman 0.62).
- **Mandates separate the generators.** Asked to use a level switch for vibration monitoring, one
  generator always complied, one never did, and one complied while naming the conflict.

<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/context-response-distributions/main/docs/_static/fig_clouds.png" alt="Response clouds: expansion and contraction" width="100%"></p>

A compact response cloud is therefore not a sign of better answers: the package reports how the
distribution moved, how certain that is, and whether the answers meet the context, side by side.

## Installation and quick start

```bash
git clone https://github.com/ComplexSystemsIntelligence/context-response-distributions
cd context-response-distributions
pip install -e .
```

```python
import ctxdist as cd

s = cd.Study()                                      # prompts, answers, records, embeddings
print(s.prompt("2b__ctx"))
Vb, Vc = s.clouds("gemma-4-31b-it", "2b")           # baseline and contextual clouds, (40, 3072) each

q = cd.unit(s.question_embedding("2b"))
st = cd.pair_stats(q, Vb, Vc)                       # all descriptors
print("spread ratio", st["MPDc"] / st["MPDb"], cd.spread_ratio_ci(Vb, Vc))
print(cd.perm_tests(Vb, Vc))                        # energy, MMD, spread and log-radius tests

cd.analysis.constraints(s)                          # constraint checks for all generators
cd.plots.cloud_map(s, "gemini-2.5-flash", "2c")     # two-dimensional map of both clouds
```

With a plain `pip install git+https://github.com/ComplexSystemsIntelligence/context-response-distributions`,
call `cd.fetch_data()` once to download the data folder.

## Repository

| Path | Content |
|---|---|
| [`src/ctxdist/`](src/ctxdist) | the package: `geometry` (descriptors), `inference` (tests, floors, intervals), `entities` (families and constraint checks), `study` (data access), `analysis` (tables), `plots` (figures), `collect` (data collection) |
| [`data/`](data) | `study.json` (tasks, 19 prompts, comparisons, generators), and by generator: `responses/`, `records/`, `embeddings/gemini-embedding-001/`, `embeddings/bge-small-en-v1.5/` |
| [`notebooks/`](notebooks) | the reproduction notebook: full implementation in readable cells, every table and figure with outputs |
| [`results/`](results) | all result tables (CSV) |
| [`examples/`](examples) | the example gallery of the documentation |
| [`docs/`](docs) | the documentation site |
| [`tools/`](tools) | `reproduce_results.py` (all tables), `make_figures.py`, `make_notebook.py`, `make_brand.py` |
| [`collection/`](collection) | the pipeline notebook that collected the Gemini 2.5 Flash data |

Reproduce every table with `python tools/reproduce_results.py` (about ten minutes, no API key needed).
New data can be collected with `python -m ctxdist.collect generate|extract|embed <generator>` (needs
`GEMINI_API_KEY` and `ANTHROPIC_API_KEY`).

## Notes on the data

- Gemini 2.5 Flash was queried in June 2026. Since late 2026 the API alias `gemini-2.5-flash` is answered
  by `gemini-3.5-flash-lite`, so the archived responses are the only record of that configuration; the
  served model was run under its explicit name as a separate generator. The other generators were
  collected on 13–14 December 2026.
- Claude Sonnet 5.5 accepts only its default temperature; only answers that ended normally were kept.
- The prompts of the material and machine-learning tasks were reconstructed from the task descriptions
  of an earlier version of the study before any data were collected.

## Authors

János Abonyi, Barna Nagy and Zoltán Süle, University of Pannonia and HUN-REN–PE Process Engineering
Research Group, Veszprém, Hungary. All authors are members of the **Human- and Society-Centered
Artificial Intelligence Research Network, University of Pannonia**.

## Funding

This work was supported by the National Research, Development and Innovation Office (NKFIH) of Hungary
under grant ADVANCED_26 – 157695, and by the HUN-REN Hungarian Research Network through the HUN-REN–PE
Process Engineering Research Group.

## Citation and licence

Please cite the article and the archived release of this repository, https://doi.org/10.5281/zenodo.25177185 ([`CITATION.cff`](CITATION.cff)). Code: MIT. Data: CC BY 4.0;
the model outputs are shared for research reproducibility.
