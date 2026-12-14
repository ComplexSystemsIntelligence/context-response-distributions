# How context shapes LLM recommendations: data and code

This repository contains the data and code for the article

> J. Abonyi, B. Nagy, Z. Süle. *How Context Shapes LLM Recommendations: An Embedding-Based Analysis of Response Distributions.* Journal of Intelligent Information Systems (revised manuscript, December 2026).

The study samples repeated recommendations from large language models for engineering selection questions (materials, machine-learning methods, vibration sensors), with and without added context, reduces every response to a structured record, embeds the records, and compares the baseline and contextual response clouds with spread, local-dispersion and two-sample statistics, calibrated against permutation and split-half noise floors and read together with explicit constraint checks.

## Contents

| Path | Content |
|---|---|
| `data/original/` | Original experiment (Gemini 2.5 Flash, June 2026): `responses_raw.json` (640 completions), `responses_extracted.json` (structured records; `_core` is the embedded text), `embeddings.npz` (gemini-embedding-001, 3072-d; `resp__<condition>`, `anchor__<task>`), `manifest.json` (configuration, verbatim prompts, schemas), and the original Colab pipeline notebook. |
| `data/revision/` | Revision data (13–14 December 2026): `conditions_v2.json` (all 19 prompts and schemas), `raw_<generator>.json` and `ext_<generator>.json` for Claude Sonnet 5.5, Gemma 4 31B and Gemini 3.5 Flash Lite, `extalt_claude_on_gemini.json` (alternative extraction of the original responses), `embeddings_v2.npz` (records, entity-only texts E1/E2, alternative-extractor records, composed prompts), `embeddings_bge_small_orig.npz` (second embedding backend), `collect.log`. |
| `data/revision/superseded/` | A first Claude Sonnet 5.5 run with a 1500-token output limit, in which many answers were truncated. It is kept for transparency and not used in the article. |
| `code/run_collect.py` | Data collection: generation, extraction and embedding (requires `GEMINI_API_KEY` and `ANTROPHIC_API_KEY`). |
| `code/ctxgeom.py` | Geometric descriptors, permutation tests, split-half floor, resampling, Holm adjustment. |
| `code/entities.py` | Canonical entity families, diversity indices and the constraint checks. |
| `notebooks/reproduce_analysis.ipynb` | Reproduces the tables and Fig. 1 of the article from the archived data, with outputs shown. |
| `results/` | CSV tables produced by the analysis. |
| `figures/` | Fig. 1 of the article. |

## Reproducing the results

```bash
pip install numpy scipy scikit-learn pandas matplotlib jupyter
jupyter notebook notebooks/reproduce_analysis.ipynb
```

The notebook also runs in Google Colab. No API key is needed for the analysis. The full run takes about ten minutes.

## Notes on the data

- Prompts of tasks 1a–2c were reconstructed from the descriptions of an earlier version of the study before the original data were collected; the sensor prompts C1–C4 are those of that version; C5–C7 were added in the revision.
- On 13 December 2026, requests to the Gemini API alias `gemini-2.5-flash` returned the model version `gemini-3.5-flash-lite`. The original generator can therefore no longer be queried, and the archived responses are the reproducible record of its behaviour. The currently served model was run under its explicit name as a separate configuration, and it also extracted all new responses.
- Claude Sonnet 5.5 accepts only its default sampling temperature; only responses that ended normally (`stop_reason == "end_turn"`) were kept.
- Empty records (non-answers) were embedded as "No recommendation".

## Affiliations

All authors are members of the Human- and Society-Centered Artificial Intelligence Research Network, University of Pannonia, Veszprém, Hungary.

## Funding

This work was supported by the National Research, Development and Innovation Office (NKFIH) of Hungary under grant ADVANCED_26 – 157695, and by the HUN-REN Hungarian Research Network through the HUN-REN–PE Process Engineering Research Group.

## License

Code: MIT License. Data: CC BY 4.0. Model outputs are included for research reproducibility.

## Citation

Please cite the article and this repository (see `CITATION.cff`).
