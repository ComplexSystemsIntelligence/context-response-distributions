"""Build notebooks/context_response_distributions.ipynb from the package sources.

The implementation cells are the modules of ``src/ctxdist`` verbatim (without the
package-relative imports), so the notebook shows exactly the code the package runs.
Execute it afterwards (Jupyter, Colab or ``jupyter nbconvert --execute``).
"""
import os
import re

import nbformat as nbf

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "src", "ctxdist")
REPO = "ComplexSystemsIntelligence/context-response-distributions"


def module(name):
    s = open(os.path.join(SRC, f"{name}.py"), encoding="utf-8").read()
    s = re.sub(r"^from \.[a-z_]+ import \([^)]*\)\n", "", s, flags=re.M)
    s = re.sub(r"^from \.[a-z_]+ import .*\n", "", s, flags=re.M)
    s = s.replace("_HERE = os.path.dirname(os.path.abspath(__file__))", "_HERE = os.getcwd()")
    return s.strip() + "\n"


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = """import os, sys
if not os.path.exists('data/study.json'):
    if os.path.exists('../data/study.json'):
        os.chdir('..')
    else:   # Google Colab or a fresh environment: fetch the repository with its data
        !git clone -q --depth 1 https://github.com/REPO ctxdist-repo
        os.chdir('ctxdist-repo')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30); pd.set_option('display.precision', 3)
print('working directory:', os.getcwd())""".replace("REPO", REPO)

cells = [
    md(f"""# How context shapes LLM recommendations

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/notebooks/context_response_distributions.ipynb)
[![docs](https://img.shields.io/badge/docs-method%20%2B%20gallery-285780)](https://complexsystemsintelligence.github.io/context-response-distributions)

This notebook contains the complete implementation of the analysis and recomputes the results of the article
*How Context Shapes LLM Recommendations: An Embedding-Based Analysis of Response Distributions*
(J. Abonyi, B. Nagy, Z. Süle, Journal of Intelligent Information Systems) from the archived data:
2 920 answers of four generators to 19 prompts, their structured records and embeddings. No model API is called.

![pipeline](https://raw.githubusercontent.com/{REPO}/main/docs/_static/method_pipeline.png)

The first cell fetches the repository when the data are not present (as in Colab). A full run, with 2000 permutations
and 2000 bootstrap replicates per comparison, takes about ten minutes."""),
    code(SETUP),
    md("""## 1. Geometry of response clouds

A response cloud is the set of 40 record embeddings of one generator for one prompt. The descriptors use cosine
dissimilarity on re-normalised vectors in double precision: question similarity $A$, spread $S$ (mean pairwise
dissimilarity), local log-radius $L$, MST edge entropy $H_E$ and the DBSCAN cluster count $K$. `pair_stats` computes
all of them for a baseline and a contextual cloud, with the relative changes $G_A$, $G_L$, $G_E$ and the composites."""),
    code(module("geometry")),
    md("""## 2. Inference

Label-permutation tests of the energy distance, MMD, the spread change and the log-radius change; the split-half
noise floor; bootstrap intervals of the spread ratio and of all descriptor changes; Holm adjustment."""),
    code(module("inference")),
    md("""## 3. Entity families, diversity and constraint checks

Records are mapped to canonical families by ordered regular expressions (the first matching rule wins). The checks
test what each context demanded: PREN ≥ 40 or titanium (1b), prediction intervals, an allowed model class and an
explanation (2b), Ex rating, IP67 and 4–20 mA (C2), and adherence to the mandated products (C3, C5)."""),
    code(module("entities")),
    md("""## 4. The study data

`study.json` describes the tasks, the 19 prompts, the comparisons and the generators; responses, records and
embeddings are stored by generator (`data/responses`, `data/records`, `data/embeddings/<model>`)."""),
    code(module("study")),
    code("""s = Study()
print(s)
pd.DataFrame([dict(condition=k, task=c['task'], kind=c['kind'], words=c['prompt_words'], prompt=c['prompt'][:90] + '...')
              for k, c in s.conditions.items()]).set_index('condition')"""),
    code("""pd.DataFrame({g: dict(label=c['label'], provider=c['provider'], temperature=c['temperature'], collected=c['collected'],
                      prompts=len(c['conditions']), extractor=c['extractor']) for g, c in s.meta['generators'].items()}).T"""),
    md("""## 5. Analyses and figures

The analysis functions turn the descriptors, tests and checks into tables; the plotting functions draw the figures."""),
    code(module("analysis")),
    code(module("plots")),
    md("""## 6. Two response clouds

Classical MDS of the pooled cosine dissimilarities. In 2b the context breaks a uniform LSTM baseline into several valid
model classes (expansion); in 2c it narrows a varied baseline to a few suitable detectors (contraction)."""),
    code("""style()
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
cloud_map(s, 'gemini-2.5-flash', '2b', ax=axs[0]); cloud_map(s, 'gemini-2.5-flash', '2c', ax=axs[1])
fig.tight_layout(); plt.show()"""),
    md("""## 7. Descriptors, tests and noise floors for Gemini 2.5 Flash"""),
    code("""G0 = 'gemini-2.5-flash'
d0, t0, f0 = descriptors(s, G0), tests(s, G0), floors(s, G0)
uniq = lambda k: len({r['_core'] for r in s.records(G0, k)})
ci = {c.id: spread_ratio_ci(*s.clouds(G0, c.id)) for c in s.comparisons(G0)}
T = pd.DataFrame({
    'unique records': [f"{uniq(c.baseline)}/{uniq(c.context)}" for c in s.comparisons(G0)],
    'A0': d0.A0, 'AC': d0.AC, 'S0': d0.MPDb, 'SC': d0.MPDc, 'spread ratio': d0.MPDc / d0.MPDb,
    'ratio 95% CI': [f"[{ci[i][0]:.2f}, {ci[i][1]:.2f}]" for i in d0.index],
    'p spread (Holm)': t0.p_dMPD_holm, 'energy': t0.energy, 'p energy (Holm)': t0.p_energy_holm,
    'G_L': d0.GL, 'G_E': d0.GE, 'K0': d0.Kb, 'KC': d0.Kc, 'share above floor': f0.frac_dMPD_above_floor}, index=d0.index)
T"""),
    md("""### Sensitivity of the local log-radius gain

$G_L$ depends on the neighbour rank $k$ and on the guard $\\delta$ when records repeat; on unique records it changes again."""),
    code("""rows = []
for c in s.comparisons(G0):
    q = unit(s.question_embedding(c.task)); Vb, Vc = s.clouds(G0, c.id); r = {'id': c.id}
    for k in (3, 5, 10): r[f'k={k}'] = pair_stats(q, Vb, Vc, k=k)['GL']
    for dl in (1e-10, 1e-6, 1e-3): r[f'delta={dl:.0e}'] = pair_stats(q, Vb, Vc, delta=dl)['GL']
    def dedup(cond, V):
        first = {}
        for i, x in enumerate(rec['_core'] for rec in s.records(G0, cond)): first.setdefault(x, i)
        return V[sorted(first.values())]
    r['unique records'] = pair_stats(q, dedup(c.baseline, Vb), dedup(c.context, Vc))['GL']
    rows.append(r)
pd.DataFrame(rows).set_index('id')"""),
    md("""### Bootstrap intervals of all descriptor changes (2000 replicates)"""),
    code("""cis = {c.id: resample_ci(unit(s.question_embedding(c.task)), *s.clouds(G0, c.id), B=2000) for c in s.comparisons(G0)}
pd.DataFrame({i: {k: f'[{v[0]:+.3f}, {v[1]:+.3f}]' for k, v in d.items()} for i, d in cis.items()}).T"""),
    md("""## 8. All generators: spread ratio and constraint satisfaction"""),
    code("""sp = spread_table(s)
info = sp[sp.id.isin(INFORMATIVE)]
print(pd.crosstab(info.generator, info.direction, margins=True), '\\n')
print('energy test significant after Holm in', int((sp.p_energy_holm < 0.05).sum()), 'of', len(sp), 'comparisons')
sp.pivot(index='id', columns='generator', values='ratio').loc[[i for i, _ in ORDER]].round(2)"""),
    code("""cons = constraints(s)
cons.T"""),
    code("""fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.6), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.55))
spread_forest(sp, ax=ax); ax.set_title('Context moves spread in both directions', loc='left')
constraint_dumbbell(cons, ax=bx); bx.set_title('...while constraint satisfaction rises', loc='left')
plt.show()"""),
    md("""## 9. Irrelevant context"""),
    code("""irr = sp[sp.kind.str.startswith('irrelevant')]
print(f"energy distance: informative {sp[sp.kind == 'informative'].energy.min():.3f}-{sp[sp.kind == 'informative'].energy.max():.3f}, "
      f"irrelevant {irr.energy.min():.3f}-{irr.energy.max():.3f}")
energy_by_kind(sp); plt.show()
irr[['generator', 'id', 'ratio', 'ratio_lo', 'ratio_hi', 'direction']]"""),
    md("""## 10. Entity diversity and the direction of the spread change"""),
    code("""dv = diversity_vs_geometry(s, sp)
rho, p = entropy_spread_correlation(dv)
print(f'Spearman correlation of the family-entropy change and the log spread ratio: {rho:.2f} (p = {p:.1e}, n = {len(dv)})')
inf = dv[dv.id.isin(INFORMATIVE)]
inf.groupby('direction').modal_share_b.describe()[['count', 'min', '50%', 'max']]"""),
    md("""## 11. Robustness to extraction and embedding (Gemini 2.5 Flash)

Spread ratio and direction for the full records, entity-only texts (E2, E1), the alternative extractor and the second
embedding model; then the agreement of the two extractors on entity families."""),
    code("""reps = [('records', 'records', 'gemini-embedding-001'), ('entity E2', 'E2', 'gemini-embedding-001'),
        ('entity E1', 'E1', 'gemini-embedding-001'), ('alternative extractor', 'alt-extractor', 'gemini-embedding-001'),
        ('bge-small-en-v1.5', 'records', 'bge-small-en-v1.5')]
R = {}
for lab, rep, model in reps:
    dd = descriptors(s, G0, representation=rep, model=model).join(tests(s, G0, representation=rep, model=model))
    R[lab] = [f"{direction(p, x):>8} {1 + r:.2f}" for r, x, p in zip(dd.rMPD, dd.dMPD, dd.p_dMPD_holm)]
pd.DataFrame(R, index=[c.id for c in s.comparisons(G0)])"""),
    code("""ag = {k: np.mean([family(a, s.conditions[k]['schema'], s.conditions[k]['schema'] == 'material') ==
                  family(b, s.conditions[k]['schema'], s.conditions[k]['schema'] == 'material')
                  for a, b in zip(s.records(G0, k), s.records(G0, k, extractor='claude-sonnet-5-5'))]) for k in s.records(G0)}
print(f"extractor agreement on families: mean {np.mean(list(ag.values())):.2f}, range {min(ag.values()):.2f}-{max(ag.values()):.2f}")"""),
    md("""## 12. Consistency-based criteria for the sensor prompts"""),
    code("""cs = consistency(s, sp)
cs.pivot(index='condition', columns='generator', values=['agreement', 'emb_consistency', 'J05']).round(3)"""),
    md("""## 13. Prompt and response lengths (words)"""),
    code("""L = lengths(s)
L.pivot(index='condition', columns='generator', values='response_words').round(0).join(L.groupby('condition').prompt_words.first())"""),
    md("""---
Authors: János Abonyi, Barna Nagy, Zoltán Süle — Human- and Society-Centered Artificial Intelligence Research Network,
University of Pannonia, Veszprém, Hungary. Supported by the National Research, Development and Innovation Office (NKFIH)
of Hungary, grant ADVANCED_26 – 157695. Code: MIT; data: CC BY 4.0."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}, "colab": {"provenance": []}})
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "context_response_distributions.ipynb"))
print("notebook written")
