"""Recompute every result table of the study with the ctxdist package (about 10 minutes).

    python tools/reproduce_results.py

Writes CSV tables to results/ and the summary figure to figures/.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ctxdist as cd  # noqa: E402
from ctxdist import analysis as an  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
s = cd.Study()
G0 = "gemini-2.5-flash"

# descriptors, tests and noise floors for every generator
for g in s.generators:
    d = an.descriptors(s, g).join(an.tests(s, g)).join(an.floors(s, g))
    d.to_csv(f"{OUT}/descriptors_and_tests_{g}.csv", float_format="%.6g")
    print(g, "descriptors done", flush=True)

spread = an.spread_table(s)
spread.to_csv(f"{OUT}/spread_all_generators.csv", index=False, float_format="%.6g")
cons = an.constraints(s)
cons.to_csv(f"{OUT}/constraints.csv", float_format="%.0f")
dv = an.diversity_vs_geometry(s, spread)
dv.to_csv(f"{OUT}/entity_diversity_vs_spread.csv", index=False, float_format="%.6g")
an.consistency(s, spread).to_csv(f"{OUT}/consistency_criteria.csv", index=False, float_format="%.6g")
an.lengths(s).to_csv(f"{OUT}/lengths.csv", index=False, float_format="%.1f")
print("spread, constraints, diversity done", flush=True)

# sensitivity of the local log-radius gain (gemini-2.5-flash)
rows = []
for c in s.comparisons(G0):
    q = cd.unit(s.question_embedding(c.task))
    Vb, Vc = s.clouds(G0, c.id)
    r = {"id": c.id}
    for k in (3, 5, 10):
        r[f"GL_k{k}"] = cd.pair_stats(q, Vb, Vc, k=k)["GL"]
    for dl in (1e-10, 1e-8, 1e-6, 1e-4, 1e-3):
        r[f"GL_delta{dl:.0e}"] = cd.pair_stats(q, Vb, Vc, delta=dl)["GL"]

    def dedup(cond, V):
        first = {}
        for i, x in enumerate(rec["_core"] for rec in s.records(G0, cond)):
            first.setdefault(x, i)
        return V[sorted(first.values())]
    u = cd.pair_stats(q, dedup(c.baseline, Vb), dedup(c.context, Vc))
    r["GL_unique"], r["dS_unique"] = u["GL"], u["dMPD"]
    r["unique_b"], r["unique_c"] = len(dedup(c.baseline, Vb)), len(dedup(c.context, Vc))
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/sensitivity_local_dispersion_{G0}.csv", index=False, float_format="%.6g")

# robustness of the spread result to the representation (gemini-2.5-flash)
reps = [("records", "records", "gemini-embedding-001"), ("entity E2", "E2", "gemini-embedding-001"),
        ("entity E1", "E1", "gemini-embedding-001"), ("alternative extractor", "alt-extractor", "gemini-embedding-001"),
        ("bge-small-en-v1.5", "records", "bge-small-en-v1.5")]
rows = []
for lab, rep, model in reps:
    d = an.descriptors(s, G0, representation=rep, model=model).join(an.tests(s, G0, representation=rep, model=model))
    for cid, r in d.iterrows():
        rows.append(dict(representation=lab, id=cid, ratio=1 + r.rMPD, p_spread_holm=r.p_dMPD_holm,
                         direction=an.direction(r.p_dMPD_holm, r.dMPD), GL=r.GL, GE=r.GE, energy=r.energy,
                         p_energy_holm=r.p_energy_holm))
pd.DataFrame(rows).to_csv(f"{OUT}/robustness_representation_{G0}.csv", index=False, float_format="%.6g")

# extractor agreement on canonical families
rows = []
for k in s.records(G0):
    sk = s.conditions[k]["schema"]
    a = [cd.family(r, sk, use_second=(sk == "material")) for r in s.records(G0, k)]
    b = [cd.family(r, sk, use_second=(sk == "material")) for r in s.records(G0, k, extractor="claude-sonnet-5-5")]
    rows.append(dict(condition=k, agreement=np.mean([x == y for x, y in zip(a, b)])))
pd.DataFrame(rows).to_csv(f"{OUT}/extractor_agreement_{G0}.csv", index=False, float_format="%.4f")

# bootstrap intervals of all descriptor changes (gemini-2.5-flash)
rows = []
for c in s.comparisons(G0):
    ci = cd.inference.resample_ci(cd.unit(s.question_embedding(c.task)), *s.clouds(G0, c.id), B=2000)
    rows.append(dict(id=c.id, **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()}))
pd.DataFrame(rows).to_csv(f"{OUT}/bootstrap_intervals_{G0}.csv", index=False, float_format="%.6g")
print("all tables written", flush=True)
