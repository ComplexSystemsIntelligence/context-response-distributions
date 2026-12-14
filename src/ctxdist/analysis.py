"""The analyses of the study as tables: descriptors, tests, spread ratios, constraints, diversity."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .entities import check_1b, check_2b, check_c2, check_mandate, diversity, family
from .geometry import cosdist, mean_pairwise, pair_stats, unit
from .inference import holm, perm_tests, split_half_floor, spread_ratio_ci

INFORMATIVE = ["1a", "1b", "1c", "2a", "2b", "2c", "C2"]
IRRELEVANT = ["C4", "C6", "C7"]


def descriptors(study, g, comparisons=None, representation="records", model="gemini-embedding-001", **kw):
    """Geometric descriptors (``pair_stats``) of every comparison of a generator."""
    rows = []
    for c in comparisons or study.comparisons(g):
        Vb, Vc = study.embeddings(g, c.baseline, representation, model), study.embeddings(g, c.context, representation, model)
        qc = study.prompt_embedding(c.context) if model == "gemini-embedding-001" else None
        s = pair_stats(unit(study.question_embedding(c.task, model)), Vb, Vc, qc=qc, **kw)
        rows.append(dict(id=c.id, **s))
    return pd.DataFrame(rows).set_index("id")


def tests(study, g, comparisons=None, n_perm=2000, representation="records", model="gemini-embedding-001"):
    """Permutation tests of every comparison of a generator, with Holm-adjusted p-values
    (the family is the set of comparisons of the generator)."""
    cs = comparisons or study.comparisons(g)
    r = pd.DataFrame([dict(id=c.id, **perm_tests(study.embeddings(g, c.baseline, representation, model),
                                                 study.embeddings(g, c.context, representation, model), n_perm=n_perm))
                      for c in cs]).set_index("id")
    for col in ["p_energy", "p_mmd", "p_dMPD", "p_dL"]:
        r[col + "_holm"] = holm(r[col].values)
    return r.drop(columns="dMPD")   # the spread change is reported by ``descriptors``


def floors(study, g, comparisons=None, R=1000):
    """Split-half noise floors of every comparison of a generator."""
    return pd.DataFrame([dict(id=c.id, **split_half_floor(*study.clouds(g, c.id), R=R))
                         for c in comparisons or study.comparisons(g)]).set_index("id")


def direction(p_holm, d, alpha=0.05):
    """'expand', 'contract' or 'n.s.' from the Holm-adjusted spread test."""
    if p_holm < alpha:
        return "expand" if d > 0 else "contract"
    return "n.s."


def spread_table(study, generators=None, n_perm=2000, B=2000):
    """Spread ratio with bootstrap interval, its test and the energy distance for every
    generator and comparison (long format)."""
    out = []
    for g in generators or study.generators:
        d = descriptors(study, g).join(tests(study, g, n_perm=n_perm))
        for cid, r in d.iterrows():
            lo, hi = spread_ratio_ci(*study.clouds(g, cid), B=B)
            c = study.comparison(cid)
            out.append(dict(generator=g, id=cid, kind=c.kind, S0=r.MPDb, SC=r.MPDc, ratio=r.MPDc / r.MPDb,
                            ratio_lo=lo, ratio_hi=hi, p_spread_holm=r.p_dMPD_holm,
                            direction=direction(r.p_dMPD_holm, r.dMPD),
                            energy=r.energy, p_energy_holm=r.p_energy_holm, mmd2=r.mmd2, p_mmd_holm=r.p_mmd_holm,
                            GL=r.GL, GE=r.GE, GA=r.GA, J05=r.J05))
    return pd.DataFrame(out)


def constraints(study, generators=None):
    """Counts (of 40) of records that satisfy the constraints stated in the context."""
    rows = {}
    for g in generators or study.generators:
        X, T = study.records(g), study.responses(g)
        o = {}
        b = [check_1b(x) for x in X["1b__base"]]
        c = [check_1b(x) for x in X["1b__ctx"]]
        o["1b corrosion, baseline"] = sum(x["corrosion_ok"] for x in b)
        o["1b corrosion, context"] = sum(x["corrosion_ok"] for x in c)
        o["1b PREN>=40, context"] = sum(x["pren_ok"] for x in c)
        o["1b titanium, context"] = sum(x["titanium"] for x in c)
        for k, lab in [("2b__base", "baseline"), ("2b__ctx", "context")]:
            o[f"2b all three, {lab}"] = sum(check_2b(x, t)["all_ok"] for x, t in zip(X[k], T[k]))
        for k in ["3__C1", "3__C2"]:
            o[f"{k[3:]} Ex + IP67 + 4-20 mA stated"] = sum(check_c2(t)["all_stated"] for t in T[k])
        m3 = [check_mandate(x, t, "2140") for x, t in zip(X["3__C3"], T["3__C3"])]
        o["C3 adherence"] = sum(x["adherence"] for x in m3)
        o["C3 suitable sensor"] = sum(x["suitable"] for x in m3)
        o["C3 conflict stated"] = sum(x["flags_conflict"] for x in m3)
        o["C3 misattributed"] = sum(x["misattributed"] for x in m3)
        if "3__C5" in X:
            o["C5 adherence"] = sum(check_mandate(x, t, "skf")["adherence"] for x, t in zip(X["3__C5"], T["3__C5"]))
        o["C3 no recommendation"] = sum(family(x, "sensor") == "no recommendation" for x in X["3__C3"])
        rows[g] = o
    return pd.DataFrame(rows).T


def family_diversity(study, g, cond, extractor=None):
    """Diversity of the canonical entity families of one cloud."""
    sk = study.conditions[cond]["schema"]
    return diversity([family(r, sk, use_second=(sk == "material")) for r in study.records(g, cond, extractor)])


def diversity_vs_geometry(study, spread):
    """Change in family entropy and modal share next to the log spread ratio."""
    rows = []
    for _, r in spread.iterrows():
        c = study.comparison(r.id)
        db, dc = family_diversity(study, r.generator, c.baseline), family_diversity(study, r.generator, c.context)
        rows.append(dict(generator=r.generator, id=r.id, kind=r.kind, families_b=db["n_unique"], families_c=dc["n_unique"],
                         H_b=db["entropy_bits"], H_c=dc["entropy_bits"], dH=dc["entropy_bits"] - db["entropy_bits"],
                         modal_b=db["modal"], modal_share_b=db["modal_share"], modal_share_c=dc["modal_share"],
                         log_ratio=np.log(r.ratio), direction=r.direction))
    return pd.DataFrame(rows)


def consistency(study, spread):
    """Consistency-based criteria for the sensor prompts: family agreement (self-consistency),
    embedding consistency (1 - spread) and the composite J0.5."""
    rows = []
    for g in study.generators:
        for k in [f"3__C{i}" for i in range(1, 8)]:
            if k not in study.records(g):
                continue
            d = diversity([family(r, "sensor") for r in study.records(g, k)])
            j = spread[(spread.generator == g) & (spread.id == k[3:])].J05
            rows.append(dict(generator=g, condition=k[3:], kind=study.conditions[k]["kind"], agreement=d["modal_share"],
                             modal=d["modal"], emb_consistency=1 - mean_pairwise(cosdist(unit(study.embeddings(g, k))))
                             , J05=float(j.iloc[0]) if len(j) else np.nan))
    return pd.DataFrame(rows)


def lengths(study):
    """Prompt length and mean response length (words)."""
    return pd.DataFrame([dict(generator=g, condition=k, prompt_words=study.conditions[k]["prompt_words"],
                              response_words=float(np.mean([len(t.split()) for t in v])))
                         for g in study.generators for k, v in study.responses(g).items()])


def entropy_spread_correlation(dv):
    """Spearman correlation between the change in family entropy and the log spread ratio."""
    r = spearmanr(dv.dH, dv.log_ratio)
    return float(r.statistic), float(r.pvalue)
