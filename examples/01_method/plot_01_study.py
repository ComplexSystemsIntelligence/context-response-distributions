"""
Prompts, answers and records
============================

The study asks seven selection questions, each with and without context, to four
generators. :class:`ctxdist.Study` gives access to every prompt, raw answer, structured
record and embedding by generator and condition.
"""
import pandas as pd

import ctxdist as cd

s = cd.Study()
print(s)

# %%
# The sensor question and two of its contexts: an informative one (C2) and a mandate for a
# product that cannot measure vibration at all (C3, a vibrating-fork level switch).
print(s.prompt("3__C1"), "\n")
print(s.prompt("3__C2"), "\n")
print(s.prompt("3__C3"))

# %%
# One answer of Gemma 4 31B under the informative context, and the record the extractor
# made of it. Only the record text (``_core``) is embedded.
print(s.responses("gemma-4-31b-it", "3__C2")[0][:700], "...\n")
print(s.records("gemma-4-31b-it", "3__C2")[0])

# %%
# The 40 records of a cloud reduced to canonical entity families. Without context, Gemini 2.5
# Flash recommends almost always the same vendor family; with the requirements of C2 the
# families diversify.
fam = lambda g, k: pd.Series([cd.family(r, "sensor") for r in s.records(g, k)]).value_counts()
pd.concat({"C1 baseline": fam("gemini-2.5-flash", "3__C1"), "C2 informative": fam("gemini-2.5-flash", "3__C2")},
          axis=1).fillna(0).astype(int)
