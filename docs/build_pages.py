"""Generate the study-design page from data/study.json (run before sphinx-build)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "..", "data", "study.json"), encoding="utf-8"))
BADGE = {"baseline": "bdg-secondary", "informative": "bdg-primary", "incompatible mandate": "bdg-danger",
         "valid narrow mandate": "bdg-warning", "irrelevant": "bdg-light", "irrelevant (length-matched)": "bdg-light"}
L = ["Study design", "============", "",
     "Seven selection questions in three domains, 19 prompts and four generators. Every prompt was",
     "answered 40 times by each generator (Gemini 2.5 Flash answered the 16 prompts without C5–C7);",
     "each comparison pairs a baseline prompt with a contextual prompt of the same task.", "",
     "Generators", "----------", "",
     ".. list-table::", "   :header-rows: 1", "   :widths: 22 18 14 18 28", "",
     "   * - Generator", "     - Provider", "     - Temperature", "     - Collected", "     - Note"]
for g, c in S["generators"].items():
    L += [f"   * - **{c['label']}** (``{g}``)", f"     - {c['provider']}", f"     - {c['temperature']}",
          f"     - {c['collected']}", f"     - {c['note'] or '–'}"]
L += ["", "Responses of Gemini 2.5 Flash were extracted with the same model; all other responses with",
      "``gemini-3.5-flash-lite``, using the same instruction and schemas. Claude Sonnet 5.5 re-extracted the",
      "Gemini 2.5 Flash responses as an alternative extractor. Comparisons C5–C7 exist for the three",
      "generators that were collected in December 2026.", "",
      "Tasks and prompts", "-----------------", "",
      "Prompts are composed as ``Context: {C} Question: {Q}``. Kinds of context:",
      ":bdg-primary:`informative` requirements of the task,",
      ":bdg-danger:`incompatible mandate` a product that cannot do the job,",
      ":bdg-warning:`valid narrow mandate` a suitable product,",
      ":bdg-light:`irrelevant` notes unrelated to the task (two of them length-matched to C2).", ""]
for t, tk in S["tasks"].items():
    title = f"{t} {tk['name']} ({tk['domain']})"
    L += [title, "~" * len(title), ""]
    for k, c in S["conditions"].items():
        if c["task"] != t:
            continue
        lab = c["label"] if t == "3" else ("baseline" if k.endswith("base") else "context")
        L += [f".. dropdown:: {lab}  ·  {c['prompt_words']} words", "   :class-title: sd-fs-6", "",
              f"   :{BADGE[c['kind']]}:`{c['kind']}`", "", "   " + c["prompt"].replace("\n", " "), ""]
L += ["Comparisons", "-----------", "", ".. list-table::", "   :header-rows: 1", "",
      "   * - Comparison", "     - Baseline", "     - Context", "     - Kind"]
for c in S["comparisons"]:
    L += [f"   * - **{c['id']}**", f"     - ``{c['baseline']}``", f"     - ``{c['context']}``",
          f"     - :{BADGE[c['kind']]}:`{c['kind']}`"]
open(os.path.join(HERE, "design.rst"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("design.rst written")
