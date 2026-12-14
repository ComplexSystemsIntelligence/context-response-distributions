"""Access to the study data: prompts, responses, records and embeddings by generator and condition."""
import io
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

REPO = "ComplexSystemsIntelligence/context-response-distributions"
GENERATORS = ["gemini-2.5-flash", "claude-sonnet-5-5", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
EMBEDDERS = ["gemini-embedding-001", "bge-small-en-v1.5"]
_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class Comparison:
    """One baseline-versus-context comparison of the design."""
    id: str
    task: str
    baseline: str
    context: str
    kind: str


def _candidates(root):
    out = [root, os.environ.get("CTXDIST_DATA"), "data", os.path.join("..", "data"),
           os.path.join(_HERE, "..", "..", "data"), os.path.join(os.path.expanduser("~"), ".ctxdist", "data")]
    return [c for c in out if c]


def find_data(root=None):
    """Directory that holds ``study.json``; searched in ``root``, ``$CTXDIST_DATA``, ./data and the repository."""
    for c in _candidates(root):
        if os.path.exists(os.path.join(c, "study.json")):
            return os.path.abspath(c)
    raise FileNotFoundError("Study data not found. Clone the repository, or call ctxdist.fetch_data() "
                            "to download the data folder to ~/.ctxdist/data.")


def fetch_data(dest=None, ref="main"):
    """Download the ``data`` folder of the repository (about 100 MB) and return its path."""
    dest = dest or os.path.join(os.path.expanduser("~"), ".ctxdist")
    url = f"https://codeload.github.com/{REPO}/zip/refs/heads/{ref}"
    with urllib.request.urlopen(url) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in z.namelist():
        parts = name.split("/", 1)
        if len(parts) == 2 and parts[1].startswith("data/") and not name.endswith("/"):
            target = os.path.join(dest, parts[1])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(z.read(name))
    return os.path.join(dest, "data")


def results(name):
    """A result table of the study (``results/<name>.csv``) as a DataFrame.

    Read from the repository when available, otherwise from GitHub.
    """
    import pandas as pd
    for c in ["results", os.path.join("..", "results"), os.path.join(_HERE, "..", "..", "results")]:
        p = os.path.join(c, f"{name}.csv")
        if os.path.exists(p):
            return pd.read_csv(p)
    return pd.read_csv(f"https://raw.githubusercontent.com/{REPO}/main/results/{name}.csv")


class Study:
    """The experiment: 7 tasks, 19 prompts, 4 generators, 40 responses per prompt and generator.

    Examples
    --------
    >>> s = Study()
    >>> s.responses("claude-sonnet-5-5", "3__C2")[0][:60]      # doctest: +SKIP
    >>> V = s.embeddings("gemma-4-31b-it", "2b__ctx")             # (40, 3072), float64
    """

    def __init__(self, root=None):
        self.root = find_data(root)
        with open(os.path.join(self.root, "study.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.tasks = self.meta["tasks"]
        self.conditions = self.meta["conditions"]
        self.generators = [g for g in GENERATORS if g in self.meta["generators"]]

    def __repr__(self):
        return (f"Study({len(self.tasks)} tasks, {len(self.conditions)} prompts, "
                f"{len(self.generators)} generators; data in {self.root})")

    # ---- design ---------------------------------------------------------------
    def generator(self, g):
        """Configuration of a generator (model, temperature, collection date, extractor)."""
        return self.meta["generators"][g]

    def label(self, g):
        return self.meta["generators"][g]["label"]

    def comparisons(self, generator=None, kind=None):
        """Comparisons available for a generator (all 12 by default), optionally of one kind."""
        out = [Comparison(**c) for c in self.meta["comparisons"]]
        if generator is not None:
            have = set(self.meta["generators"][generator]["conditions"])
            out = [c for c in out if c.context in have]
        if kind is not None:
            kinds = [kind] if isinstance(kind, str) else kind
            out = [c for c in out if any(c.kind.startswith(k) for k in kinds)]
        return out

    def comparison(self, cid):
        return next(c for c in self.comparisons() if c.id == cid)

    def prompt(self, cond):
        return self.conditions[cond]["prompt"]

    # ---- texts ----------------------------------------------------------------
    @lru_cache(maxsize=None)
    def _json(self, *parts):
        with open(os.path.join(self.root, *parts), encoding="utf-8") as f:
            return json.load(f)

    def responses(self, g, cond=None):
        """Raw responses of generator ``g`` (all conditions, or one)."""
        r = self._json("responses", f"{g}.json")["responses"]
        return r if cond is None else r[cond]

    def records(self, g, cond=None, extractor=None):
        """Structured records; ``extractor='claude-sonnet-5-5'`` gives the alternative extraction
        (available for gemini-2.5-flash)."""
        name = f"{g}.json" if extractor is None else f"{g}__extractor-{extractor}.json"
        r = self._json("records", name)["records"]
        return r if cond is None else r[cond]

    # ---- vectors --------------------------------------------------------------
    @lru_cache(maxsize=None)
    def _npz(self, model, name):
        z = np.load(os.path.join(self.root, "embeddings", model, name))
        return {k: z[k] for k in z.files}

    def embeddings(self, g, cond, representation="records", model="gemini-embedding-001"):
        """Embedding matrix (float64) of one cloud.

        ``representation`` is ``'records'`` (the full record text), ``'E1'`` (entity only),
        ``'E2'`` (entity and grade/variant; material and ML tasks) or ``'alt-extractor'``
        (records of the alternative extractor; gemini-2.5-flash). ``model='bge-small-en-v1.5'``
        gives the second embedding backend (records of gemini-2.5-flash).
        """
        if representation == "alt-extractor":
            Z = self._npz(model, f"{g}__extractor-claude-sonnet-5-5.npz")
            return Z[f"records/{cond}"].astype(np.float64)
        Z = self._npz(model, f"{g}.npz")
        key = {"records": "records", "E1": "entity_E1", "E2": "entity_E2"}[representation]
        if representation == "E2" and f"{key}/{cond}" not in Z:
            key = "entity_E1"
        return Z[f"{key}/{cond}"].astype(np.float64)

    def question_embedding(self, task, model="gemini-embedding-001"):
        """Embedding of the bare question of a task (the anchor of question similarity)."""
        return self._npz(model, "prompts.npz")[f"question/{task}"].astype(np.float64)

    def prompt_embedding(self, cond, model="gemini-embedding-001"):
        """Embedding of the full prompt (context + question) of a condition."""
        return self._npz(model, "prompts.npz")[f"prompt/{cond}"].astype(np.float64)

    def clouds(self, g, cid, **kw):
        """Baseline and contextual clouds of one comparison."""
        c = self.comparison(cid)
        return self.embeddings(g, c.baseline, **kw), self.embeddings(g, c.context, **kw)
