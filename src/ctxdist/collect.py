"""Data collection: generation, extraction and embedding (requires API keys).

Usage (from the repository root)::

    python -m ctxdist.collect generate claude-sonnet-5-5
    python -m ctxdist.collect extract claude-sonnet-5-5
    python -m ctxdist.collect extract-alt gemini-2.5-flash
    python -m ctxdist.collect embed claude-sonnet-5-5

Every stage is resumable: finished items in ``data/`` are kept and only missing ones are
requested. ``GEMINI_API_KEY`` serves the Gemini and Gemma models and the embeddings;
``ANTHROPIC_API_KEY`` serves Claude. The responses of gemini-2.5-flash were collected with
the notebook in ``collection/``, with the same instruction, schemas and settings.
"""
import datetime
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .study import find_data

LOCK = threading.Lock()


def _key(*names):
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    raise RuntimeError(f"set one of {names}")


def log(root, *a):
    s = datetime.datetime.now().isoformat(timespec="seconds") + " " + " ".join(map(str, a))
    with LOCK, open(os.path.join(root, "collection.log"), "a") as f:
        f.write(s + "\n")


def retry(fn, root, tries=10):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network errors of several kinds
            if str(e).startswith("400"):
                log(root, "fatal 400", str(e)[:300])
                raise
            log(root, "retry", i + 1, type(e).__name__, str(e)[:160])
            time.sleep(min(90, 2 ** i) + random.random())
    raise RuntimeError("max retries")


def gemini_generate(model, prompt, temperature, root, json_schema=None):
    """One Gemini API call; thoughts are dropped, the served model version is returned."""
    import requests
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": temperature}}
    if json_schema is not None:
        body["generationConfig"].update(responseMimeType="application/json", responseSchema=json_schema)

    def f():
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          params={"key": _key("GEMINI_API_KEY")}, json=body, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        j = r.json()
        parts = j["candidates"][0]["content"].get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip(), j.get("modelVersion", model)
    return retry(f, root)


def claude_messages(body, root):
    import requests

    def f():
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=600,
                          headers={"x-api-key": _key("ANTHROPIC_API_KEY", "ANTROPHIC_API_KEY"),
                                   "anthropic-version": "2023-06-01"})
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        return r.json()
    return retry(f, root)


def claude_generate(model, prompt, root):
    """One Claude call at the default temperature; incomplete answers return ''."""
    j = claude_messages({"model": model, "max_tokens": 8000, "messages": [{"role": "user", "content": prompt}]}, root)
    if j.get("stop_reason") != "end_turn":
        log(root, "claude incomplete", j.get("stop_reason"))
        return "", j.get("model", model)
    return "".join(b.get("text", "") for b in j["content"] if b["type"] == "text").strip(), j.get("model", model)


def _jsonschema(s):
    t = s["type"].lower()
    o = {"type": t}
    if "description" in s:
        o["description"] = s["description"]
    if t == "object":
        o["properties"] = {k: _jsonschema(v) for k, v in s["properties"].items()}
        o["required"] = s.get("required", [])
        o["additionalProperties"] = False
    return o


def core_text(rec, fields):
    """The embedded text of a record: its fields joined in schema order."""
    return ". ".join(p for p in (str(rec.get(f, "")).strip() for f in fields) if p)


def _save(path, obj):
    tmp = path + ".tmp"
    with LOCK:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)


def generate(g, root=None, workers=8):
    """Collect N responses per condition for generator ``g`` into ``data/responses/<g>.json``."""
    root = find_data(root)
    S = json.load(open(os.path.join(root, "study.json"), encoding="utf-8"))
    cfg, N = S["generators"][g], S["design"]["N"]
    path = os.path.join(root, "responses", f"{g}.json")
    store = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"generator": g, "meta": {}, "responses": {}}
    store["meta"].setdefault("started", datetime.datetime.now(datetime.timezone.utc).isoformat())
    versions = set(store["meta"].get("model_versions", []))
    claude = cfg["provider"] == "Anthropic"
    for k in cfg["conditions"]:
        have = store["responses"].setdefault(k, [])
        prompt = S["conditions"][k]["prompt"]

        def one(_):
            for _attempt in range(5):
                t, v = claude_generate(cfg["model"], prompt, root) if claude else \
                    gemini_generate(cfg["model"], prompt, 1.0, root)
                if t:
                    return t, v
            return "", cfg["model"]
        for _round in range(6):
            need = N - len(have)
            if need <= 0:
                break
            with ThreadPoolExecutor(workers) as ex:
                for t, v in ex.map(one, range(need)):
                    if t and len(have) < N:
                        have.append(t)
                        versions.add(v)
        store["meta"]["model_versions"] = sorted(versions)
        _save(path, store)
        log(root, "generate", g, k, len(have))
    store["meta"]["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _save(path, store)


def extract(g, root=None, alternative=False):
    """Reduce every response to a structured record (primary extractor of the generator, or
    the alternative extractor claude-sonnet-5-5)."""
    root = find_data(root)
    S = json.load(open(os.path.join(root, "study.json"), encoding="utf-8"))
    D = S["design"]
    raw = json.load(open(os.path.join(root, "responses", f"{g}.json"), encoding="utf-8"))["responses"]
    extractor = "claude-sonnet-5-5" if alternative else S["generators"][g]["extractor"]
    name = f"{g}__extractor-{extractor}.json" if alternative else f"{g}.json"
    path = os.path.join(root, "records", name)
    store = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"generator": g, "extractor": extractor, "records": {}}
    for k, texts in raw.items():
        sk = S["conditions"][k]["schema"]
        recs = store["records"].setdefault(k, [None] * len(texts))
        todo = [i for i, r in enumerate(recs) if r is None]
        msg = lambda i: f"{D['extraction_instruction']}\n\n--- LLM RESPONSE ---\n{texts[i]}"  # noqa: E731

        def one(i):
            if alternative:
                j = claude_messages({"model": extractor, "max_tokens": 600, "messages": [{"role": "user", "content": msg(i)}],
                                     "output_config": {"format": {"type": "json_schema", "schema": _jsonschema(S["schemas"][sk])}}}, root)
                rec = json.loads("".join(b.get("text", "") for b in j["content"] if b["type"] == "text"))
            else:
                rec = json.loads(gemini_generate(extractor, msg(i), 0.0, root, json_schema=S["schemas"][sk])[0])
            rec["_core"] = core_text(rec, D["record_fields"][sk])
            return i, rec
        with ThreadPoolExecutor(8) as ex:
            for i, rec in ex.map(one, todo):
                recs[i] = rec
        _save(path, store)
        log(root, "extract", extractor, g, k)


def embed_texts(texts, root=None):
    """gemini-embedding-001 vectors (SEMANTIC_SIMILARITY, 3072-d), normalised to unit length."""
    import requests
    out = []
    for i in range(0, len(texts), 32):
        chunk = texts[i:i + 32]

        def f():
            r = requests.post("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents",
                              params={"key": _key("GEMINI_API_KEY")}, timeout=300,
                              json={"requests": [{"model": "models/gemini-embedding-001", "content": {"parts": [{"text": t}]},
                                                  "taskType": "SEMANTIC_SIMILARITY", "outputDimensionality": 3072} for t in chunk]})
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            return [e["values"] for e in r.json()["embeddings"]]
        out.extend(retry(f, root))
    V = np.asarray(out, dtype=np.float32)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def entity_texts(recs, fields, level):
    """Entity-only texts: E1 = first field, E2 = first two fields (material and ML tasks)."""
    use = fields[:1] if level == "E1" else fields[:2]
    return [". ".join(str(r.get(x, "")).strip() for x in use if str(r.get(x, "")).strip()) or "none" for r in recs]


def embed(g, root=None):
    """Embed the records and entity texts of generator ``g``."""
    root = find_data(root)
    S = json.load(open(os.path.join(root, "study.json"), encoding="utf-8"))
    D = S["design"]
    recs = json.load(open(os.path.join(root, "records", f"{g}.json"), encoding="utf-8"))["records"]
    path = os.path.join(root, "embeddings", "gemini-embedding-001", f"{g}.npz")
    arrs = dict(np.load(path)) if os.path.exists(path) else {}
    for k, rr in recs.items():
        sk = S["conditions"][k]["schema"]
        items = [("records", [r["_core"] or D["empty_record_text"] for r in rr]),
                 ("entity_E1", entity_texts(rr, D["record_fields"][sk], "E1"))]
        if sk != "sensor":
            items.append(("entity_E2", entity_texts(rr, D["record_fields"][sk], "E2")))
        for lev, texts in items:
            if f"{lev}/{k}" not in arrs:
                arrs[f"{lev}/{k}"] = embed_texts(texts, root)
                np.savez(path, **arrs)
                log(root, "embed", g, lev, k)


if __name__ == "__main__":
    stage, g = sys.argv[1], sys.argv[2]
    {"generate": generate, "extract": extract, "embed": embed,
     "extract-alt": lambda g: extract(g, alternative=True)}[stage](g)
