"""Revision data collection for 'How Context Shapes LLM Recommendations' (JIIS R1).

Stages (each resumable, cached under newdata/):
  gen      : additional generators (Claude Sonnet 5.5, Gemma 4 31B) on all 19 conditions,
             Gemini 2.5 Flash on the three new sensor conditions C5-C7; N=40, T=1.0
  ext      : primary extraction of all new responses with the original extractor
             (gemini-2.5-flash, JSON mode, T=0, identical instruction and schemas)
  extalt   : alternative extractor (claude-sonnet-5-5, forced tool call, T=0) on all
             Gemini responses (original 640 + new 120)
  embed    : gemini-embedding-001 (SEMANTIC_SIMILARITY, 3072-d) for new records,
             entity-only texts, alternative-extractor records and composed prompts Q_C
"""
import json, os, sys, time, random, threading, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, requests

GKEY = os.environ["GEMINI_API_KEY"]; AKEY = os.environ["ANTROPHIC_API_KEY"]
OUT = "newdata"; os.makedirs(OUT, exist_ok=True)
CFG = json.load(open(f"{OUT}/conditions_v2.json"))
CONDS, SCHEMAS = CFG["conditions"], CFG["schemas"]
ORIG_RAW = json.load(open("data/responses_raw.json"))
N, TEMP = 40, 1.0
FIELD_ORDER = {'material': ['material', 'alloy_grade', 'key_property'],
               'ml': ['algorithm', 'variant_or_config', 'rationale'],
               'sensor': ['sensor_type', 'key_specification']}
EXT_INSTRUCTION = (
    "You are the response-extraction function ext(r) from an evaluation pipeline. "
    "Extract ONLY the semantic core of the LLM response below: the recommendation/conclusion itself "
    "and its key rationale. Strictly exclude: (i) restatements of the question or of any constraints, "
    "(ii) preamble phrases (e.g. 'Certainly!'), (iii) chain-of-thought reasoning steps that are not part "
    "of the answer, (iv) stylistic padding (e.g. 'In summary, ...'). "
    "Fill every field of the JSON schema concisely; use an empty string if a field is not applicable.")
# primary extractor for NEW responses: the original extractor alias (gemini-2.5-flash) is served as
# gemini-3.5-flash-lite since late 2026, so the served model is named explicitly
EXTRACTOR_GEMINI = "gemini-3.5-flash-lite"
LOCK = threading.Lock()
LOG = open(f"{OUT}/collect.log", "a")


def log(*a):
    s = datetime.datetime.now().isoformat(timespec="seconds") + " " + " ".join(map(str, a))
    with LOCK:
        LOG.write(s + "\n"); LOG.flush()


def retry(fn, tries=10):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if str(e).startswith("400"):
                log("fatal 400", str(e)[:300]); raise
            w = min(90, 2 ** i) + random.random()
            log("retry", i + 1, type(e).__name__, str(e)[:160]); time.sleep(w)
    raise RuntimeError("max retries")


def gemini_generate(model, prompt, temperature, json_schema=None):
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature}}
    if json_schema is not None:
        body["generationConfig"].update(responseMimeType="application/json", responseSchema=json_schema)
    def f():
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GKEY}",
                          json=body, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        j = r.json(); parts = j["candidates"][0]["content"].get("parts", [])
        txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return txt.strip(), j.get("modelVersion", model)
    return retry(f)


def claude_generate(model, prompt, temperature):
    def f():
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": AKEY, "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": 8000, "temperature": temperature,
                                "messages": [{"role": "user", "content": prompt}]}, timeout=600)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        j = r.json()
        if j.get("stop_reason") != "end_turn":
            log("claude incomplete", j.get("stop_reason"))
            return "", j.get("model", model)          # discarded and re-requested
        return "".join(b.get("text", "") for b in j["content"] if b["type"] == "text").strip(), j.get("model", model)
    return retry(f)


def to_jsonschema(s):
    t = s["type"].lower()
    o = {"type": t}
    if "description" in s: o["description"] = s["description"]
    if t == "object":
        o["properties"] = {k: to_jsonschema(v) for k, v in s["properties"].items()}
        o["required"] = s.get("required", [])
    return o


def claude_extract(model, response_text, schema_key):
    """Alternative extractor: structured JSON output (temperature is not configurable for this model)."""
    sch = to_jsonschema(SCHEMAS[schema_key])
    def strict(o):
        if o.get("type") == "object":
            o["additionalProperties"] = False
            for v in o["properties"].values(): strict(v)
        return o
    sch = strict(sch)
    def f():
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": AKEY, "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": 600,
                                "output_config": {"format": {"type": "json_schema", "schema": sch}},
                                "messages": [{"role": "user", "content": f"{EXT_INSTRUCTION}\n\n--- LLM RESPONSE ---\n{response_text}"}]},
                          timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        txt = "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text")
        return json.loads(txt)
    return retry(f)


def core_text(rec, schema_key):
    parts = [str(rec.get(f, '')).strip() for f in FIELD_ORDER[schema_key]]
    return '. '.join(p for p in parts if p)


def save(path, obj):
    tmp = path + ".tmp"
    with LOCK:
        json.dump(obj, open(tmp, "w"), ensure_ascii=False, indent=1); os.replace(tmp, path)


GENS = {  # name -> (provider, model id, condition keys)
    # NOTE (2026-12-13): the alias 'gemini-2.5-flash' is now served as modelVersion 'gemini-3.5-flash-lite';
    # the original June-2026 Gemini 2.5 Flash data cannot be re-collected, so the currently served model is
    # run explicitly as a separate generator configuration on all 19 conditions.
    "gemini-3.5-flash-lite": ("gemini", "gemini-3.5-flash-lite", list(CONDS)),
    "claude-sonnet-5-5": ("claude", "claude-sonnet-5-5", list(CONDS)),
    "gemma-4-31b-it": ("gemini", "gemma-4-31b-it", list(CONDS)),
}
WORKERS = {"gemini-3.5-flash-lite": 8, "claude-sonnet-5-5": 8, "gemma-4-31b-it": 6}


def stage_gen(name):
    prov, model, keys = GENS[name]
    path = f"{OUT}/raw_{name}.json"
    store = json.load(open(path)) if os.path.exists(path) else {"meta": {}, "raw": {}}
    store["meta"].update(provider=prov, model=model, temperature=TEMP, N=N)
    store["meta"].setdefault("started", datetime.datetime.utcnow().isoformat() + "Z")
    versions = set(store["meta"].get("model_versions", []))
    for k in keys:
        store["raw"].setdefault(k, [])
        prompt = CONDS[k]["prompt"]

        def one(_, prompt=prompt):
            for _attempt in range(5):
                if prov == "claude":
                    t, v = claude_generate(model, prompt, TEMP)
                else:
                    t, v = gemini_generate(model, prompt, TEMP)
                if t:
                    return t, v
            return "", model

        rounds = 0
        while N - len(store["raw"][k]) > 0 and rounds < 6:
            rounds += 1
            need = N - len(store["raw"][k])
            with ThreadPoolExecutor(WORKERS[name]) as ex:
                for t, v in ex.map(one, range(need)):
                    if t and len(store["raw"][k]) < N:
                        store["raw"][k].append(t); versions.add(v)
        store["meta"]["model_versions"] = sorted(versions)
        save(path, store); log("gen", name, k, len(store["raw"][k]))
    store["meta"]["finished"] = datetime.datetime.utcnow().isoformat() + "Z"
    save(path, store)


def extract_store(raw_by_cond, path, extractor):
    ext = json.load(open(path)) if os.path.exists(path) else {}
    for k, texts in raw_by_cond.items():
        sk = CONDS[k]["schema"]
        ext.setdefault(k, [None] * len(texts))
        todo = [i for i, r in enumerate(ext[k]) if r is None]
        if not todo: continue
        def one(i):
            if extractor == "gemini":
                txt, _ = gemini_generate(EXTRACTOR_GEMINI, f"{EXT_INSTRUCTION}\n\n--- LLM RESPONSE ---\n{texts[i]}", 0.0,
                                         json_schema=SCHEMAS[sk])
                rec = json.loads(txt)
            else:
                rec = claude_extract("claude-sonnet-5-5", texts[i], sk)
            rec["_core"] = core_text(rec, sk)
            return i, rec
        with ThreadPoolExecutor(8) as ex:
            for i, rec in ex.map(one, todo):
                ext[k][i] = rec
        save(path, ext); log("ext", extractor, path, k)
    return ext


def stage_ext():
    for name in GENS:
        raw = json.load(open(f"{OUT}/raw_{name}.json"))["raw"]
        extract_store(raw, f"{OUT}/ext_{name}.json", "gemini")


def stage_extalt():
    raw = dict(ORIG_RAW)
    extract_store(raw, f"{OUT}/extalt_claude_on_gemini.json", "claude")


def embed(texts):
    out = []
    for i in range(0, len(texts), 32):
        chunk = texts[i:i + 32]
        def f():
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents?key={GKEY}",
                              json={"requests": [{"model": "models/gemini-embedding-001", "content": {"parts": [{"text": t}]},
                                                  "taskType": "SEMANTIC_SIMILARITY", "outputDimensionality": 3072} for t in chunk]},
                              timeout=300)
            if r.status_code != 200: raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            return [e["values"] for e in r.json()["embeddings"]]
        out.extend(retry(f))
    V = np.asarray(out, dtype=np.float32)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def entity_texts(recs, sk, level):
    f = FIELD_ORDER[sk]
    use = f[:1] if (level == "E1" or sk == "sensor") else f[:2]
    return ['. '.join(str(r.get(x, '')).strip() for x in use if str(r.get(x, '')).strip()) or "none" for r in recs]


def stage_embed():
    path = f"{OUT}/embeddings_v2.npz"
    arrs = dict(np.load(path)) if os.path.exists(path) else {}
    def put(key, texts):
        if key in arrs: return
        arrs[key] = embed(texts); np.savez_compressed(path, **arrs); log("embed", key, arrs[key].shape)
    orig_ext = json.load(open("data/responses_extracted.json"))
    # continuity check: re-embed 8 stored cores
    E0 = np.load("data/embeddings.npz")
    put("check__1b__base", [r["_core"] for r in orig_ext["1b__base"][:8]])
    log("continuity cos", np.round((arrs["check__1b__base"] * E0["resp__1b__base"][:8]).sum(1), 6).tolist())
    alt = json.load(open(f"{OUT}/extalt_claude_on_gemini.json"))
    for k, recs in alt.items():
        put(f"altext__{k}", [r["_core"] or "No recommendation" for r in recs])
    put("QC__all", [CONDS[k]["prompt"] for k in CONDS])
    json.dump(list(CONDS), open(f"{OUT}/QC_keys.json", "w"))
    gens = {"gemini-2.5-flash": orig_ext}
    for g in ("gemini-3.5-flash-lite", "claude-sonnet-5-5", "gemma-4-31b-it"):
        if os.path.exists(f"{OUT}/ext_{g}.json"):
            gens[g] = json.load(open(f"{OUT}/ext_{g}.json"))
    for g, ext in gens.items():
        for k, recs in ext.items():
            sk = CONDS[k]["schema"]
            if g != "gemini-2.5-flash":
                put(f"resp__{g}__{k}", [r["_core"] or "No recommendation" for r in recs])
            for lev in ("E1", "E2"):
                if sk == "sensor" and lev == "E2": continue
                put(f"ent{lev}__{g}__{k}", entity_texts(recs, sk, lev))


if __name__ == "__main__":
    for st in sys.argv[1:]:
        log("=== stage", st)
        if st.startswith("gen:"):
            stage_gen(st[4:])
        elif st == "ext": stage_ext()
        elif st.startswith("ext:"):
            g = st[4:]; extract_store(json.load(open(f"{OUT}/raw_{g}.json"))["raw"], f"{OUT}/ext_{g}.json", "gemini")
        elif st == "extalt": stage_extalt()
        elif st == "embed": stage_embed()
        log("=== done", st)
