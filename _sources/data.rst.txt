Data
====

All data are in the ``data`` folder of the repository, organised by generator. Prompts, schemas
and the configuration of the generators are in one file, ``study.json``.

.. code-block:: text

   data/
   ├── study.json                    tasks, 19 prompts, comparisons, schemas, generators
   ├── responses/<generator>.json    raw answers: {"responses": {condition: [40 texts]}}
   ├── records/<generator>.json      structured records: {"records": {condition: [40 records]}}
   ├── records/gemini-2.5-flash__extractor-claude-sonnet-5-5.json   alternative extraction
   ├── embeddings/
   │   ├── gemini-embedding-001/<generator>.npz   records/<cond>, entity_E1/<cond>, entity_E2/<cond>
   │   ├── gemini-embedding-001/prompts.npz       question/<task>, prompt/<cond>
   │   ├── gemini-embedding-001/gemini-2.5-flash__extractor-claude-sonnet-5-5.npz
   │   ├── gemini-embedding-001/reembedding_check.npz
   │   └── bge-small-en-v1.5/gemini-2.5-flash.npz, prompts.npz
   └── collection.log

Generators: ``gemini-2.5-flash``, ``claude-sonnet-5-5``, ``gemini-3.5-flash-lite``,
``gemma-4-31b-it``. Conditions are named ``<task>__base``, ``<task>__ctx`` (tasks 1a–2c) and
``3__C1`` … ``3__C7`` (sensor task). A record holds the schema fields and ``_core``, the text
that was embedded (fields joined in schema order; empty records were embedded as
"No recommendation"). Embeddings are stored as float32 unit vectors; :class:`ctxdist.Study`
returns them as float64.

.. code-block:: python

   import ctxdist as cd
   s = cd.Study()
   s.prompt("3__C3")                                   # the incompatible mandate
   s.responses("claude-sonnet-5-5", "3__C3")[0]        # first of 40 answers
   s.records("gemma-4-31b-it", "2b__ctx")[0]           # its structured record
   V = s.embeddings("gemini-3.5-flash-lite", "1b__ctx")             # (40, 3072)
   Ve = s.embeddings("gemini-2.5-flash", "1b__ctx", representation="E1")   # entity only
   Vb = s.embeddings("gemini-2.5-flash", "1b__ctx", model="bge-small-en-v1.5")  # (40, 384)

Notes on the data
-----------------

- Gemini 2.5 Flash was queried in June 2026. Since late 2026, requests to the API alias
  ``gemini-2.5-flash`` are answered by the model version ``gemini-3.5-flash-lite``, so the archived
  responses are the only record of that configuration. The served model was run under its explicit
  name as a separate generator.
- The prompts of tasks 1a–2c were reconstructed from the task descriptions of an earlier version of
  the study before any data were collected; the sensor question and contexts C2–C4 are taken
  verbatim from that version.
- Claude Sonnet 5.5 accepts only its default sampling temperature. Answers were requested with an
  8000-token limit, and only answers that ended normally (``stop_reason == "end_turn"``) were kept.
- Re-embedding stored records with ``gemini-embedding-001`` in December 2026 reproduced the archived
  vectors with cosine similarity above 0.9999 (``reembedding_check.npz``).
- ``collection.log`` records every API call, retry and the served model versions; the notebook in
  ``collection/`` is the pipeline that collected the Gemini 2.5 Flash data.

Licence
-------

Data: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_. Code: MIT. The model outputs are
shared for research reproducibility.
