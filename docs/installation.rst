Installation
============

ctxdist needs Python 3.10 or newer, with numpy, scipy, pandas, scikit-learn and matplotlib.

.. code-block:: bash

   pip install git+https://github.com/ComplexSystemsIntelligence/context-response-distributions

The study data (prompts, responses, records and embeddings, about 100 MB) live in the
``data`` folder of the repository. Working in a clone is the simplest:

.. code-block:: bash

   git clone https://github.com/ComplexSystemsIntelligence/context-response-distributions
   cd context-response-distributions
   pip install -e .

With a plain ``pip install``, download the data folder once:

.. code-block:: python

   import ctxdist as cd
   cd.fetch_data()            # to ~/.ctxdist/data
   study = cd.Study()

Collecting new responses (``ctxdist.collect``) also needs ``requests`` and API keys in
``GEMINI_API_KEY`` and ``ANTHROPIC_API_KEY``: ``pip install "ctxdist[collect] @ git+https://..."``.
The analyses do not call any model.
