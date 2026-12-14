ctxdist: how context shapes LLM recommendations
===============================================

.. image:: _static/banner.png
   :alt: ctxdist
   :class: fc-banner

Ask a language model the same engineering question forty times and you receive forty
answers that are similar but not identical. In embedding space they form a *response
cloud*. Adding context to the question (requirements, a mandated product, or notes that
have nothing to do with the task) moves this cloud and changes its shape. **ctxdist**
measures that change and reads it together with what the answers actually say.

The package and this site accompany the article *How Context Shapes LLM Recommendations:
An Embedding-Based Analysis of Response Distributions* (Abonyi, Nagy, Süle; Journal of
Intelligent Information Systems). The study asks seven selection questions about
materials, machine-learning methods and vibration sensors, under 19 prompts, to four
generators from three model families, and compares 45 baseline and context clouds.

.. raw:: html

   <div class="fc-key">
   <p><b>Main result.</b> Informative context changed every response distribution, but it did not
   necessarily make the answers more uniform: spread grew in some tasks and shrank in others, while
   the share of answers that met the stated constraints rose in every task where it could be checked.
   Compactness of a response cloud is therefore not a proxy for the usefulness of the answers.</p>
   </div>

Data and code are archived on Zenodo: `doi:10.5281/zenodo.25177185 <https://doi.org/10.5281/zenodo.25177185>`_.

.. code-block:: bash

   pip install git+https://github.com/ComplexSystemsIntelligence/context-response-distributions

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Method
      :link: concepts
      :link-type: doc
      :class-card: fc-blue

      From prompts to response clouds: extraction, embedding, spread and local dispersion,
      two-sample tests, noise floors and the entity layer.

   .. grid-item-card:: Study design
      :link: design
      :link-type: doc
      :class-card: fc-sky

      Seven tasks, 19 prompts with informative, mandating and irrelevant contexts, and
      four generators.

   .. grid-item-card:: Results
      :link: results
      :link-type: doc
      :class-card: fc-verm

      Spread moves in both directions, constraint satisfaction rises, irrelevant context
      barely matters, and what the direction depends on.

   .. grid-item-card:: Example gallery
      :link: auto_examples/index
      :link-type: doc
      :class-card: fc-green

      Runnable examples: loading the study, drawing response clouds, computing descriptors
      and tests, and every figure of the results.

   .. grid-item-card:: Data and reproduction
      :link: data
      :link-type: doc
      :class-card: fc-orange

      Prompts, 2 920 responses, structured records and embeddings by generator; the notebook
      that recomputes every table.

   .. grid-item-card:: API reference
      :link: api/index
      :link-type: doc
      :class-card: fc-pink

      Geometry, inference, entity families and constraint checks, data access, analyses,
      figures and data collection.

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   concepts
   design
   results
   auto_examples/index
   data
   reproduce
   api/index
   citing
