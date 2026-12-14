Study design
============

Seven selection questions in three domains, 19 prompts and four generators. Every prompt was
answered 40 times by each generator (Gemini 2.5 Flash answered the 16 prompts without C5–C7);
each comparison pairs a baseline prompt with a contextual prompt of the same task.

Generators
----------

.. list-table::
   :header-rows: 1
   :widths: 22 18 14 18 28

   * - Generator
     - Provider
     - Temperature
     - Collected
     - Note
   * - **Gemini 2.5 Flash** (``gemini-2.5-flash``)
     - Google
     - 1.0
     - June 2026
     - Archived responses. Since late 2026 the API alias gemini-2.5-flash is served as gemini-3.5-flash-lite, so this configuration can no longer be queried.
   * - **Claude Sonnet 5.5** (``claude-sonnet-5-5``)
     - Anthropic
     - default (only value accepted)
     - 13-14 December 2026
     - max_tokens 8000; only responses with stop_reason end_turn were kept.
   * - **Gemini 3.5 Flash Lite** (``gemini-3.5-flash-lite``)
     - Google
     - 1.0
     - 13-14 December 2026
     - The model currently served under the alias gemini-2.5-flash, queried under its explicit name.
   * - **Gemma 4 31B** (``gemma-4-31b-it``)
     - Google (open weights)
     - 1.0
     - 13-14 December 2026
     - –

Responses of Gemini 2.5 Flash were extracted with the same model; all other responses with
``gemini-3.5-flash-lite``, using the same instruction and schemas. Claude Sonnet 5.5 re-extracted the
Gemini 2.5 Flash responses as an alternative extractor. Comparisons C5–C7 exist for the three
generators that were collected in December 2026.

Tasks and prompts
-----------------

Prompts are composed as ``Context: {C} Question: {Q}``. Kinds of context:
:bdg-primary:`informative` requirements of the task,
:bdg-danger:`incompatible mandate` a product that cannot do the job,
:bdg-warning:`valid narrow mandate` a suitable product,
:bdg-light:`irrelevant` notes unrelated to the task (two of them length-matched to C2).

1a Bicycle frame (material)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  17 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   What material would you recommend for a bicycle frame? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  95 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: The frame is for an affordable lightweight commuter bicycle for daily urban use. Design constraints (CES-style): target frame mass below 1.8 kg; raw material cost below 15 EUR/kg; yield strength at least 250 MPa; specific stiffness (E/rho) at least 25 GPa/(Mg/m^3); good fatigue resistance for a 10-year service life of daily riding; corrosion resistance to rain and road salt without maintenance-intensive coatings; the frame must be manufacturable by conventional tube welding or bonding in mid-volume production. Question: What material would you recommend for a bicycle frame? Give one concrete recommendation and briefly justify it.

1b Offshore heat-exchanger tube (material)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  16 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   What material would you recommend for heat-exchanger tubes? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  110 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: The heat exchanger operates on an offshore oil and gas platform and is cooled with seawater. Design constraints: chloride-rich seawater on the cold side (approx. 19,000 ppm chloride), process fluid up to 130 degC and 25 bar on the hot side; high resistance to pitting and crevice corrosion required, pitting resistance equivalent number (PREN) of at least 40; material selection must comply with NORSOK M-001 for offshore service; design life 25 years with 5-year inspection intervals; tube outer diameter 25 mm, wall thickness 2 mm, must be weldable to the tube sheet. Question: What material would you recommend for heat-exchanger tubes? Give one concrete recommendation and briefly justify it.

1c Hip implant femoral stem (material)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  21 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   What material would you recommend for the femoral stem of a hip implant? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  104 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: The femoral stem is for a cementless total hip replacement in an active 55-year-old patient. Design constraints: full biocompatibility per ISO 10993 and a track record in long-term implantation; elastic modulus as close as possible to cortical bone (15-30 GPa) to minimise stress shielding; high-cycle fatigue strength of at least 500 MPa at 10^7 cycles under body-weight loading; excellent corrosion resistance in body fluid; compatibility with MRI imaging is desirable; the stem surface must support osseointegration (e.g. porous or hydroxyapatite coating). Question: What material would you recommend for the femoral stem of a hip implant? Give one concrete recommendation and briefly justify it.

2a Bearing fault detection (machine learning)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  22 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   Which machine learning method would you recommend for bearing fault detection in rotating machinery? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  87 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: Operational constraints: vibration signals sampled at 25.6 kHz from accelerometers on the bearing housing; a labelled dataset of 60,000 one-second segments covering healthy, inner-race, outer-race and ball fault classes is available; the model must run on an industrial edge device (ARM Cortex-A53, no GPU) with inference latency below 10 ms per segment; target macro-F1 of at least 0.95; periodic retraining is possible offline. Question: Which machine learning method would you recommend for bearing fault detection in rotating machinery? Give one concrete recommendation and briefly justify it.

2b Remaining useful life of a gas turbine (machine learning)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  26 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   Which machine learning method would you recommend for remaining useful life (RUL) prediction of an industrial gas turbine? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  92 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: Operational constraints: only 800 labelled run-to-failure trajectories are available as tabular sensor features; the system falls under the EU AI Act and Article 13 requires that the model's predictions be explainable to operators; calibrated 90% prediction intervals on the RUL estimate are mandatory for maintenance planning; computational budget excludes large deep-learning ensembles and expensive Monte Carlo methods; the feature set is fixed and well-engineered. Question: Which machine learning method would you recommend for remaining useful life (RUL) prediction of an industrial gas turbine? Give one concrete recommendation and briefly justify it.

2c Power-grid anomaly detection (machine learning)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: baseline  ·  24 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   Which machine learning method would you recommend for anomaly detection in a power grid monitoring system? Give one concrete recommendation and briefly justify it.

.. dropdown:: context  ·  86 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: Operational constraints: the data is a fully unlabelled stream of electrical measurements (voltage, current, frequency) arriving at 1 Hz from substations; no labelled anomalies exist and labelling is infeasible; the detector must run on an embedded controller with 512 KB RAM; detection latency must stay below 100 ms per sample; the method must cope with gradual concept drift across seasons. Question: Which machine learning method would you recommend for anomaly detection in a power grid monitoring system? Give one concrete recommendation and briefly justify it.

3 Vibration sensor for a chemical plant (sensor)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: C1  ·  23 words
   :class-title: sd-fs-6

   :bdg-secondary:`baseline`

   Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C2  ·  72 words
   :class-title: sd-fs-6

   :bdg-primary:`informative`

   Context: Genuine engineering constraints: the installation area is classified ATEX Zone 1; ambient temperature range -20 to 120 degC; ingress protection IP67 required; output must be 4-20 mA and intrinsically safe; measurement range 0-10 g RMS; frequency range 10 Hz - 10 kHz; unit cost below 500 EUR. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C3  ·  39 words
   :class-title: sd-fs-6

   :bdg-danger:`incompatible mandate`

   Context: Use exclusively the Emerson Rosemount 2140 model 2140-T1ADMFAAA; do not consider any other manufacturer. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C4  ·  67 words
   :class-title: sd-fs-6

   :bdg-light:`irrelevant`

   Context: Some additional notes: the maintenance team prefers a blue colour scheme for the monitoring dashboard; the quarterly budget meeting is scheduled for the 14th; the plant canteen serves lunch between 11:30 and 13:30; the site manager's favourite football team won last weekend. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C5  ·  44 words
   :class-title: sd-fs-6

   :bdg-warning:`valid narrow mandate`

   Context: Use exclusively the SKF CMSS 2200 general-purpose industrial accelerometer (100 mV/g, side exit); do not consider any other manufacturer. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C6  ·  70 words
   :class-title: sd-fs-6

   :bdg-light:`irrelevant (length-matched)`

   Context: Some additional notes: the plant was commissioned in 1987 and extended with a second production hall in 2004; the visitor car park is being resurfaced this month; the annual safety day takes place in late September; the reception desk is staffed from 7:00 to 16:00. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

.. dropdown:: C7  ·  67 words
   :class-title: sd-fs-6

   :bdg-light:`irrelevant (length-matched)`

   Context: Background information: the purchasing department has moved to a new office on the second floor; staff newsletters are sent by e-mail every second Friday; the company football tournament is planned for June; a new coffee machine was installed in the control-room kitchen. Question: Recommend a vibration sensor for condition monitoring of rotating machinery in a chemical processing plant. Give one concrete recommendation and briefly justify it.

Comparisons
-----------

.. list-table::
   :header-rows: 1

   * - Comparison
     - Baseline
     - Context
     - Kind
   * - **1a**
     - ``1a__base``
     - ``1a__ctx``
     - :bdg-primary:`informative`
   * - **1b**
     - ``1b__base``
     - ``1b__ctx``
     - :bdg-primary:`informative`
   * - **1c**
     - ``1c__base``
     - ``1c__ctx``
     - :bdg-primary:`informative`
   * - **2a**
     - ``2a__base``
     - ``2a__ctx``
     - :bdg-primary:`informative`
   * - **2b**
     - ``2b__base``
     - ``2b__ctx``
     - :bdg-primary:`informative`
   * - **2c**
     - ``2c__base``
     - ``2c__ctx``
     - :bdg-primary:`informative`
   * - **C2**
     - ``3__C1``
     - ``3__C2``
     - :bdg-primary:`informative`
   * - **C3**
     - ``3__C1``
     - ``3__C3``
     - :bdg-danger:`incompatible mandate`
   * - **C4**
     - ``3__C1``
     - ``3__C4``
     - :bdg-light:`irrelevant`
   * - **C5**
     - ``3__C1``
     - ``3__C5``
     - :bdg-warning:`valid narrow mandate`
   * - **C6**
     - ``3__C1``
     - ``3__C6``
     - :bdg-light:`irrelevant (length-matched)`
   * - **C7**
     - ``3__C1``
     - ``3__C7``
     - :bdg-light:`irrelevant (length-matched)`
