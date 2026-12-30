Usage Guide
===========

Compare: keyword against definition
-----------------------------------

``prevalence`` returns the share of texts labeled 1 with a 95% interval.
``prevalence_ratio`` returns how many times higher the keyword rate is.

.. code-block:: python

   from epitext import prevalence, prevalence_ratio

   prevalence(df["keyword"])
   prevalence(df["definition"])
   prevalence_ratio(df["keyword"], df["definition"])

Both columns must hold only 0 and 1, for the same texts in the same order.
Missing values raise an error, so a blank is never counted as a 0.

.. important::

   Use a **random sample** of the texts you want to describe. If some texts were
   picked because they looked like cases, leave them out of the rate.

Label: apply a definition with an LLM
-------------------------------------

``label_texts`` sends each text to a model along with your codebook, and saves
one row per text. ``fields`` names each label and the values it can take.

A local model
~~~~~~~~~~~~~

.. code-block:: python

   from epitext import OllamaRater, label_texts

   labels = label_texts(
       texts,
       OllamaRater("qwen3.5:9b", num_ctx=16384),
       codebook=open("codebook.md").read(),
       fields={"stage": ["early", "late"], "pain": [0, 1]},
       output_file="labels.csv",
   )

Texts stay on your computer. The temperature is 0 by default. A text that may
not fit in the context window is refused with a message, so raise ``num_ctx`` if
you see one.

A hosted model
~~~~~~~~~~~~~~

.. code-block:: python

   from epitext import OpenAIRater

   rater = OpenAIRater("your-model", base_url="https://api.example.com/v1",
                       api_key_env="MY_API_KEY", temperature=0)

This works with any OpenAI-compatible API. The key is read from the environment
variable you name and is never saved. Temperature is sent only if you set it,
because some models reject it.

.. warning::

   ``OpenAIRater`` sends every text to ``base_url``. Do not use it with patient
   data, or text you have no right to share, unless you have approval.

What is saved
~~~~~~~~~~~~~

Each row holds the text's id, its labels, and the model and settings that made
them, including a fingerprint of the prompt.

- An interrupted run continues where it stopped when you run it again.
- Texts that failed are tried again on the next run.
- A file made with a different model, setting, codebook or set of fields is
  refused. One file always holds one rater.
- Labeling stops after 10 failures in a row, before a wrong setting can cost you
  money. Labels already made are kept.

Check: can the labels be trusted?
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 40 32

   * - Function
     - Question
     - Input
   * - ``kappa``
     - Do two raters agree?
     - two columns
   * - ``pairwise_kappa``
     - Does every pair of raters agree?
     - one column per rater
   * - ``krippendorff_alpha``
     - Do all the raters agree, with gaps allowed?
     - one column per rater
   * - ``stability``
     - Does one rater repeat its own labels?
     - one column per run
   * - ``accuracy``
     - Do the labels match a reference, such as experts?
     - labels and reference

Agreement
~~~~~~~~~

.. code-block:: python

   from epitext import krippendorff_alpha, pairwise_kappa

   raters = df[["rater_1", "rater_2", "rater_3"]]
   pairwise_kappa(raters)        # one row per pair
   krippendorff_alpha(raters)    # one score for all of them

Stability
~~~~~~~~~

Label the same texts several times with the temperature above 0 and a different
seed each time, then put the runs side by side:

.. code-block:: python

   from epitext import stability

   stability(runs)               # DataFrame, one column per run

For a rare outcome, read this next to ``krippendorff_alpha``. A model that
answers 0 to everything is also perfectly stable.

Accuracy
~~~~~~~~

.. code-block:: python

   from epitext import accuracy

   result = accuracy(df["llm"], df["expert"])
   result.sensitivity.rate       # share of true cases the LLM found
   result.specificity.rate       # share of non-cases it labeled 0
   result.ppv.rate               # share of its 1s that are true cases

This is the strongest check, and it needs labels made by people.

Scale up: estimate a full corpus
--------------------------------

Labeling every text in a large corpus with an LLM can be slow or expensive.
``distill`` trains a small classifier on the labels you have, which can then
score everything in seconds.

.. code-block:: python

   from epitext import calibration_by_group, corpus_prevalence, distill

   result = distill(labeled["text"], labeled["pain"])
   labeled["p"] = result.probabilities      # scored by a model that never saw the text

Check that its average probability matches the label rate, using only texts that
are a random sample of the corpus:

.. code-block:: python

   checked = labeled[labeled["stratum"] == "random"]
   calibration_by_group(checked["pain"], checked["p"], checked["source"])

Then score the corpus and correct for the error you measured:

.. code-block:: python

   scores = result.model.predict_proba(corpus["text"])[:, 1]
   corpus_prevalence(scores, checked["pain"], checked["p"])

Using another model
~~~~~~~~~~~~~~~~~~~

Pass any scikit-learn classifier that takes raw text as ``model``. For anything
else, such as a fine-tuned transformer, skip ``distill`` and give its
probabilities straight to ``corpus_prevalence``. The probabilities for the
labeled sample must come from a model that was not trained on those texts.
