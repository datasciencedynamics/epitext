Command Line
============

Every step can be run from a terminal. Input files are CSV or Parquet with one
row per text. Reading Parquet needs ``pip install "epitext[parquet]"``. Add
``--help`` to any command to see all its options.

``epitext compare``
-------------------

Keyword rate against definition rate.

.. code-block:: console

   $ epitext compare tests/fixtures/labels.csv --keyword kw_pain --definition pvps_a \
       --where "stratum == 'random' and subreddit == 'Vasectomy'"
   n = 691
   keyword     48.6% (44.9% to 52.3%), 336 texts
   definition  4.6% (3.3% to 6.5%), 32 texts
   ratio       10.5 (7.8 to 15.3)

``--where`` keeps only the rows that match a condition.

``epitext label``
-----------------

Label texts with an LLM.

.. code-block:: console

   $ epitext label texts.csv --codebook codebook.md --fields fields.json --output labels.csv

``fields.json`` holds the labels and their allowed values, for example
``{"pain": [0, 1]}``.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Meaning
   * - ``--model``
     - model name; the default is ``qwen3.5:9b``
   * - ``--temperature``
     - 0 for Ollama by default; for an API, sent only if you set it
   * - ``--seed``
     - 1 for Ollama by default; for an API, sent only if you set it
   * - ``--num-ctx``
     - context window in tokens, Ollama only; the default is 8192
   * - ``--base-url``
     - use this OpenAI-compatible API in place of Ollama; **every text is sent there**
   * - ``--api-key-env``
     - environment variable that holds the key; the default is ``OPENAI_API_KEY``
   * - ``--extra``
     - other API settings as JSON
   * - ``--id-col``, ``--text-col``
     - column names; the defaults are ``id`` and ``text``

``epitext agree``
-----------------

Agreement between two or more raters. With three or more it also prints
Krippendorff's alpha.

.. code-block:: console

   $ epitext agree tests/fixtures/labels.csv --raters pvps_a,pvps_b
   pvps_a vs pvps_b: kappa 0.942 (0.914 to 0.965), agreement 97.8%, n = 900

``epitext stability``
---------------------

Whether one rater repeats its own labels. Make each run with ``epitext label``,
using a different ``--seed`` and ``--output`` and a ``--temperature`` above 0.

.. code-block:: console

   $ epitext stability run_1.csv run_2.csv run_3.csv --field pain

``epitext distill``
-------------------

Train a classifier on the labels, check it, and estimate prevalence in a corpus.

.. code-block:: console

   $ epitext distill labeled.csv --label-col pain --corpus corpus.csv \
       --check-where "stratum == 'random'" --output scores.csv

``--check-where`` says which labeled rows are a random sample of the corpus. The
correction depends on it, so leave it out only if they all are. ``--group-col``
also checks each group.
