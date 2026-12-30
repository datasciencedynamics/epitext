Getting Started
===============

These examples use the label file in the
`repository <https://github.com/datasciencedynamics/epitext>`_, so they run from
a clone without a model or an API key. Each row is one post, and each label is a
0 or a 1.

.. code-block:: python

   import pandas as pd

   df = pd.read_csv("tests/fixtures/labels.csv")
   vas = df[(df["stratum"] == "random") & (df["subreddit"] == "Vasectomy")]

How common is it?
-----------------

.. code-block:: python

   from epitext import prevalence

   prevalence(vas["pvps_a"])
   # rate 0.046, 95% CI 0.033 to 0.065, 32 of 691

How far off is the keyword count?
---------------------------------

.. code-block:: python

   from epitext import prevalence_ratio

   prevalence_ratio(vas["kw_pain"], vas["pvps_a"])
   # ratio 10.5, 95% CI 7.8 to 15.3

The keyword count is about ten times the rate under the definition.

Do two raters agree?
--------------------

.. code-block:: python

   from epitext import kappa

   kappa(df["pvps_a"], df["pvps_b"])
   # kappa 0.942, 95% CI 0.914 to 0.965, agreement 97.8%, n = 900

Kappa is 0 when raters agree only as often as chance would give, and 1 when they
agree every time.

Label your own texts
--------------------

Install `Ollama <https://ollama.com>`_, get a model, and write down your
definition in a text file:

.. code-block:: bash

   ollama pull qwen3.5:9b

.. code-block:: python

   from epitext import OllamaRater, label_texts

   labels = label_texts(
       texts,                                # DataFrame with "id" and "text"
       OllamaRater("qwen3.5:9b"),
       codebook=open("codebook.md").read(),
       fields={"pain": [0, 1]},
       output_file="labels.csv",
   )

The model runs on your computer, so no text leaves it.

See :doc:`_notebooks/00_quickstart` for a worked example with output,
:doc:`usage_guide` for every step, and :doc:`codebooks` for writing a definition.

Table of Contents
-----------------

**Getting Started**

- :doc:`index`
- :doc:`getting_started`
- :doc:`_notebooks/00_quickstart`

**Documentation**

- :doc:`usage_guide`
- :doc:`codebooks`
- :doc:`pitfalls`
- :doc:`cli`
- :doc:`methods`
- :doc:`validation`
- :doc:`api`

**About epitext**

- :doc:`contributors`
- :doc:`acknowledgements`
- :doc:`citing`
- :doc:`changelog`
- :doc:`references`
