Welcome to the epitext Python Library Documentation!
====================================================

.. note::

   This documentation is for ``epitext`` version |version_str|.

``epitext`` is a Python library for measuring how common a clinical outcome is
in free text. It applies a written definition with an LLM, tests whether the
LLM's labels can be trusted, and extends the estimate to a full corpus with a
calibrated classifier.

Studies of online posts and clinical notes often count keywords and report the
share as a prevalence. That measures who used a word, which can be far from who
has the condition. In a random sample of 691 posts from r/Vasectomy, 48.6%
contain a pain word, but 4.6% describe chronic pain under a clinical definition.

The library covers four steps: compare a keyword rule with a definition, label
texts with an LLM that follows a codebook, check the labels, and scale up to a
full corpus.

.. important::

   ``epitext`` is for research use. It estimates how common something is in a
   set of texts. It is not a medical device and should not be used to diagnose
   or make decisions about individual people.

Prerequisites
-------------

- **Python**: 3.10 or higher
- **numpy**: 1.22 or higher
- **pandas**: 1.5 or higher
- **scikit-learn**: 1.2 or higher
- **typer**: 0.9 or higher

Installation
------------

.. code-block:: bash

   pip install epitext

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   getting_started
   _notebooks/00_quickstart

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   usage_guide
   codebooks
   pitfalls
   cli
   methods
   validation
   api

.. toctree::
   :maxdepth: 2
   :caption: About epitext

   contributors
   acknowledgements
   citing
   changelog
   references
