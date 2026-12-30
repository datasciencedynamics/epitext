API Reference
=============

Most functions return a small named result. Read its parts by name, for example
``result.rate``.

Prevalence
----------

.. autofunction:: epitext.prevalence

.. autofunction:: epitext.prevalence_ratio

Labeling
--------

.. autoclass:: epitext.OllamaRater

.. autoclass:: epitext.OpenAIRater

.. autofunction:: epitext.label_texts

Agreement and accuracy
----------------------

.. autofunction:: epitext.kappa

.. autofunction:: epitext.pairwise_kappa

.. autofunction:: epitext.krippendorff_alpha

.. autofunction:: epitext.stability

.. autofunction:: epitext.accuracy

Classifier and calibration
--------------------------

.. autofunction:: epitext.distill

.. autofunction:: epitext.calibration_check

.. autofunction:: epitext.calibration_by_group

.. autofunction:: epitext.corpus_prevalence

Adding another provider
-----------------------

``label_texts`` accepts any object with two things:

``settings``
   A dictionary with the model name and everything that affects its answers. It
   is saved with every label.

``label(system, text, schema)``
   A method that sends the instructions and one text to the model, and returns
   its answer as a dictionary that follows the JSON schema.

Raise ``ValueError`` when one text fails, and
``epitext.rater.RaterUnavailable`` when the model cannot be reached at all.
