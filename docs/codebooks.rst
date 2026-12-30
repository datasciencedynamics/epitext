Writing a Codebook
==================

A codebook is the written definition the LLM follows. It is also what a reader
needs to judge your result, so publish it with your study.

An example
----------

This is the codebook used in the :doc:`validation <validation>` against human
labels. It asks whether someone reviewing an antidepressant had withdrawal
symptoms.

.. literalinclude:: ../examples/psytar/codebook.md
   :language: markdown

The matching ``fields`` are ``{"withdrawal": [0, 1]}``.

What makes one work
-------------------

**Say who it applies to.** Decide whether the author's own experience counts, and
what to do with a story about someone else.

**Put a number on it.** "Chronic pain" can mean many things. "Pain three months
or more after the procedure" can be checked against the text.

**List what does not count.** Most keyword errors come from fears, questions,
warnings and denials. Name each one as a ``0``.

**Decide the hard cases in advance.** Say what to do when the text is unclear.
Choosing ``0`` keeps the rate on the careful side.

**Name the labels exactly.** Use the same names and values in the codebook and
in ``fields``. The model can only answer with the values you list.

**Keep it short.** The codebook is sent with every text and takes up room in the
model's context window.

A good order to work in
-----------------------

1. Read 50 or so texts to learn how people describe the outcome.
2. Write the codebook.
3. Label a small batch and read the ones where two raters disagree.
4. Fix what was unclear in the codebook.
5. Freeze it, then label the texts you will report on. Do not count the batch
   you used to improve it.

Changing the codebook after you see the results is the same problem as changing
a hypothesis after seeing the data. ``epitext`` saves a fingerprint of the
prompt with every label, and refuses to mix two versions in one file.
