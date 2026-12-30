Methods
=======

Every interval is a 95% interval. The bootstrap intervals use a fixed random
seed, so the same data always give the same result.

Prevalence
----------

The rate is the number of texts labeled 1, :math:`k`, divided by the number of
texts, :math:`n`. Its interval is the Wilson score interval, with
:math:`\hat p = k/n` and :math:`z = 1.96`:

.. math::

   \frac{\hat p + \dfrac{z^2}{2n} \;\pm\; z\sqrt{\dfrac{\hat p(1-\hat p)}{n} + \dfrac{z^2}{4n^2}}}
        {1 + \dfrac{z^2}{n}}

For a rare outcome in a small sample, the simpler textbook interval can fall
below zero. This one cannot.

Keyword to definition ratio
---------------------------

.. math::

   \text{ratio} = \frac{\text{keyword rate}}{\text{definition rate}}

The two rates come from the same texts, so they are not independent. The
bootstrap handles this: it draws whole texts at random with replacement, 5,000
times, and recomputes the ratio each time. The interval is the middle 95% of
those ratios.

Cohen's kappa
-------------

.. math::

   \kappa = \frac{p_o - p_e}{1 - p_e}

:math:`p_o` is how often the two raters agreed. :math:`p_e` is how often they
would agree by chance, given how often each one uses each label. The interval is
a bootstrap over texts, 2,000 rounds.

Krippendorff's alpha
--------------------

.. math::

   \alpha = 1 - \frac{D_o}{D_e}

:math:`D_o` is the disagreement observed within texts, and :math:`D_e` is the
disagreement expected if labels were shuffled across texts. It reads like kappa,
works for any number of raters, and allows missing labels. Labels are treated as
unordered categories. The interval is a bootstrap over texts, 2,000 rounds.

Stability
---------

The share of texts given the same label in every run, with a Wilson interval.

Accuracy
--------

Against a reference, with a Wilson interval for each:

- **sensitivity**: true cases labeled 1, divided by all true cases
- **specificity**: non-cases labeled 0, divided by all non-cases
- **PPV**: true cases labeled 1, divided by everything labeled 1

Classifier
----------

``distill`` turns each text into weighted counts of words and word pairs
(TF-IDF) and fits a logistic regression. The probabilities it returns for the
labeled texts come from 5-fold cross-validation: the texts are split into five
parts, and each part is scored by a model trained on the other four.

Calibration
-----------

For texts :math:`i = 1, \dots, m` in a labeled random sample, with label
:math:`y_i` and probability :math:`p_i`, the difference is

.. math::

   d = \frac{1}{m}\sum_{i=1}^{m} (p_i - y_i)

Above zero, the classifier overestimates. The interval is a bootstrap over
texts, 2,000 rounds, and is left blank for groups of fewer than 10 texts.

This compares averages, because an average is what a prevalence needs. It does
not show that each single probability is right.

Corpus prevalence
-----------------

.. math::

   \text{corrected prevalence} = \bar p_{\text{corpus}} - d

The average probability over the whole corpus, minus the average error measured
on the labeled sample. The interval comes from the interval of :math:`d`, and
results are kept between 0 and 1.

It rests on two conditions: the labeled texts are a random sample of that
corpus, and the classifier did not train on the texts used to measure
:math:`d`. The interval covers error in the classifier. It does not cover error
in the labels themselves, which is why the checks in :doc:`usage_guide` come
first.
