Validation
==========

Against labels made by people
-----------------------------

The PsyTAR dataset (Zolnoori et al. 2019) holds 891 patient reviews of
antidepressants, each labeled by people. The outcome is the reviewer's own
withdrawal symptoms, which people marked in 24.8% of reviews. The definition
and both keyword rules were fixed before any result was seen.

.. list-table:: Rates
   :header-rows: 1
   :widths: 40 30 30

   * -
     - Rate (95% CI)
     - Compared with people
   * - People
     - 24.8% (22.1 to 27.7)
     -
   * - **Qwen3.5 9B with a definition**
     - **23.3%** (20.7 to 26.2)
     - 0.94 (0.87 to 1.02)
   * - Keywords, "withdraw" only
     - 15.9% (13.7 to 18.5)
     - 0.64 (0.56 to 0.72)
   * - Keywords, broad list
     - 28.4% (25.5 to 31.4)
     - 1.14 (1.04 to 1.27)

.. list-table:: Agreement with people, review by review
   :header-rows: 1
   :widths: 28 18 18 18 18

   * -
     - Sensitivity
     - Specificity
     - PPV
     - Kappa
   * - **Qwen3.5 9B with a definition**
     - 78.7% (72.9 to 83.6)
     - 94.9% (93.0 to 96.3)
     - 83.7% (78.0 to 88.1)
     - **0.751** (0.701 to 0.802)
   * - Keywords, "withdraw" only
     - 52.9% (46.4 to 59.4)
     - 96.3% (94.5 to 97.5)
     - 82.4% (75.3 to 87.8)
     - 0.559 (0.495 to 0.623)
   * - Keywords, broad list
     - 74.2% (68.1 to 79.5)
     - 86.7% (83.9 to 89.1)
     - 64.8% (58.8 to 70.4)
     - 0.581 (0.519 to 0.641)

The model ran on a laptop at temperature 0. It missed 47 of the 221 true
cases and wrongly added 34 others. Those errors partly cancel, which is why its
overall rate is closer to the human rate than its sensitivity suggests. The people disagreed with each other too: the dataset's
authors report a kappa of 0.78 between coders for sentence labels.

The code and codebook are in
`examples/psytar <https://github.com/datasciencedynamics/epitext/tree/main/examples/psytar>`_.
The reviews belong to AskaPatient and are not included.

Against a completed study
-------------------------

`pvps_reddit <https://github.com/datasciencedynamics/pvps_reddit>`_ is a study
of post-vasectomy pain syndrome on Reddit. The ``epitext`` test suite recomputes
its results from the stored labels, and all of them match to the reported
precision.

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Result
     - Value (95% CI)
   * - Posts with a pain word, r/Vasectomy, n = 691
     - 48.6%
   * - Posts that meet the definition
     - 4.6% (3.3 to 6.5)
   * - Ratio
     - 10.5 (7.8 to 15.3)
   * - Kappa, chronic pain, two LLMs, n = 900
     - 0.942 (0.914 to 0.965)
   * - Kappa, stage
     - 0.920 (0.898 to 0.941)
   * - Kappa, regret
     - 0.802 (0.717 to 0.875)
   * - Kappa, secondhand report
     - 0.711 (0.608 to 0.800)

The models used as raters are named in that repository. These kappas show that
two LLMs agree with each other. They do not show that either is correct.

Correcting a biased classifier
------------------------------

A TF-IDF classifier trained on that study's labels averaged 8.2% across 20,588
r/Vasectomy posts, too high because its training sample held extra cases. The
corrected estimate was 4.1% (2.9 to 5.3). The labels themselves give 4.5%.
