Common Pitfalls
===============

**Reading agreement as accuracy.** Two LLMs can agree and share the same
mistake. Have qualified people label a random sample and use ``accuracy``.

**Reporting a rate from texts picked to find cases.** Extra likely cases help
when training a classifier, but they inflate a prevalence. Mark which texts were
sampled at random, and use only those for rates and calibration.

**Leaving the temperature at its default.** At its default temperature, a local
model mislabeled a clear case in 2 of 10 tries; at temperature 0 it labeled the
case correctly. Where you cannot set the temperature, report ``stability``.

**Assuming keywords only overcount.** In the r/Vasectomy sample, a pain word
overcounted chronic pain about tenfold. In antidepressant reviews, counting
"withdraw" undercounted withdrawal symptoms by about a third.

**Trusting an average.** Errors in opposite directions cancel out. Use
``calibration_by_group`` to see each group.

**Reading a small difference as good calibration.** Look at the interval. With
15 texts, a difference of half a point came with an interval of almost 20 points
either way.

**Reweighting classes before estimating prevalence.** Options such as
``class_weight="balanced"`` help find rare cases but raise every probability.
``distill`` leaves them off for this reason.

**Counting copies.** About half of one subreddit in the example study was
stories copied from other sites, some with the outcome written in the text. Read
some of your texts before labeling them.

**Stretching the result.** Prevalence among forum posts describes the posts. It
is not prevalence among patients.
