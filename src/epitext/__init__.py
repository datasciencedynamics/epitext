"""epitext: measure how common a clinical outcome is in free text."""

from importlib.metadata import version

from epitext.calibration import calibration_by_group, calibration_check, corpus_prevalence
from epitext.distill import distill
from epitext.prevalence import prevalence, prevalence_ratio
from epitext.rater import OllamaRater, OpenAIRater, label_texts
from epitext.reliability import accuracy, kappa, krippendorff_alpha, pairwise_kappa, stability

__version__ = version("epitext")
__all__ = [
    "OllamaRater",
    "OpenAIRater",
    "accuracy",
    "calibration_by_group",
    "calibration_check",
    "corpus_prevalence",
    "distill",
    "kappa",
    "krippendorff_alpha",
    "label_texts",
    "pairwise_kappa",
    "prevalence",
    "prevalence_ratio",
    "stability",
]
