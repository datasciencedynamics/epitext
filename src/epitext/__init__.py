"""epitext: measure how common a clinical outcome is in free text."""

from importlib.metadata import version

from epitext.calibration import calibration_check
from epitext.prevalence import prevalence, prevalence_ratio
from epitext.rater import OllamaRater, label_texts
from epitext.reliability import kappa, krippendorff_alpha, pairwise_kappa, stability

__version__ = version("epitext")
__all__ = [
    "OllamaRater",
    "calibration_check",
    "kappa",
    "krippendorff_alpha",
    "label_texts",
    "pairwise_kappa",
    "prevalence",
    "prevalence_ratio",
    "stability",
]
