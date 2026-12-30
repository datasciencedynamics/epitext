"""epitext: measure how common a clinical outcome is in free text."""

from importlib.metadata import version

from epitext.calibration import calibration_check
from epitext.prevalence import prevalence, prevalence_ratio
from epitext.reliability import kappa, krippendorff_alpha, pairwise_kappa

__version__ = version("epitext")
__all__ = [
    "calibration_check",
    "kappa",
    "krippendorff_alpha",
    "pairwise_kappa",
    "prevalence",
    "prevalence_ratio",
]
