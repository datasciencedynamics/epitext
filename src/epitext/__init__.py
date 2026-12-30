"""epitext: measure how common a clinical outcome is in free text."""

from importlib.metadata import version

from epitext.prevalence import prevalence, prevalence_ratio

__version__ = version("epitext")
__all__ = ["prevalence", "prevalence_ratio"]
