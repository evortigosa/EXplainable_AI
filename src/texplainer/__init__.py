"""T-Explainer: deterministic feature attributions for any tabular model."""

from xai_evaluation import Explanation

from .explainer import TExplainer

__version__ = "0.2.0"
__all__ = ["Explanation", "TExplainer", "__version__"]
