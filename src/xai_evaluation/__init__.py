"""
Evaluate the explanations of any method, and compare methods on the same instances, perturbations and output.

- :mod:`xai_evaluation.metrics`: do explanations describe the model, do they add up, and are they stable?
- :mod:`xai_evaluation.baselines`: SHAP, LIME and the methods of Captum, to compare with, and an adapter for new ones.
- :mod:`xai_evaluation.datasets`: synthetic data whose important features are known.

A method is a function ``explain(X, target)`` that returns one row of attributions for each instance, as an array, a
data frame or an :class:`Explanation`. Nothing here depends on T-Explainer.
"""

from .explanation import Explanation

__all__ = ["Explanation"]
