"""SHAP-style plots of explanations. Requires the ``plots`` extra."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_evaluation import Explanation

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def waterfall(explanation: Explanation, row: int = 0, *, max_display: int = 10) -> Axes:
    """
    Show how the attributions of one instance add up from the base value, in a new figure.
    What they add up to, ``explanation.reconstruction[row]``, is labeled ``f(x)``. If this is not the prediction, which
    is usual for ``attribution="taylor"``, the prediction is given below the axis.
    """
    import matplotlib.pyplot as plt
    import shap

    if np.isnan(explanation.base_values[row]):
        raise ValueError(
            "these attributions are slopes and do not add up; explain with the default attribution instead"
        )
    figure, explained = plt.figure(), explanation.to_shap()[row]
    explained.data = np.where(pd.isna(explained.data), "missing", explained.data.astype(object))
    shap.plots.waterfall(explained, max_display=max_display, show=False)
    axes = figure.axes[0]
    label = f"Effects on the {_explained_output(explanation[row])}"
    total, prediction = (f"{x[row]:.3f}" for x in (explanation.reconstruction, explanation.predictions))
    if total != prediction:
        label += ". The prediction is " + prediction.replace("-", "\N{MINUS SIGN}")
    axes.set_xlabel(label, labelpad=22, fontsize=12)
    _show_all_texts(figure)
    return axes


def beeswarm(explanation: Explanation, *, max_display: int = 10, label: str | None = None) -> Axes:
    """
    Summarize the attributions of many instances in a new figure, with one dot per instance and feature.
    Explain a fixed class, ``explainer(X, target=...)``, to make the signs comparable between instances. By default,
    every instance is explained for its most probable class, and the plot would mix the effects on different classes.
    """
    import matplotlib.pyplot as plt
    import shap

    if len(np.unique(explanation.targets)) > 1:
        warnings.warn(
            "This plot mixes the effects on different targets, so that signs cannot be compared between instances. "
            "Explain only one of them, e.g. explainer(X, target=1).",
            stacklevel=2,
        )
    figure = plt.figure()
    shap.plots.beeswarm(explanation.to_shap(), max_display=max_display, show=False)
    axes = figure.axes[0]
    axes.set_xlabel(label or f"Effect on the {_explained_output(explanation)}")
    _show_all_texts(figure)
    return axes


def _show_all_texts(figure: Figure) -> None:
    """Enlarge a figure around its plot, in inches, so that long names are not cut off when it is saved."""
    size, (lowest, highest) = np.asarray(figure.get_size_inches()), figure.get_tightbbox().get_points()
    before, after = np.maximum(0.1 - lowest, 0), np.maximum(highest + 0.1 - size, 0)
    larger = size + before + after
    places = [axes.get_position().get_points() * size + before for axes in figure.axes]
    figure.set_size_inches(larger)
    for axes, (lower, upper) in zip(figure.axes, places, strict=True):
        (x, y), (width, height) = lower / larger, (upper - lower) / larger
        axes.set_position((x, y, width, height))
    area = figure.subplotpars  # plt.tight_layout() assumes that the plot is here
    lower, upper = ((np.array([(area.left, area.bottom), (area.right, area.top)]) * size + before) / larger).tolist()
    area.update(*lower, *upper)


def _explained_output(explanation: Explanation) -> str:
    """Name of the explained output, with the class or position if there are several, and it is always the same."""
    targets, n_outputs = np.unique(explanation.targets), explanation.n_outputs
    has_several = explanation.output != "prediction" if n_outputs is None else n_outputs > 1
    return f"{explanation.output} of target {targets[0]}" if has_several and len(targets) == 1 else explanation.output
