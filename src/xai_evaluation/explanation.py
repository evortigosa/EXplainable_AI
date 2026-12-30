"""Container for feature attributions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import shap


@dataclass(frozen=True, eq=False, repr=False)
class Explanation:
    """
    Attributions of ``m`` predictions to ``n`` features.
    Indexing selects instances: ``explanation[3]`` and ``explanation[:10]`` are explanations too.

    Attributes
    ----------
    values : numpy.ndarray
        Attributions, shape ``(m, n)``.
    base_values : numpy.ndarray
        What the attributions are relative to, shape ``(m,)``. For T-Explainer and SHAP, this is the expected
        prediction. NaN if the attributions are not additive.
    data : numpy.ndarray
        The explained instances, shape ``(m, n)``: numbers or, if there are text, categories or dates, objects.
    predictions : numpy.ndarray
        Model output that is being explained, shape ``(m,)``.
    targets : numpy.ndarray
        Class label (or output position) of the explained output, shape ``(m,)``.
    index : numpy.ndarray
        Row labels of the explained instances, shape ``(m,)``.
    feature_names : sequence
        Names of the ``n`` features.
    output : str
        What the values refer to: ``"log-odds"``, ``"probability"``, ``"prediction"``, or, for networks with several
        classes, ``"logit"``, that of the class minus the average of all classes.
    gradients : numpy.ndarray or None
        Only from T-Explainer: slope of the explained output along each feature, in the units of ``data``, shape
        ``(m, n)``, or per day for dates and durations. It is an average over the window around the instance. If the
        attributions are additive, the median of the background data is in this window. NaN for missing values and for
        categories in a single column, which have no slope.
    remainder : numpy.ndarray or None
        Only from T-Explainer with its default attributions: the part of ``predictions - base_values`` that the effects
        of single features missed, and that was divided among them so that the attributions add up, shape ``(m,)``.
        Attributions can be far off if it is more than a quarter as large as the sum of their absolute values.
        T-Explainer warns if this is the case for all instances of a call taken together. If it is small, the sum is
        right, but single attributions can still be inexact.
    n_outputs : int or None
        Number of outputs of the model. If it is 1, ``targets`` says nothing, and the plots do not mention it.
    """

    values: np.ndarray
    base_values: np.ndarray
    data: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    index: np.ndarray
    feature_names: Sequence[Any]
    output: str = "prediction"
    gradients: np.ndarray | None = None
    remainder: np.ndarray | None = None
    n_outputs: int | None = None

    def __repr__(self) -> str:
        size = f"{len(self)} predictions, {len(self.feature_names)} features"
        return f"<Explanation of {size}, effects on the {self.output}>"

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, rows: Any) -> Explanation:
        if isinstance(rows, (int, np.integer)):
            rows = [rows]
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "feature_names"}
        return replace(self, **{name: array[rows] for name, array in arrays.items() if isinstance(array, np.ndarray)})

    @property
    def reconstruction(self) -> np.ndarray:
        """
        What the attributions add up to, ``base_values + values.sum(axis=1)``, to compare with ``predictions``.
        Both are the same for SHAP values and for the default attributions of T-Explainer, which divides the
        ``remainder`` among the features that interact, or leaves it out, with a warning, if changes of single features
        show no interactions. For ``attribution="taylor"`` and LIME, this is only an approximation.
        """
        return self.base_values + self.values.sum(axis=1)

    def merge(self, groups: Mapping[Any, Sequence[Any]]) -> Explanation:
        """
        Combine columns into one feature each, for example those of a one-hot encoded category.
        ``explanation.merge({"color": ["color_red", "color_blue"]})`` has a feature "color" instead of the two columns.
        Its attribution is the sum of theirs, so that rankings and plots show what the category as a whole contributes.
        Its value in ``data`` is the name of the column with a 1, "other" if all are 0, and a text with all values if
        the columns are not one-hot encoded. It has no slope.
        """
        names = list(self.feature_names)
        places: dict[Any, list[int]] = {}
        for feature, columns in groups.items():
            unknown = [column for column in columns if column not in names]
            if unknown:
                raise ValueError(f"unknown columns of {feature!r}: {unknown}")
            if not len(columns):
                raise ValueError(f"{feature!r} has no columns")
            places[feature] = [names.index(column) for column in columns]
        used = [i for columns in places.values() for i in columns]
        if len(set(used)) < len(used):
            raise ValueError("a column can belong to only one feature")
        for i in sorted(set(range(len(names))) - set(used)):
            if names[i] in places:
                raise ValueError(f"there is a column {names[i]!r} already")
            places[names[i]] = [i]

        features = sorted(places, key=lambda feature: min(places[feature]))  # each in the place of its first column
        data = np.empty((len(self), len(features)), dtype=object)
        slopes = np.full(data.shape, np.nan)
        for j, feature in enumerate(features):
            columns = places[feature]
            if len(columns) == 1:
                data[:, j] = self.data[:, columns[0]]
                slopes[:, j] = np.nan if self.gradients is None else self.gradients[:, columns[0]]
            else:
                data[:, j] = [_one_value(row, [names[i] for i in columns]) for row in self.data[:, columns]]
        return replace(
            self,
            values=np.column_stack([self.values[:, places[feature]].sum(axis=1) for feature in features]),
            data=data,
            feature_names=features,
            gradients=None if self.gradients is None else slopes,
        )

    def to_frame(self) -> pd.DataFrame:
        """Attributions as a data frame with one row per instance."""
        return pd.DataFrame(self.values, index=self.index, columns=list(self.feature_names))

    def ranking(self, row: int = 0) -> pd.Series:
        """
        Attributions of the instance at position ``row``, from the most to the least important feature.
        Importance is the magnitude of an attribution; its sign is the direction of the effect.
        """
        order = np.argsort(-np.abs(self.values[row]), kind="stable")
        names = np.asarray(self.feature_names, dtype=object)
        return pd.Series(self.values[row][order], index=names[order], name=self.index[row])

    def to_shap(self) -> shap.Explanation:
        """
        Convert to a :class:`shap.Explanation`, for use with SHAP's plots.
        They only know numbers and text, so that dates and missing categories become text.
        """
        import shap

        data = self.data
        if data.dtype == object:
            data = data.copy()
            for column in data.T:
                if not all(isinstance(value, (float, np.number)) for value in column):
                    column[:] = [_as_text(value) for value in column]
        return shap.Explanation(
            values=self.values,
            base_values=self.base_values,
            data=data,
            feature_names=[str(name) for name in self.feature_names],
        )


def _one_value(values: np.ndarray, names: list[Any]) -> str:
    """The values of several columns as a text: the name of the category if they are one-hot encoded."""
    are_numbers = all(isinstance(value, (float, np.number)) for value in values)
    if are_numbers and np.isin(values, (0, 1)).all() and values.sum() <= 1:
        return str(names[values.argmax()]) if values.any() else "other"
    return ", ".join(_as_text(value) for value in values)


def _as_text(value: Any) -> str:
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "missing"
    return f"{value:g}" if isinstance(value, (float, np.number)) else str(value)
