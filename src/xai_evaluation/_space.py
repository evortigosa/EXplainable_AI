"""The values that the features of a data set can take."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


class FeatureSpace:
    """
    What background data reveals about the values each feature can take.

    Parameters
    ----------
    data
        Background data, shape ``(N, n)``.
    groups
        Positions of the columns that one-hot encode each categorical feature. A category may be left out of
        the encoding (as ``pandas.get_dummies(drop_first=True)`` does) if it occurs in ``data``. A single column that
        is not binary has a number for each category, which is neither limited by ``bounds`` nor an outlier.
    bounds
        ``(low, high)``, each a number or one value per feature. By default, the extremes of ``data`` without outliers.
    names
        Names of the features for error messages. By default, their positions.

    Attributes
    ----------
    low, high : numpy.ndarray
        The bounds.
    range : numpy.ndarray
        Distance between the bounds.
    spread : numpy.ndarray
        Unit for changes of a feature: the distance between the given bounds or, by default, the range that evenly
        spread values with the same 5th and 95th percentiles would have. Unlike the range of ``data``, it hardly depends
        on long tails and on the number of rows.
    mean : numpy.ndarray
        Average of each feature, where values beyond the bounds count as equal to the bounds. A single extreme value
        would otherwise move the mean, and with it everything that is relative to it.
    median : numpy.ndarray
        Median of each feature, which is one of the values in ``data``.
    """

    def __init__(
        self, data: np.ndarray, groups: Sequence[Sequence[int]] = (), bounds: tuple[Any, Any] | None = None,
        names: Sequence[Any] | None = None,
    ) -> None:
        self._names = list(range(data.shape[1])) if names is None else list(names)
        # A single column that is always 0 or always 1 does not tell whether the other value is a category at all.
        groups = [c for c in groups if len(c) > 1 or not _is_binary(data[:, c[0]]) or np.ptp(data[:, c[0]]) > 0]
        self.codes = [columns[0] for columns in groups if len(columns) == 1 and not _is_binary(data[:, columns[0]])]
        """Columns with a number for each category."""
        low, high = limits_without_outliers(data) if bounds is None else bounds
        self.low = np.array(np.broadcast_to(np.asarray(low, dtype=float), data.shape[1]))
        self.high = np.array(np.broadcast_to(np.asarray(high, dtype=float), data.shape[1]))
        self.low[self.codes], self.high[self.codes] = data[:, self.codes].min(axis=0), data[:, self.codes].max(axis=0)
        if not (np.isfinite(self.low) & np.isfinite(self.high) & (self.low <= self.high)).all():
            raise ValueError("feature_range must be (low, high), finite and with low <= high")
        self.median = np.quantile(data, 0.5, axis=0, method="lower")
        outside = np.flatnonzero((self.median < self.low) | (self.median > self.high))
        if len(outside):
            names = [self._names[i] for i in outside]
            raise ValueError(f"at least half of the values of {names} are outside feature_range")
        self.range = self.high - self.low
        inside = np.clip(data, self.low, self.high)
        self.spread = self.range if bounds is not None else np.minimum(_robust_range(inside), self.range)
        self.mean = inside.mean(axis=0)
        self.levels = {i: v for i, column in enumerate(inside.T) if (v := _levels(column)) is not None}
        """Observed values of every discrete feature, i.e. of features whose values repeat or are codes."""
        self.levels |= {i: np.unique(data[:, i]) for i in self.codes}
        one_hot = [columns for columns in groups if columns[0] not in self.codes]
        self.groups = [(np.asarray(columns), bool((data[:, columns].sum(axis=1) == 0).any())) for columns in one_hot]
        """Columns of every one-hot encoded feature, and whether its encoding omits one category."""
        self.check_categories(data)

    def check_categories(self, X: np.ndarray) -> None:
        """
        Raise if a row of ``X`` does not encode exactly one known category of every categorical feature.
        A single column that only has the category 0 or 1 in the background data is not checked.
        """
        for i in self.codes:
            unknown = ~np.isin(X[:, i], self.levels[i])
            if unknown.any():
                raise ValueError(
                    f"{unknown.sum()} of {len(X)} rows have a category in {self._names[i]!r} that does not occur in "
                    f"the background data, the first one at position {unknown.argmax()}. Add rows with it to the "
                    "background data, or replace it."
                )
        for columns, omits_one in self.groups:
            active, is_encoded = X[:, columns].sum(axis=1), np.isin(X[:, columns], (0, 1)).all(axis=1)
            wrong = ~is_encoded | (active > 1) | ((active < 1) & (not omits_one))
            if wrong.any():
                advice = (
                    "If their category is new or missing, replace it first, e.g. by the most frequent one. A category "
                    "without a column must occur in the background data."
                    if is_encoded.any() or len(columns) == 1
                    else "The values must be 0 and 1. If a pipeline scales them, explain the steps after the encoder, "
                    "e.g. pipeline[1:] with the data from pipeline[:1].transform(...)."
                )
                raise ValueError(
                    f"{wrong.sum()} of {len(X)} rows do not one-hot encode a known category in the columns "
                    f"{[self._names[i] for i in columns]}, the first one at position {wrong.argmax()}. {advice}"
                )


def limits_without_outliers(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Smallest and largest value of each feature, not counting outliers such as -999 for a missing value.
    Outliers are found among the values of all rows and among the distinct values, where a code for missing values
    counts only once, however many rows have it. If half of the rows have it, it is not an outlier.
    """
    low, high = _limits(data)
    median = np.quantile(data, 0.5, axis=0, method="lower")
    for i, column in enumerate(data.T):
        [lowest], [highest] = _limits(np.unique(column)[:, None])
        if lowest <= median[i] <= highest:
            low[i], high[i] = max(low[i], lowest), min(high[i], highest)
    return low, high


def _limits(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Limits of each column without values that are far from all others.
    These are farther from the median than five times the distance between the 5th and 95th percentiles. If the 25th and
    75th percentiles are equal, because most values are the same, the 1st and 99th percentiles are used instead. If
    these are equal too, no value counts as an outlier. A single outlier is thus found among 12 values or more, or about
    50 if most are the same.
    """
    q01, q05, q25, median, q75, q95, q99 = np.quantile(
        data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], axis=0, method="nearest"
    )
    extent = 5 * np.where(q75 > q25, q95 - q05, q99 - q01)
    regular = (np.abs(data - median) <= extent) | (extent == 0)
    return np.where(regular, data, np.inf).min(axis=0), np.where(regular, data, -np.inf).max(axis=0)


def _robust_range(data: np.ndarray) -> np.ndarray:
    """
    Range of evenly spread values with the same 5th and 95th percentiles as each feature.
    Features that nearly always have the same value are judged by the 1st and 99th percentiles too. Infinite if these
    are equal.
    """
    q01, q05, q95, q99 = np.quantile(data, [0.01, 0.05, 0.95, 0.99], axis=0)
    spread = np.maximum((q95 - q05) / 0.9, (q99 - q01) / 2)
    return np.where(spread > 0, spread, np.inf)


def _levels(column: np.ndarray) -> np.ndarray | None:
    """
    Sorted distinct values of a discrete feature, otherwise ``None``.
    A feature is discrete if its values occur at least twice on average, or if there are only 0 and 1 or a single one.
    """
    values = np.unique(column)
    # Merge values that differ only by floating-point noise.
    values = values[np.diff(values, prepend=-np.inf) > 1e-9 * np.ptp(column)]
    return values if 2 * len(values) <= len(column) or len(values) == 1 or _is_binary(values) else None


def _is_binary(values: np.ndarray) -> bool:
    return bool(np.isin(values, (0, 1)).all())
