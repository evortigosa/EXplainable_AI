"""The values that the features of a data set can take."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np


class FeatureSpace:
    """
    What background data reveals about the values each feature can take.

    Parameters
    ----------
    data
        Background data, shape ``(N, n)``. Missing values are NaN. A feature without any value counts as constant.
    groups
        Positions of the columns that one-hot encode each categorical feature. A category may be left out of
        the encoding (as ``pandas.get_dummies(drop_first=True)`` does) if it occurs in ``data``. A single column that
        is not binary has a number for each category, which is neither limited by ``bounds`` nor an outlier.
    bounds
        ``(low, high)``, each a number or one value per feature. By default, the extremes of ``data`` without outliers.
    names
        Names of the features for error messages. By default, their positions.
    only_observed
        Positions of features that never get a value between those in ``data``, for example dates, because the time of
        the day or the day of the week may not exist there. ``bounds`` do not limit them.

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
    missing : numpy.ndarray
        Share of the rows in which each feature has no value. The other attributes only describe values.
    """

    def __init__(
        self, data: np.ndarray, groups: Sequence[Sequence[int]] = (), bounds: tuple[Any, Any] | None = None,
        names: Sequence[Any] | None = None, only_observed: Collection[int] = (),
    ) -> None:
        self._names, data = list(range(data.shape[1])) if names is None else list(names), _without_empty(data)
        # A single column that is always 0 or always 1 does not tell whether the other value is a category at all.
        groups = [c for c in groups if len(c) > 1 or not _is_binary(data[:, c[0]]) or np.ptp(data[:, c[0]]) > 0]
        self.codes = [columns[0] for columns in groups if len(columns) == 1 and not _is_binary(data[:, columns[0]])]
        """Columns with a number for each category."""
        self.missing = np.isnan(data).mean(axis=0)
        low, high = limits_without_outliers(data) if bounds is None else bounds
        self.low = np.array(np.broadcast_to(np.asarray(low, dtype=float), data.shape[1]))
        self.high = np.array(np.broadcast_to(np.asarray(high, dtype=float), data.shape[1]))
        unlimited = self.codes if bounds is None else [*self.codes, *only_observed]
        self.low[unlimited] = np.nanmin(data[:, unlimited], axis=0)
        self.high[unlimited] = np.nanmax(data[:, unlimited], axis=0)
        if not (np.isfinite(self.low) & np.isfinite(self.high) & (self.low <= self.high)).all():
            raise ValueError("feature_range must be (low, high), finite and with low <= high")
        self.median = _quantile(data, 0.5, "lower")
        outside = np.flatnonzero((self.median < self.low) | (self.median > self.high))
        if len(outside):
            names = [self._names[i] for i in outside]
            raise ValueError(f"at least half of the values of {names} are outside feature_range")
        self.range = self.high - self.low
        inside = np.clip(data, self.low, self.high)
        self.spread = self.range if bounds is not None else np.minimum(_robust_range(inside), self.range)
        self.mean = np.nanmean(inside, axis=0) if self.missing.any() else inside.mean(axis=0)
        self.levels = {
            i: levels for i, column in enumerate(inside.T)
            if (levels := _levels(observed(column), i in only_observed)) is not None
        }
        """Observed values of every discrete feature: of those whose values repeat or are codes, and of dates."""
        self.levels |= {i: np.unique(observed(data[:, i])) for i in self.codes}
        one_hot = [columns for columns in groups if columns[0] not in self.codes]
        self.groups = [(np.asarray(columns), bool((data[:, columns].sum(axis=1) == 0).any())) for columns in one_hot]
        """Columns of every one-hot encoded feature, and whether its encoding omits one category."""
        self.check_categories(data)

    def check_categories(self, X: np.ndarray) -> None:
        """
        Raise if a row of ``X`` does not encode exactly one known category of every one-hot encoded feature.
        A single column is not checked: what is neither 0 nor 1 there is a new category.
        """
        for columns, omits_one in self.groups:
            if len(columns) == 1:
                continue
            active, is_encoded = X[:, columns].sum(axis=1), np.isin(X[:, columns], (0, 1)).all(axis=1)
            wrong = ~is_encoded | (active > 1) | ((active < 1) & (not omits_one))
            if wrong.any():
                advice = (
                    "If their category is new or missing, explain the model together with the encoder, which gets the "
                    "original column. A category without a column must occur in the background data."
                    if np.isin(observed(X[:, columns]), (0, 1)).all()
                    else "The values must be 0 and 1. If a pipeline scales them, explain the whole pipeline with the "
                    "original columns. A column with a number for each category needs a group of its own."
                )
                raise ValueError(
                    f"{wrong.sum()} of {len(X)} rows do not one-hot encode a known category in the columns "
                    f"{[self._names[i] for i in columns]}, the first one at position {wrong.argmax()}. {advice}"
                )


def observed(column: np.ndarray) -> np.ndarray:
    """The values of a feature without the missing ones."""
    return column[~np.isnan(column)]


def limits_without_outliers(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Smallest and largest value of each feature, not counting outliers such as -999 for a missing value.
    Outliers are found among the values of all rows and among the distinct values, where a code for missing values
    counts only once, however many rows have it. If half of the rows have it, it is not an outlier.
    """
    data = _without_empty(data)
    low, high = _limits(data)
    median = _quantile(data, 0.5, "lower")
    for i, column in enumerate(data.T):
        [lowest], [highest] = _limits(np.unique(observed(column))[:, None])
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
    q01, q05, q25, median, q75, q95, q99 = _quantile(data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], "nearest")
    extent = 5 * np.where(q75 > q25, q95 - q05, q99 - q01)
    regular = ((np.abs(data - median) <= extent) | (extent == 0)) & ~np.isnan(data)
    return np.where(regular, data, np.inf).min(axis=0), np.where(regular, data, -np.inf).max(axis=0)


def _robust_range(data: np.ndarray) -> np.ndarray:
    """
    Range of evenly spread values with the same 5th and 95th percentiles as each feature.
    Features that nearly always have the same value are judged by the 1st and 99th percentiles too. Infinite if these
    are equal.
    """
    q01, q05, q95, q99 = _quantile(data, [0.01, 0.05, 0.95, 0.99])
    spread = np.maximum((q95 - q05) / 0.9, (q99 - q01) / 2)
    return np.where(spread > 0, spread, np.inf)


def _without_empty(data: np.ndarray) -> np.ndarray:
    """The data with 0 in all columns that do not have a single value."""
    is_empty = np.isnan(data).all(axis=0)
    return np.where(is_empty, 0, data) if is_empty.any() else data


def _quantile(data: np.ndarray, q: Any, method: Any = "linear") -> np.ndarray:
    """Quantiles of each column, not counting missing values."""
    function = np.nanquantile if np.isnan(data).any() else np.quantile  # the first one is much slower
    result: np.ndarray = function(data, q, axis=0, method=method)
    return result


def _levels(column: np.ndarray, is_discrete: bool = False) -> np.ndarray | None:
    """
    Sorted distinct values of a discrete feature, otherwise ``None``.
    A feature is discrete if that is known, if its values occur at least twice on average, or if there are only 0 and 1
    or a single one.
    """
    values = np.unique(column)
    # Merge values that differ only by floating-point noise.
    values = values[np.diff(values, prepend=-np.inf) > 1e-9 * np.ptp(column)]
    is_discrete |= 2 * len(values) <= len(column) or len(values) == 1 or _is_binary(values)
    return values if is_discrete else None


def _is_binary(values: np.ndarray) -> bool:
    return bool(np.isin(values, (0, 1)).all())
