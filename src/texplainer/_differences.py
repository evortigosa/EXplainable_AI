"""Finite differences that respect the data: its range, its discrete values, and its categories."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from xai_evaluation._model import ModelAdapter
from xai_evaluation._space import FeatureSpace, limits_without_outliers, observed


class Windows(NamedTuple):
    """
    The explained output around ``m`` rows: one window for every feature, while the others keep their values.
    All arrays but the last two have the shape ``(m, n)``. A value that is missing, or a category that the data do not
    have, is not next to any other. It gets the window around the median, and has no slope.
    """

    lower: np.ndarray
    """Lower end of every window."""
    upper: np.ndarray
    """Upper end."""
    at_lower: np.ndarray
    """Output at the lower end."""
    at_upper: np.ndarray
    """Output at the upper end."""
    slopes: np.ndarray
    """Average slope of the output in the window."""
    apart: np.ndarray
    """Whether the value of the row is not next to any other."""
    elsewhere: np.ndarray
    """Output for each of the values in :attr:`FiniteDifferences.further`, shape ``(m, k)``."""
    rounded: np.ndarray
    """Whether an output was rounded, so that the slopes of the row are not reliable, shape ``(m,)``."""


class FiniteDifferences(FeatureSpace):
    """
    Outputs of a model for changes of one feature to other values that it can take.

    Parameters
    ----------
    data, groups, bounds, names, only_observed
        As for :class:`FeatureSpace`.
    further_values
        How many typical values of each feature to try for every row, in addition to its windows.
    count
        Number of typical values of each feature, see :func:`typical_values`.
    samples
        For some features in ``codes``, how many rows of ``data`` stand for all others if there are more than 1,000
        categories that hardly repeat, such as names. Otherwise, every row gets all categories, which takes one
        prediction each.

    Attributes
    ----------
    values : list of numpy.ndarray
        Some values of each feature that represent all of them, see :func:`typical_values`. If they do not repeat, the
        bounds are among them.
    lowest, highest : numpy.ndarray
        The first and the last of these values.
    shares : dict
        How often every category occurs, relative to all rows, for each feature in ``codes``.
    further : tuple of numpy.ndarray
        What to try in addition to windows: the position of a feature and one of its values for each of ``k`` changes.
        These are the categories of the features in ``codes``. For the others, they are among ``values``, or all of
        them if there are not more than ``further_values``. Features with two values need none, nor do one-hot columns,
        because a window covers both. If a feature has missing values, NaN comes last.
    """

    def __init__(
        self, data: np.ndarray, groups: Sequence[Sequence[int]] = (), bounds: tuple[Any, Any] | None = None,
        names: Sequence[Any] | None = None, only_observed: Collection[int] = (), further_values: int = 0,
        count: int | None = None, samples: Mapping[int, int] | None = None,
    ) -> None:
        super().__init__(data, groups, bounds, names, only_observed)
        inside = data if bounds is None else np.clip(data, self.low, self.high)
        self.values = typical_values(inside, count)
        self.shares = {}
        for i in self.codes:
            column = observed(data[:, i])
            if samples and i in samples and len(self.levels[i]) > max(1000, len(column) / 2):  # as in typical_values
                column = np.quantile(column, (np.arange(samples[i]) + 0.5) / samples[i], method="nearest")
            self.values[i], counts = np.unique(column, return_counts=True)
            self.levels[i], self.shares[i] = self.values[i], counts / len(column)
        for i in range(data.shape[1]):
            if i not in self.levels:
                self.values[i] = np.union1d(self.values[i], [self.low[i], self.high[i]])
        self.lowest, self.highest = np.array([(v[0], v[-1]) for v in self.values]).T

        further = []
        for i, values in enumerate(self.values):
            if i in self.levels and i not in self.codes and len(values) <= 2:
                values = values[:0]
            elif i not in self.codes and len(values) > further_values:
                middles = (np.arange(further_values) + 0.5) / max(further_values, 1)
                quantiles = np.quantile(observed(inside[:, i]), middles)
                distances = np.abs(values[:, None] - quantiles)
                is_closest = distances <= distances.min(axis=0) * (1 + 1e-6)
                values = values[np.unique(is_closest.argmax(axis=0))]  # the first, if two are equally close
            further.append(np.append(values, np.nan) if self.missing[i] else values)
        self.further = np.repeat(np.arange(len(further)), [len(v) for v in further]), np.concatenate(further)

    def change(self, rows: np.ndarray, feature: np.ndarray, value: np.ndarray) -> np.ndarray:
        """Give each of ``rows`` another ``value`` of one ``feature``. A category replaces the one that the row had."""
        for columns, omits_one in self.groups:
            leaves_category = np.isin(feature, columns) & ((value == 1) | omits_one)
            rows[np.ix_(leaves_category, columns)] = 0
        rows[np.arange(len(rows)), feature] = value
        return rows

    def windows(
        self, model: ModelAdapter, X: np.ndarray, outputs: np.ndarray, column: np.ndarray,
        step: float, to_median: bool,
    ) -> Windows:
        """
        Ask the model for its output at both ends of a window around every value of ``X``, and at ``further`` values.
        ``column`` tells which output counts for each row, and ``outputs`` are those for ``X``, shape ``(m,)``.
        The window of a numeric feature is ``x ± step * spread``. Its slope equals the average of the partial derivative
        over the window. The window is cut at the bounds, so that the model is not asked to extrapolate. If ``x`` itself
        is beyond them, the window reaches from the closest value that occurs in the data to the usual ones, and ``x``
        counts for the slope, too. A discrete feature moves between observed values only, if necessary beyond the
        window: a binary feature is always compared at 0 and 1.

        With ``to_median``, all windows include the median of the data. They then cover a good part of the way to other
        rows, however extreme ``x`` is.

        For a one-hot column, the output at 1 is that for this category, and the output at 0 is that for the category
        that the encoding leaves out or, if there is none, the average over all categories.
        """
        m, n = X.shape
        apart = np.isnan(X)
        for i in self.codes:
            apart[:, i] |= ~np.isin(X[:, i], self.levels[i])
        usual = np.where(apart, self.median, X)
        # The factor lets a window of the full range always reach both bounds, however the numbers are rounded.
        inside, reach = np.clip(usual, self.low, self.high), (1 + 1e-9) * step * self.spread
        lower, upper = np.maximum(inside - reach, self.low), np.minimum(inside + reach, self.high)
        for i, levels in self.levels.items():
            lower[:, i], upper[:, i] = _observed_window(inside[:, i], levels, reach[i])
        if to_median:
            lower, upper = np.minimum(lower, self.median), np.maximum(upper, self.median)
        known = np.clip(usual, self.lowest, self.highest)
        lower, upper = np.minimum(lower, known), np.maximum(upper, known)
        for columns, _ in self.groups:
            lower[:, columns], upper[:, columns] = 0, 1

        ends = np.stack([lower, upper], axis=2)
        for columns, omits_one in self.groups:
            if not omits_one:  # the model must not see rows without a category
                ends[:, columns, 0] = X[:, columns]
        feature = np.append(np.repeat(np.arange(n), 2), self.further[0])
        values = np.hstack([ends.reshape(m, 2 * n), np.tile(self.further[1], (m, 1))])
        measured, rounded = np.empty(values.shape), np.zeros(m, dtype=bool)
        for start in range(0, values.size, model.batch_size):
            changes = np.arange(start, min(start + model.batch_size, values.size))
            row, k = np.unravel_index(changes, values.shape)
            batch = model(self.change(X[row], feature[k], values[row, k]), copy=False)
            measured[row, k] = batch[np.arange(len(row)), column[row]]
            rounded[row[model.is_rounded(batch)[np.arange(len(row)), column[row]]]] = True
        at_lower, at_upper = np.moveaxis(measured[:, : 2 * n].reshape(m, n, 2), 2, 0)
        for columns, omits_one in self.groups:
            if not omits_one:
                at_lower[:, columns] = at_upper[:, columns] @ self.mean[columns, None]

        width = np.maximum(upper, X) - np.minimum(lower, X)
        change = np.where(X > upper, outputs[:, None], at_upper) - np.where(X < lower, outputs[:, None], at_lower)
        slopes = np.divide(change, width, out=np.zeros((m, n)), where=width > 0)
        slopes[apart] = np.nan
        return Windows(lower, upper, at_lower, at_upper, slopes, apart, measured[:, 2 * n :], rounded)


def representative_rows(data: np.ndarray, outputs: np.ndarray, count: int) -> np.ndarray:
    """
    Positions of ``count`` rows, or of all if there are not more, whose ``outputs`` represent those of all rows.
    The rows are sorted by their largest output, separately for each position of it, e.g. for each class. They are
    divided into ``count`` equal parts, and one row of each is taken. Its place within the part varies irregularly, but
    always in the same way. Equal distances could follow a pattern in the data, such as a grid.
    Explanations should not depend on the order of the rows, nor on that of the columns or on their names. So rows with
    equal outputs are sorted by the sum of their values, weighted by how the features vary with the outputs. The order
    of the columns only matters if this is equal, too. An outlier hardly affects these sums, but keeps its place among
    the outputs.
    Nor should they depend on the numbers of the classes or on the sign of a single output. So the outputs are sorted by
    their averages, relative to their ranges. A single one is replaced by its negative if the average is lower then.
    """

    def scaled(values: np.ndarray, with_outliers: bool = False) -> np.ndarray:
        low, high = limits_without_outliers(values)
        values = values if with_outliers else np.clip(values, low, high)
        with np.errstate(over="ignore"):
            values = (values - low) / np.where(high > low, high - low, 1)
            return np.round(values, 9)  # so that rounding errors do not decide

    def irregular(i: np.ndarray) -> np.ndarray:
        return (i**2 * np.sqrt(5) + 0.5) % 1  # because the square root is irrational

    n_outputs = outputs.shape[1]
    if n_outputs == 1:
        outputs = np.hstack([outputs, -outputs])
    usual, rank = scaled(outputs), np.lexsort(data.T).argsort()  # the place of each row if they are sorted by values
    # If averages are equal, sums with irregular weights decide, which only depend on the values of the rows.
    weighted = irregular(rank) @ (outputs - outputs.mean(axis=0))
    columns = np.lexsort([weighted, np.round(usual.mean(axis=0), 9)])[::-1][-n_outputs:]  # one of two for both signs
    outputs, usual = outputs[:, columns], usual[:, columns]

    rows, largest = np.arange(len(data)), outputs.argmax(axis=1)
    features = np.nan_to_num(scaled(data))  # a missing value counts like the lowest one here
    covariances = np.round(features.T @ (usual - usual.mean(axis=0)) / len(data), 9)
    sums = scaled(features @ covariances)
    order = np.lexsort([rank, sums[rows, largest], scaled(outputs, with_outliers=True)[rows, largest], largest])

    count = min(count, len(data))
    ends = np.arange(count + 1, dtype=np.int64) * len(data) // count  # 32 bits, a default on Windows, can overflow
    return order[ends[:-1] + (irregular(np.arange(count)) * np.diff(ends)).astype(int)]


def typical_values(data: np.ndarray, count: int | None = None, limit: int = 1000) -> list[np.ndarray]:
    """
    Sorted values of every column that represent all others: roughly ``count``, or all if there are not more.
    By default, there are roughly 20. All values are returned then, too, if they repeat, i.e. occur at least twice on
    average. They could be codes of categories, whose order means nothing, so that no value tells anything about the
    next one. But all columns together may have at most ``limit`` such values, or 50 per column. If they have more,
    columns with fewer values go first.
    """
    typical, repeating, n = [], {}, 20 if count is None else count
    for i, column in enumerate(map(observed, data.T)):
        values, counts = np.unique(column, return_counts=True)
        typical.append(values if len(values) <= n else _representative_values(values, counts, n))
        if count is None and 2 * len(values) <= len(column):
            repeating[i] = values
    sizes, columns = np.unique([len(values) for values in repeating.values()], return_counts=True)
    affordable = sizes[np.cumsum(sizes * columns) <= max(limit, 50 * len(typical))]
    for i, values in repeating.items():
        if len(values) in affordable:
            typical[i] = values
    return typical


def _representative_values(values: np.ndarray, counts: np.ndarray, count: int) -> np.ndarray:
    """
    Roughly ``count`` of the sorted ``values``, which occur as often as ``counts`` tells.
    Half of them are quantiles, and the others are evenly spaced as far as possible. Frequent values, such as the 0 of
    an amount that is mostly 0, do not count for the quantiles, which would all be the same. They are added with their
    neighbors, because the smallest amount above 0, for example, often makes the difference.
    """
    is_frequent = counts > 2 * counts.sum() / count
    others = np.repeat(values, np.where(is_frequent, 0, counts))
    quantiles = np.quantile(others, np.linspace(0, 1, count // 2), method="nearest")
    evenly_spaced = np.linspace(values[0], values[-1], count // 2 + 2)[1:-1]
    closest = values[np.searchsorted((values[1:] + values[:-1]) / 2, evenly_spaced)]
    frequent = np.flatnonzero(is_frequent)
    with_neighbors = values[np.clip([frequent - 1, frequent, frequent + 1], 0, len(values) - 1)]
    return np.unique(np.concatenate([quantiles, closest, *with_neighbors]))


def _observed_window(x: np.ndarray, levels: np.ndarray, reach: float) -> np.ndarray:
    """
    Levels at the lower and at the upper end of the window ``x ± reach``, shape ``(2, len(x))``.
    These are the outermost levels inside the window or, if they are not even halfway to its ends, the next ones.
    Every window is therefore wide enough for its slope to be meaningful, however unevenly the levels are spaced.
    """
    noise, last = 1e-9 * np.ptp(levels), len(levels) - 1
    upper = np.searchsorted(levels, x + reach + noise, side="right") - 1
    upper += (upper < 0) | (levels[upper] - x < reach / 2 + noise)
    lower = np.searchsorted(levels, x - reach - noise, side="left")
    lower -= (lower > last) | (x - levels[np.minimum(lower, last)] < reach / 2 + noise)
    return levels[np.clip([lower, upper], 0, last)]
