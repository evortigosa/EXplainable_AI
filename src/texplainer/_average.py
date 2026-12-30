"""Attributions that compare an instance with background data from both points of view."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from xai_evaluation._model import ModelAdapter
from xai_evaluation._space import observed

from ._differences import FiniteDifferences, Windows


class _Curve(NamedTuple):
    """Average predictions for different values of one feature."""

    values: np.ndarray
    """The values, in ascending order, shape ``(v,)``. If some are missing, NaN is the last one."""
    outputs: np.ndarray
    """
    Average output of the model for each of them, shape ``(v, n_outputs)``.
    In between, it changes linearly, but no line leads to a missing value.
    """
    shares: np.ndarray
    """How the background data is distributed over the values, shape ``(v,)``."""
    actual: np.ndarray
    """Average prediction for the background data as it is, shape ``(n_outputs,)``."""
    expected: np.ndarray
    """Average of ``outputs`` over the background data. If the features depend on each other, this is not the same."""

    def __call__(self, x: np.ndarray, column: np.ndarray) -> np.ndarray:
        """Average output if the feature is ``x``, taken from the given ``column`` for every element of ``x``."""
        left, right, weight = _neighbors(x, self.values)
        return (1 - weight) * self.outputs[left, column] + weight * self.outputs[right, column]

    def average(self, points: np.ndarray, outputs: np.ndarray) -> np.ndarray:
        """
        Average over the background data of something that is known at some ``points``, each shape ``(m, p)``.
        Between the points, it changes linearly, and beyond them, it stays the same. The result has the shape ``(m,)``.
        If values are missing, NaN is the last of the points.
        """
        if np.isnan(self.values[-1]):
            missing = self.shares[-1]
            others = self._replace(values=self.values[:-1], shares=self.shares[:-1] / (1 - missing))
            return (1 - missing) * others.average(points[:, :-1], outputs[:, :-1]) + missing * outputs[:, -1]
        order = points.argsort(axis=1, kind="stable")
        points, outputs = (np.take_along_axis(a, order, axis=1) for a in (points, outputs))
        # How far the data is on the way from each point to the next one: 0 before the first, 1 beyond the second. This
        # is the share of the data above a place, averaged over all places on the way. The integral starts at the
        # median. Then an extreme value, such as -1e38 where data is missing, does not make the others inaccurate.
        above = 1 - np.cumsum(self.shares)
        middle = np.argmax(above <= 0.5)
        parts = above[:-1] * np.diff(self.values)
        before, after = -np.cumsum(parts[:middle][::-1])[::-1], np.cumsum(parts[middle:])
        integral = np.concatenate([before, [0], after])
        place = np.searchsorted(self.values, points)
        nearer = np.where(place > middle, place - 1, place)  # the next of the values on the way to the median
        integral = integral[nearer] + above[place - 1] * (points - self.values[nearer])
        way = np.diff(points)
        progress = np.divide(np.diff(integral), way, out=np.zeros(way.shape), where=way > 0)
        average: np.ndarray = outputs[:, 0] + (np.diff(outputs) * progress).sum(axis=1)
        return average


class AverageEffects:
    """
    Average effects of the values of every feature, and the attributions that follow from them.
    For an instance x and the rows of the background data, the attribution of a feature is based on two answers:

    - How much would the predictions for the rows gain on average, if they got the value of x? This is the average
      effect of the value, or partial dependence. It is measured once, for the typical values of every feature. Only
      for values beyond the data, it is measured when they are explained.
    - How much would the prediction for x lose on average, if x got the values of the rows? This is its own effect. It
      consists of the average effect, and of what is special about x, because its other features interact with this
      one. The latter is measured at both ends of the window around x and at some further values. In between, it is
      assumed to change linearly, and beyond them to stay the same, so that x reacts like the rows. If the feature is
      a category with a number, x gets all categories, since none tells anything about the next one. If some of the
      rows have no value, x is also tried without it.

    If the features interact only in pairs, the mean of both is the SHAP value. Otherwise, these means do not add up to
    the difference between the prediction and the expected one. For example, if a model returns 1 instead of 0 where
    three features have certain values, the mean is one half for each of them, but together they are worth 1. Or if a
    patient meets four criteria and any two are enough, none of them matters much alone or if the others are known.

    This remainder is divided in proportion to the difference between the two effects of a feature. They are equal if
    the feature does not interact with others. It then keeps its effect, whatever the others do.

    Parameters
    ----------
    space
        What is known about the features.
    model
        The model to explain.
    data
        Background data, shape ``(N, n)``.
    rows, outputs
        The rows of ``data`` to average over, shape ``(M, n)``, and the outputs of the model for them.

    Attributes
    ----------
    rounded : numpy.ndarray
        Whether the model returned a rounded output for each of ``rows`` after a change, so that averages are not exact.
    """

    def __init__(
        self, space: FiniteDifferences, model: ModelAdapter, data: np.ndarray, rows: np.ndarray, outputs: np.ndarray
    ) -> None:
        values = measured_values(space)
        sizes = [len(v) for v in values]
        feature, value = np.repeat(np.arange(len(values)), sizes), np.concatenate(values)
        is_category = np.isin(feature, [i for columns, _ in space.groups for i in columns])
        averages, of_categories, self.rounded = [], {}, np.zeros(len(rows), dtype=bool)
        at_once = max(1, model.batch_size // len(rows))
        for start in range(0, len(value), at_once):
            changed, to = (np.repeat(a[start : start + at_once], len(rows)) for a in (feature, value))
            batch = model(space.change(np.tile(rows, (len(to) // len(rows), 1)), changed, to), copy=False)
            batch = batch.reshape(-1, len(rows), batch.shape[1])
            averages.append(batch.mean(axis=1))
            self.rounded |= model.is_rounded(batch).any(axis=(0, 2))
            for k in np.flatnonzero(is_category[start : start + at_once]):
                of_categories[feature[start + k], value[start + k]] = batch[k].copy()
        curves = np.split(np.concatenate(averages), np.cumsum(sizes)[:-1])

        # Average prediction for the rows as they are.
        actual = np.tile(outputs.mean(axis=0), (len(values), 1))
        for columns, omits_one in space.groups:
            # What the rows are compared with: the category that the encoding omits or, if there is none, the average.
            if omits_one:
                without = of_categories[columns[0], 0]
            else:
                without = np.sum([space.mean[i] * of_categories[i, 1] for i in columns], axis=0)
                for i in columns:
                    values[i], curves[i] = np.array([0.0, 1.0]), np.vstack([without.mean(axis=0), curves[i]])
            # What its category changes for a row belongs to the column of this category.
            actual[columns] = without.mean(axis=0) + rows[:, columns].T @ (outputs - without) / len(rows)

        self._curves = []
        for i, (v, curve) in enumerate(zip(values, curves, strict=True)):
            shares = _shares(data[:, i], v)
            expected = shares @ curve
            # The rows represent all data. What they miss of it is the same for both averages.
            self._curves.append(
                _Curve(v, curve, shares, actual[i] + expected - _shares(rows[:, i], v) @ curve, expected)
            )
        self._groups, self._further = [columns for columns, _ in space.groups], space.further
        self._has_gaps = space.missing > 0
        self._model, self._rows, self._actual = model, rows, np.array([curve.actual for curve in self._curves])

    def attributions(
        self, X: np.ndarray, outputs: np.ndarray, base_values: np.ndarray, column: np.ndarray, windows: Windows,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Attributions for ``m`` instances, shape ``(m, n)``, and the remainders to divide, shape ``(m,)``.
        ``outputs`` and ``base_values`` are the predictions for ``X`` and the expected ones, shape ``(m,)``, and
        ``column`` tells which output of the model they are. The last result tells whether an output that was measured
        here for an instance was rounded, shape ``(m,)``.
        """
        lower, upper, apart = windows.lower, windows.upper, windows.apart
        # A value that is not next to any other is treated like one beyond the upper end.
        x, output = np.clip(np.where(apart, upper, X), lower, upper), np.repeat(outputs[:, None], X.shape[1], axis=1)
        beyond = np.zeros(X.shape)
        for is_end, at_end in (((X >= upper) | apart, windows.at_upper), ((X <= lower) & ~apart, windows.at_lower)):
            beyond = np.where(is_end & (x != X), output - at_end, beyond)
            output = np.where(is_end, at_end, output)

        average, own = np.zeros(X.shape), beyond
        for i, curve in enumerate(self._curves):
            chosen = self._further[0] == i
            further = np.tile(self._further[1][chosen], (len(X), 1))
            points = np.column_stack([x[:, i], lower[:, i], upper[:, i], further])
            measured = [output[:, i], windows.at_lower[:, i], windows.at_upper[:, i], windows.elsewhere[:, chosen]]
            of_rows = curve(points, column[:, None])
            special = np.column_stack(measured) - of_rows
            average[:, i] += of_rows[:, 0] - curve.actual[column]
            own[:, i] += of_rows[:, 0] - curve.expected[column] + special[:, 0] - curve.average(points, special)
            if self._has_gaps[i]:
                gaps = np.isnan(X[:, i])
                average[gaps, i] = (curve.outputs[-1] - curve.actual)[column[gaps]]

        # The average effects of values beyond the data, and of new categories, were not measured in advance.
        instance, feature = np.nonzero((x != X) & ~(np.isnan(X) & self._has_gaps))
        n_rows, at_once = len(self._rows), max(1, self._model.batch_size // len(self._rows))
        rounded = np.zeros(len(X), dtype=bool)
        for start in range(0, len(instance), at_once):
            row, to = instance[start : start + at_once], feature[start : start + at_once]
            changed = np.tile(self._rows, (len(row), 1))
            changed[np.arange(len(changed)), np.repeat(to, n_rows)] = np.repeat(X[row, to], n_rows)
            batch = self._model(changed, copy=False)
            explained = np.arange(len(changed)), np.repeat(column[row], n_rows)
            average[row, to] = batch[explained].reshape(-1, n_rows).mean(axis=1) - self._actual[to, column[row]]
            rounded[row[self._model.is_rounded(batch)[explained].reshape(-1, n_rows).any(axis=1)]] = True

        values = (average + own) / 2
        remainder = outputs - base_values - values.sum(axis=1)
        return values + self._divide(remainder[:, None], average, own), remainder, rounded

    def _divide(self, remainder: np.ndarray, average: np.ndarray, own: np.ndarray) -> np.ndarray:
        """Shares of the ``remainder``, shape ``(m, 1)``, in proportion to the difference between both effects."""
        differences = average - own
        weights = np.abs(differences)
        for columns in self._groups:  # they count like a single feature
            of_group = np.abs(differences[:, columns].sum(axis=1, keepdims=True))
            weights[:, columns] *= _ratio(of_group, weights[:, columns].sum(axis=1, keepdims=True))
        # The limit only matters if there are no differences: their rounding errors must not be inflated.
        return weights * np.clip(_ratio(remainder, weights.sum(axis=1, keepdims=True)), -1000, 1000)


def measured_values(space: FiniteDifferences) -> list[np.ndarray]:
    """The values of every feature to measure average effects at. If some rows have no value, NaN is the last one."""
    values = [np.append(v, np.nan) if gaps else v for v, gaps in zip(space.values, space.missing, strict=True)]
    for columns, omits_one in space.groups:
        for i in columns:
            values[i] = np.array([0.0, 1.0] if omits_one else [1.0])
    return values


def _neighbors(x: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Positions of the closest of the sorted ``values`` on both sides of ``x``, and the weight of the second one.
    Missing elements of ``x`` get the last position, which is that of NaN in ``values``.
    """
    known = observed(values)
    place = np.interp(x, known, np.arange(len(known)))
    place[np.isnan(x)] = len(values) - 1
    left = place.astype(int)
    return left, np.minimum(left + 1, len(values) - 1), place - left


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, or 0 where ``b`` is 0."""
    return np.divide(a, b, out=np.zeros(a.shape), where=b > 0)


def _shares(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Distribution of ``x`` over the sorted ``values``. Each element counts for both of its neighbors."""
    left, right, weight = _neighbors(x, values)
    return (np.bincount(left, 1 - weight, len(values)) + np.bincount(right, weight, len(values))) / len(x)
