"""The T-Explainer."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from xai_evaluation import Explanation
from xai_evaluation._data import Features

from ._average import AverageEffects, measured_values
from ._differences import FiniteDifferences, representative_rows
from ._timing import TimedModel

Attribution = Literal["symmetric", "taylor", "gradient"]
_ADDITIVE = "symmetric", "taylor"
_CELLS_AT_ONCE = 1_000_000  # Features and further values, times instances: more are explained in parts to save memory.
"""More instances than fit into a matrix with so many cells are explained in parts, to save memory."""

_IF_ROUNDED = (
    "If the model counts votes, like a random forest, use log_odds=False. If it is more certain than its probabilities "
    "can tell, pass a function that returns the log-odds."
)


class TExplainer:
    """
    Explain individual predictions of a black-box model, using nothing but predictions.
    Attributions tell what the value of a feature contributes to a prediction, compared with the values in background
    data. By default, they combine what this value does to the predictions for other rows, as in partial dependence
    plots, with what other values do to this prediction, as in plots of individual conditional expectation (ICE).
    Between the few values that are tried, changes are assumed to be linear. There is no random component: the same
    model, data and instance always give the same explanation.

    Parameters
    ----------
    model
        A fitted estimator with ``predict_proba`` (classifier) or ``predict`` (regressor), or a callable that
        maps a batch of instances to one value, or one row of values, per instance.
    data
        Background data, normally the training set: a matrix of numbers, or a data frame, which can also have text,
        categories, booleans and dates. The model gets them back with their original values and types, but with new row
        labels. The data define the expected prediction, the rows that instances are compared with, and the range of
        each feature. Outliers, i.e. values far beyond nearly all others of the same feature, do not count for this
        range if there are at least 12 rows, or about 50 if most of them have the same value. A missing value counts as
        a value of its own, and only the default attributions can deal with it. A code for it, such as -999, does not
        count for the range either, unless half of the rows have it, or the feature has at most ten other values and
        more than 5 % of the rows have the code, or more than 1 % if most rows have the same value. The slopes of
        ``"taylor"`` and ``"gradient"`` can then be far off, unless you set ``feature_range``. Instances are compared
        with rows that have a code like with all others.
    attribution
        What is reported for each feature:

        - ``"symmetric"``: the effect of its value compared with the values in ``data``, seen from both sides. For the
          rows of ``data``: how much would their predictions gain on average, if they got the value of the instance?
          This average effect is measured when the explainer is created. For the instance: how much would its prediction
          lose on average, if it got the values of the rows? Predictions at both ends of a window around the instance,
          and at some further values, tell how the instance differs from the rows. In between, the difference is
          assumed to change linearly, and beyond these values to stay the same. The mean of both answers counts.

          The effects of single features miss a part of the difference between the prediction and the expected one,
          above all if more than two features act together. This remainder is divided in proportion to the difference
          between the two effects of a feature, so that the attributions add up. Both are equal if a feature does not
          interact with others. It then keeps its effect. If they are equal for all features, a remainder cannot be
          divided, and a warning tells that the attributions do not add up.

          These attributions approximate SHAP values. They are exact if the explained output is linear, as in linear
          regression and in logistic regression with two classes, and close if no features interact, apart from sudden
          steps between the measured values. The stronger the interactions, the larger the errors.
        - ``"taylor"``: only a first-order Taylor expansion around the instance, with finite differences: slope times
          deviation from the mean of ``data``. These are the terms of the additive model in the article. Outliers in
          ``data`` count as the closest other value here. For most models, these attributions are less faithful, and
          they do not add up. There is no warning, because this is usual: compare ``Explanation.reconstruction`` with
          ``Explanation.predictions``.
        - ``"gradient"``: slope times range of the feature. It shows how sensitive the prediction is at this instance,
          even to features with an average value. The importance in the article is such a slope.
    step
        Half-width of the window around each value, as a fraction of the spread of the feature: of its range if its
        values are evenly spread, and less if there are long tails. The slope in this window is the average of the
        partial derivative, so small steps describe the immediate surroundings of an instance, and large steps give more
        stable explanations. For ``"symmetric"`` and ``"taylor"``, every window also includes the median of ``data``.
        For ``"gradient"``, the slopes of a smooth model are its gradient if the step is very small, except for features
        whose values repeat, which always move to another value that occurs in ``data``. Those of a tree ensemble are
        then mostly 0.
    further_values
        How many typical values of each feature to try for every instance, in addition to its window. The more, the
        closer ``"symmetric"`` attributions are to SHAP values if features interact, but each of them takes a prediction
        per feature, like each end of the window. They are chosen among the typical values described under
        ``background_rows``, so that more than about 20 only make a difference if values repeat. A single one brings
        little, because it is close to the median, which the window reaches anyway. If a feature has fewer values, all
        are tried. If it has only two, the window covers both. If some rows have no value, every instance is also tried
        without it. The other kinds of attributions do without further values.
    typical_values
        How many typical values of each feature to measure average effects at. By default, about 20 or, if they repeat,
        all of them, as described under ``background_rows``. A number, at least 4, holds for all features, apart from
        categories, which are measured as described under ``categorical_features``. This saves time if there are many
        features or if values repeat. About 10 are enough for smooth models, such as neural networks, while tree
        ensembles, whose predictions change in steps, need more.
    background_rows
        How many rows of ``data`` to measure average effects with. Creating the explainer takes one prediction for
        every row of ``data`` and, for ``"symmetric"``, one for each of these rows with every typical value of every
        feature. These are about 20 per feature or, if its values repeat, like counts, all of them, up to 1,000 in
        total or 50 per feature. Fewer rows save time if there are many features, but the attributions then depend more
        on which rows are used. If the model is slow, pass a sample as ``data``. If creating the explainer will probably
        take long, a warning estimates the time. The average effects of values beyond ``data``, and of new categories,
        are measured when they are explained, with one prediction for each of these rows.
    log_odds
        Whether to explain the log-odds of the classes instead of their probabilities. Probabilities hardly react
        to any feature where a model is certain, so their slopes can be close to 0 for predictions that are far
        from the average. By default, true for models with ``predict_proba``, except those that can rule out classes
        with a probability of exactly 0, because their log-odds are unbounded. These are random forests, single trees
        and nearest neighbors, which count votes, also within a pipeline, a search, an ensemble of such models or a
        calibrated model, and any model after isotonic calibration. Others are judged from the predictions for ``data``,
        so choose it yourself if that is a small sample. Also set it for a function that returns probabilities.
    categorical_features
        The columns of each categorical feature that consists of numbers: those of its one-hot encoding, or a single one
        with a number for each category, e.g. ``[["color_red", "color_blue"], ["store"]]``. One-hot columns then change
        together, so that attributions compare real categories. An encoding may omit one category if it occurs in
        ``data``. What the numbers of the categories in a single column are does not matter then. Otherwise, they are
        treated as quantities. Binary columns and those with text or a category type need not be listed. For every
        instance, the model is asked about all categories of a single column. If a column with text has more than 1,000
        that hardly repeat, such as names, it is only asked about those of ``background_rows`` rows. A single column has
        no slope, so that ``"gradient"`` needs one-hot columns.
    feature_range
        ``(low, high)``, each a number or one value per feature: the values that a feature can take, whose distance
        is then the unit of ``step``. By default, the range in ``data`` without outliers. It does not limit categories
        in a single column and dates, which always move to others that occur in ``data``.
    batch_size
        Maximum number of rows per call to the model. With thousands of features, smaller batches save memory and time.

    Attributes
    ----------
    log_odds : bool
        Whether log-odds are explained.
    base_values : numpy.ndarray
        Expected prediction of every model output: the average over ``data``.

    References
    ----------
    Ortigossa et al. (2025). T-Explainer: A model-agnostic explainability framework based on gradients. IEEE Intelligent
    Systems 40(5). arXiv:2404.16495. SHAP: Lundberg and Lee (2017), arXiv:1705.07874. Integrated Gradients: Sundararajan
    et al. (2017), arXiv:1703.01365. Expected Gradients: Erion et al. (2021), arXiv:1906.10670.
    The mean of both effects is also the core of HyperSHAP with depth 1 (Hunt et al. 2019, arXiv:1907.07713), of ST-SHAP
    with one layer (Kelodjou et al. 2024, arXiv:2312.12115), of ESENSC (Hiraki et al. 2026, arXiv:2603.00496), and of
    H(1, 1) (Uribarri and Matakos 2026, arXiv:2612.00325). Hu and Wang (2023), arXiv:2309.02417, show that it is the
    SHAP value if features interact only in pairs. Dividing the remainder in proportion to the difference between both
    effects is related to the Gately value (Gilles and Mallozzi 2022, arXiv:2208.10189). For a single row of ``data``,
    this gives the attributions of Appley (Alam and Xie 2022, doi:10.1109/BigData55660.2022.10020352) if the difference
    has the same sign for all features.

    Examples
    --------
    >>> explainer = TExplainer(model, X_train)
    >>> explanation = explainer(X_test)
    >>> explanation.ranking(0)
    """

    def __init__(
        self, model: Any, data: pd.DataFrame | np.ndarray, *, attribution: Attribution = "symmetric",
        step: float = 0.3, further_values: int = 4, typical_values: int | None = None, background_rows: int = 100,
        log_odds: bool | None = None, categorical_features: Sequence[Sequence[Any]] = (),
        feature_range: tuple[Any, Any] | None = None, batch_size: int = 10_000,
    ) -> None:
        if str(attribution) == "gradient_x_input":  # an option up to version 0.1.3
            raise ValueError(
                'attribution="gradient_x_input" was removed. Use "taylor" for slope times deviation from the average, '
                'or "gradient" for slope times value: multiply explanation.gradients by explanation.data.'
            )
        if attribution not in get_args(Attribution):
            raise ValueError(f"unknown attribution {attribution!r}; choose from {get_args(Attribution)}")
        if not 0 < step <= 1:
            raise ValueError(f"step must be greater than 0 and at most 1, got {step}")
        if further_values < 0:
            raise ValueError("further_values must not be negative")
        if typical_values is not None and typical_values < 4:
            raise ValueError("typical_values must be at least 4")
        if background_rows < 1:
            raise ValueError("background_rows must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._features = Features(data)
        background, _ = self._features.matrix(data)

        self._attribution = attribution
        self._step = step
        groups = self._features.groups(categorical_features)
        self._space = FiniteDifferences(
            background, groups, feature_range, self._features.names, self._features.dates,
            further_values if attribution == "symmetric" else 0, typical_values,
            dict.fromkeys(self._features.categories, background_rows),
        )
        lowest, highest = np.nanmin(background, axis=0), np.nanmax(background, axis=0)
        # A feature_range can allow more values than occur.
        self._extremes = np.minimum(lowest, self._space.low), np.maximum(highest, self._space.high), len(background)
        self._usually_new = np.zeros(len(lowest))
        """Share of other rows with a new category: about that of the rows whose category occurs only once here."""
        for i in self._space.codes:
            self._usually_new[i] = np.sum(np.unique(background[:, i], return_counts=True)[1] == 1) / len(background)
        if self._space.codes and attribution not in _ADDITIVE:
            raise ValueError(
                f"categories have no slope, which {attribution!r} is based on: use the default attribution, or one-hot "
                f"encode {[self._features.names[i] for i in self._space.codes]}. If their numbers are quantities, do "
                "not list these columns in categorical_features."
            )
        self._check_slopes(background)
        self._model = TimedModel(model, self._features, batch_size)
        n_changed = min(background_rows, len(background)) if attribution == "symmetric" else 0
        n_changed *= sum(map(len, measured_values(self._space)))
        remedy = "fewer background_rows or typical_values" if n_changed > len(background) else "a sample as data"
        self._model.expect(len(background) + n_changed, remedy)
        without_outliers = np.clip(background, self._space.low, self._space.high)
        # For outliers, many models are so certain that they return a probability of exactly 0. That says nothing about
        # the others, so whether log-odds are explained does not depend on them.
        outputs = self._model.choose_output(without_outliers, log_odds)
        self.log_odds = self._model.log_odds
        if attribution == "symmetric" and feature_range is None:  # instances are compared with the data as it is
            changed = np.flatnonzero((np.abs(background - without_outliers) > 0).any(axis=1))  # not where it is NaN
            if len(changed):
                outputs[changed] = self._model(background[changed])
        else:
            background = without_outliers
        self.base_values = outputs.mean(axis=0)
        # Every call predicts these rows again, to notice if the model has changed in the meantime.
        known = np.linspace(0, len(outputs) - 1, 5).astype(int)
        tolerance = 0.001 * np.ptp(outputs, axis=0) + 1e-6 * np.abs(outputs).max()
        self._known = background[known], outputs[known], tolerance
        rounded = self._model.is_rounded(outputs)
        if attribution == "symmetric":
            by_name = np.argsort([str(name) for name in self._features.names])
            chosen = representative_rows(background[:, by_name], outputs, background_rows)
            self._model.resume()
            self._average = AverageEffects(self._space, self._model, background, background[chosen], outputs[chosen])
            rounded[chosen] |= self._average.rounded[:, None]
        self._model.expect(0)
        n_rounded = rounded.any(axis=1).sum()
        if n_rounded:
            warnings.warn(
                f"The model returned a probability of exactly 0 or 1 for {n_rounded} of {len(outputs)} rows of the "
                f"background data or after a change of one of their values, so the base values and "
                f'"symmetric" attributions are not exact. {_IF_ROUNDED}',
                stacklevel=2,
            )

    def explain(self, X: Any, target: Any = None) -> Explanation:
        """
        Explain the predictions for one or more instances.

        Parameters
        ----------
        X
            Instances with the features of ``data``: a data frame or matrix, or a single row.
        target
            Class label to explain, or one label per instance; output position for models without classes. By
            default, the most probable class of each instance, or the largest output of a function. Name one to compare
            signs between instances.
        """
        rows, index = self._features.matrix(X)
        self._space.check_categories(rows)
        self._check_slopes(rows)
        beyond = self._mostly_beyond_data(rows)
        if beyond:
            names = ", ".join(map(repr, beyond[:5])) + (f" and {len(beyond) - 5} others" if len(beyond) > 5 else "")
            warnings.warn(
                f"Most of the explained values of {names} are beyond those in the background data. If the rows are not "
                "scaled and encoded in the same way, or their columns have another order, these attributions mean "
                "nothing.",
                stacklevel=2,
            )
        known, before, tolerance = self._known
        m, all_outputs = len(rows), self._model(np.vstack([rows, known]))
        spread = np.ptp(all_outputs, axis=0)  # a single row of background data has none
        all_outputs, now = all_outputs[:m], all_outputs[m:]
        if now.shape != before.shape or (np.abs(now - before) > tolerance + 0.001 * spread).any():
            warnings.warn(
                "The model no longer returns the predictions that it returned when this explainer was created, so "
                "these attributions can be wrong. If it was fitted again, create a new explainer. If it is a PyTorch "
                "module, call module.eval() before you create one. The result of a function for a row must not depend "
                "on chance or on the other rows.",
                stacklevel=2,
            )
        column = self._model.explained_column(all_outputs, target)
        outputs = all_outputs[np.arange(m), column]
        at_once = max(1, _CELLS_AT_ONCE // (rows.shape[1] + len(self._space.further[0])))
        parts = [slice(start, start + at_once) for start in range(0, m, at_once)]
        results = [self._attributions(rows[part], outputs[part], column[part]) for part in parts]
        values, slopes, remainders, rounded = (np.concatenate(result) for result in zip(*results, strict=True))
        remainder = remainders if self._attribution == "symmetric" else None
        slopes[:, list(self._features.dates)] *= 86_400e6  # per day instead of per microsecond

        rounded |= self._model.is_rounded(all_outputs)[np.arange(m), column]
        if rounded.any():
            warnings.warn(
                f"The attributions of {rounded.sum()} of {m} instances are not reliable, because the model returned a "
                f"probability of exactly 0 or 1 for them or after a change of one feature. {_IF_ROUNDED}",
                stacklevel=2,
            )
        rounding_errors = 1e-6 * np.abs(outputs).sum()
        if remainder is not None and np.abs(remainder).sum() > 0.25 * np.abs(values).sum() + rounding_errors:
            warnings.warn(
                "These attributions can be far off, because the effects of single features miss much of what the model "
                "predicts (see Explanation.remainder). Many features seem to act together, or to take each other's "
                "place. xai_evaluation.metrics.faithfulness_correlation tells how well the attributions match the "
                "model.",
                stacklevel=2,
            )
        missing = np.abs(outputs - self.base_values[column] - values.sum(axis=1))
        # Less than 0.1 % of the attributions would not be noticed, and rounding errors do not count.
        incomplete = missing > 0.001 * np.abs(values).sum(axis=1) + 1e-6 * np.abs(outputs)
        if remainder is not None and incomplete.any():  # usual for "taylor", so that a warning would tell nothing
            warnings.warn(
                f"The attributions of {incomplete.sum()} of {m} instances do not add up to the predictions, because no "
                "change of a single feature shows which ones act together. Explanation.remainder is the joint effect "
                "that is missing.",
                stacklevel=2,
            )
        return Explanation(
            values=values,
            base_values=self.base_values[column] if self._attribution in _ADDITIVE else np.full(m, np.nan),
            data=self._features.readable(rows),
            predictions=outputs,
            targets=self._model.labels(column),
            index=index,
            feature_names=list(self._features.names),
            output=self._model.output,
            gradients=slopes,
            remainder=remainder,
            n_outputs=len(self.base_values),
        )

    def _mostly_beyond_data(self, rows: np.ndarray) -> list[Any]:
        """Names of the features for which more than half of the ``rows`` have a value beyond the background data."""
        lowest, highest, count = self._extremes
        # Among few rows, unusual values are not rare. They only count if they are far away.
        distance = np.where(self._space.range > 0, self._space.range, np.inf)
        distance[self._space.codes] = np.inf  # no category is far away
        distance = distance if len(rows) < 5 or count < 50 else np.zeros(len(distance))
        beyond = ((rows < lowest - distance) | (rows > highest + distance)).mean(axis=0) > 0.5 + self._usually_new
        beyond[list(self._features.dates)] = False  # new data are usually later
        # A few rows of background data do not tell what is usual. And among hundreds of features, one can be beyond
        # them by chance if only a few rows are explained.
        if count < 10 or (len(rows) < 20 and beyond.mean() <= 0.01):
            return []
        return [self._features.names[i] for i in np.flatnonzero(beyond)]

    def _check_slopes(self, rows: np.ndarray) -> None:
        """Raise if some ``rows`` have missing numbers, and attributions are based on slopes."""
        gaps = np.flatnonzero(np.isnan(rows).any(axis=0))
        if len(gaps) and self._attribution != "symmetric":
            raise ValueError(
                f"missing values have no slope, which {self._attribution!r} is based on: use the default attribution, "
                f"or fill the gaps in {[self._features.names[i] for i in gaps]} first"
            )

    def _attributions(self, rows: np.ndarray, outputs: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, ...]:
        """Attributions, slopes and remainders of some instances, and whether an output was rounded for each of them."""
        additive, codes = self._attribution in _ADDITIVE, self._space.codes
        windows = self._space.windows(self._model, rows, outputs, column, self._step, to_median=additive)
        slopes, remainder, rounded = windows.slopes, np.zeros(len(rows)), windows.rounded
        slopes[:, codes] = np.nan
        if self._attribution == "symmetric":
            values, remainder, also_rounded = self._average.attributions(
                rows, outputs, self.base_values[column], column, windows
            )
            rounded |= also_rounded
        elif self._attribution == "taylor":
            values = slopes * (rows - self._space.mean)
            for i in codes:
                values[:, i] = outputs - windows.elsewhere[:, self._space.further[0] == i] @ self._space.shares[i]
        else:
            values = slopes * self._space.range
        return values, slopes, remainder, rounded

    __call__ = explain  # no function of its own, so that warnings point to the caller
