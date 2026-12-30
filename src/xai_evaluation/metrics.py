"""
Quantitative evaluation of explanations.

==========================  ==============================================================  ===================
Function                    Question                                                        Best value
==========================  ==============================================================  ===================
`prediction_gap`            Do the features that rank first matter most to the model?       high PGI, low PGU
`faithfulness_correlation`  Do signs and sizes match the effects of replacing features?     close to 1
`local_accuracy`            Do base value and attributions add up to the prediction?        error 0, LAP 1
`stability`                 Do similar instances get similar explanations?                  0
`consistency`               Do neighbors in the data get more similar explanations?         high
`agreement`                 How far are the attributions from those of another explainer?   0
==========================  ==============================================================  ===================

No metric is enough on its own. An explanation that is the same for every instance is perfectly stable, and random
numbers can be scaled so that they add up to the prediction. Look at faithfulness first, and at stability to choose
between explainers that are about equally faithful.

Every function takes the model, a mapping from names to explainers, and the instances to evaluate. All explainers are
exposed to the same instances and perturbations, and explain the class that the model predicts for the instance. The
result is a data frame with one row per explainer or, with ``per_instance=True``, one row per instance. The latter tells
whether a difference between two explainers of this model is more than chance: compare the mean of the differences with
its standard error. As a rule of thumb, use at least 100 instances, and 200 for tree ensembles.

The easiest way to compare a method of your own is :func:`xai_evaluation.baselines.custom_explainer`, which takes care
of classes, log-odds and data frames. In general, an explainer is any callable ``explain(X, target)`` that returns
attributions of the same model, one row per row of ``X``, such as a :class:`texplainer.TExplainer` or one of the
adapters in :mod:`xai_evaluation.baselines`. ``target`` holds the class label to explain for each row. A method that
always explains the second of two classes, as TreeSHAP does for boosted trees, needs the opposite signs where
``target`` is the first.

Compare only explainers of the same output. The same method gets different scores for log-odds and for probabilities,
usually a higher correlation for log-odds. All functions warn if the outputs differ. An array or data frame of
attributions counts as an explanation of what the model returns: for a classifier, of probabilities. If it explains
log-odds, return an :class:`xai_evaluation.Explanation`, for example ``dataclasses.replace(other(X, target),
values=array, base_values=base)``, where ``other`` is another explainer of log-odds, such as a T-Explainer, and ``base``
the output that the attributions are relative to. For TreeSHAP, ``shap_explainer(..., tree=True)`` does all this.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy
from functools import cached_property
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors

from ._data import Features
from ._model import ModelAdapter
from ._space import FeatureSpace, observed
from .explanation import Explanation

Explainers = Mapping[str, Callable[[Any, np.ndarray], "Explanation | np.ndarray | pd.DataFrame"]]


def prediction_gap(
    model: Any, explainers: Explainers, X: Any, data: Any = None, *, top_k: int | Iterable[int] | None = None,
    categorical_features: Sequence[Sequence[Any]] = (), n_rows: int = 20, seed: int = 0, per_instance: bool = False,
) -> pd.DataFrame:
    """
    Prediction gap on important and on unimportant features (PGI and PGU).
    ``pgi`` is the mean absolute change of the prediction when the ``top_k`` features with the largest absolute
    attributions take the values of other instances. High values are good: these features do matter to the model.
    ``pgu`` is the same when all *other* features are replaced. Low values are good: the ``top_k`` features suffice for
    the prediction. Both are needed. If either of two features is enough for a prediction, for example, replacing one
    of them changes nothing, although it is important.
    The prediction is the probability of the predicted class, or the output of a regressor, whatever the explainers
    explain. The row ``"random ranking"`` tells what an explanation without any information achieves.

    Parameters
    ----------
    data
        Rows that the replacement values are drawn from, ``X`` by default. A single row of zeros, the usual choice for
        images, favors attributions relative to 0.
    top_k
        Numbers of features to replace, over which the gaps are averaged. Up to a quarter of the features by default.
    categorical_features
        The columns of each categorical feature, by name or position: those of its one-hot encoding, or a single one
        with a number for each category, e.g. ``[["color_red", "color_blue"], ["store"]]``. One-hot columns count as
        one feature and are replaced together. Its attribution is the sum over them, which is right for effects, while
        slopes cancel out. Columns with text or a category type need not be listed.
    n_rows
        Number of rows drawn from ``data`` for every instance. For each explainer, instance and number in ``top_k``, the
        model predicts twice as many.
    seed
        Determines these rows, the random ranking, and the order of features with equal attributions, which is the same
        for all explainers.
    per_instance
        Return the gaps of every instance instead of their means.

    Notes
    -----
    Only the order of the absolute attributions matters here, and not their signs and sizes. What counts is how much the
    prediction depends on a feature, even if its value is average and its effect, relative to the average, is 0. Slopes,
    or one ranking for all instances, can therefore do as well as exact effects. :func:`faithfulness_correlation` tells
    them apart.

    The original definitions add small Gaussian noise to the features instead of replacing them. That evaluates
    sensitivity to small changes, to which models with thresholds, like tree ensembles, hardly react.

    References
    ----------
    Dai et al. (2022). Fairness via explanation quality. AIES. arXiv:2205.07277.
    Agarwal et al. (2022). OpenXAI: Towards a transparent evaluation of model explanations. NeurIPS. arXiv:2206.11104.
    Related: deletion and insertion (Petsiuk et al., 2018, arXiv:1806.07421), comprehensiveness and sufficiency (DeYoung
    et al., 2020, arXiv:1911.03429). On the choice of replacements: Covert et al. (2021), arXiv:2011.14878.
    """
    evaluation = _Evaluation(model, explainers, X, data)
    x, unit = evaluation.x, evaluation.units(categorical_features)
    n_units = unit.max() + 1
    if top_k is None:
        top_k = range(1, int(np.ceil(n_units / 4)) + 1)
    ks = [top_k] if isinstance(top_k, (int, np.integer)) else list(top_k)
    if n_units < 2:
        raise ValueError("prediction_gap ranks features and needs at least two of them")
    if not ks or min(ks) < 1 or max(ks) >= n_units:
        raise ValueError(f"top_k must be between 1 and {n_units - 1}, the number of features minus 1")
    random = np.random.default_rng(seed)
    rows = evaluation.draw_rows(random, n_rows)
    lottery = random.random((len(x), n_units))

    def gaps(rank: np.ndarray) -> dict[str, np.ndarray]:
        def change(replace: np.ndarray) -> np.ndarray:
            outputs = evaluation.explained_output(np.where(replace[:, :, unit], rows, x[:, None]))
            return np.abs(outputs - evaluation.predictions[:, None]).mean(axis=1)

        return {
            "pgi": np.mean([change(rank < k) for k in ks], axis=0),
            "pgu": np.mean([change(rank >= k) for k in ks], axis=0),
        }

    results = {}
    for name, explain in explainers.items():
        importance = np.abs(_sum_by_unit(evaluation.explain(name, explain)[0], unit))
        rank = np.argsort(np.lexsort((lottery, -importance)), axis=1)
        results[name] = gaps(rank[:, None])
    rows = rows[:, np.arange(n_rows) % rows.shape[1]]  # repeated if there are fewer: each gets another ranking
    results["random ranking"] = gaps(random.random((*rows.shape[:2], n_units)).argsort(axis=2))
    return _table(results, evaluation, per_instance)


def faithfulness_correlation(
    model: Any, explainers: Explainers, X: Any, data: Any = None, *, subset_size: int | None = None,
    n_subsets: int = 50, categorical_features: Sequence[Sequence[Any]] = (), n_rows: int = 100,
    seed: int = 0, per_instance: bool = False,
) -> pd.DataFrame:
    """
    Faithfulness correlation: do the attributions, with their signs and sizes, match the effects of the features?
    Random subsets of the features take the values of other instances. ``correlation`` is the correlation, over these
    subsets, between the sum of their attributions and the average change of the output. For exact effects in a model
    without interactions it is nearly 1, and approaches 1 with more ``n_rows``. It is about 0 for random numbers, and
    negative if the signs are wrong. An explanation without any effect gets 0.
    Each explainer is evaluated on the output that it explains, for example log-odds. The metric is meant for
    attributions that are effects, as SHAP values and the default ones of T-Explainer are, and not for slopes. It does
    not notice if all attributions are multiplied by the same number, or if the same number is added to all of them.

    Parameters
    ----------
    subset_size
        Number of features in each subset. Half of the features by default. If features interact, this decides which
        attributions match best: half of the features those that divide the effect of an interaction equally, as SHAP
        and T-Explainer do, a single feature the effect of changing only this feature of the instance, and nearly all
        features the average effect of its value on other instances (partial dependence).
    n_subsets
        Number of subsets per instance. The model predicts ``n_subsets * n_rows`` rows for each, no matter how many
        explainers of the same output there are.
    data, categorical_features, n_rows, seed, per_instance
        As for :func:`prediction_gap`.

    References
    ----------
    Bhatt et al. (2020). Evaluating and aggregating feature-based model explanations. IJCAI. arXiv:2005.00631. One
    reference value replaces each feature there, such as its average, which may be impossible for the feature.
    Sensitivity-n of Ancona et al. (2018), arXiv:1711.06104, is the same for a range of subset sizes.
    """
    evaluation = _Evaluation(model, explainers, X, data)
    x, unit = evaluation.x, evaluation.units(categorical_features)
    n_units = unit.max() + 1
    if n_units < 2:
        raise ValueError("faithfulness_correlation replaces a part of the features and needs at least two of them")
    size = n_units // 2 if subset_size is None else subset_size
    if not 1 <= size < n_units:
        raise ValueError(f"subset_size must be between 1 and {n_units - 1}, the number of features minus 1")
    random = np.random.default_rng(seed)
    rows = evaluation.draw_rows(random, n_rows)
    subsets = random.random((len(x), n_subsets, n_units)).argsort(axis=2) < size

    def effects(output: str) -> np.ndarray:
        def average(subset: np.ndarray) -> np.ndarray:
            points = np.where(subset[:, None, unit], rows, x[:, None])
            return evaluation.explained_output(points, output).mean(axis=1)

        # The change without its constant part, the output for the instance, which does not matter for the correlation.
        return -np.stack([average(subsets[:, i]) for i in range(n_subsets)], axis=1)

    known: dict[str, np.ndarray] = {}
    results = {}
    for name, explain in explainers.items():
        values, explanation = evaluation.explain(name, explain)
        output = "prediction" if explanation is None else explanation.output
        if output not in known:
            known[output] = effects(output)
        attributed = np.einsum("msu,mu->ms", subsets, _sum_by_unit(values, unit))
        results[name] = {"correlation": _correlation(attributed, known[output])}
    return _table(results, evaluation, per_instance)


def local_accuracy(
    model: Any, explainers: Explainers, X: Any, *, tolerance: float = 0.05, per_instance: bool = False
) -> pd.DataFrame:
    """
    Local accuracy preservation (LAP): do base value and attributions add up to the output of the model?
    ``error`` is the mean distance between this sum and the output, relative to the mean distance between the outputs of
    the model and their average. 0 is exact, and 1 is as far off as an explanation that consists of the average only.
    ``lap`` is the share of instances whose relative error is at most ``tolerance``.
    Each explainer is evaluated on the output that it explains, for example log-odds. It must return an
    :class:`xai_evaluation.Explanation`, which has base values. For attributions without an additive form, such as
    slopes, they are NaN, and so are the results.

    Notes
    -----
    This is a check of the bookkeeping, and no evidence that the right features are credited: SHAP values, which always
    add up, and arbitrary numbers that are scaled to add up get a perfect score.

    References
    ----------
    Local accuracy: Lundberg and Lee (2017). A unified approach to interpreting model predictions. NeurIPS.
    arXiv:1705.07874. Completeness: Sundararajan et al. (2017), arXiv:1703.01365. The relative error is similar to that
    of Lundberg et al. (2020), arXiv:1905.04610, who divide by the size of the output instead of its spread.
    """
    evaluation = _Evaluation(model, explainers, X)
    rows = np.arange(len(evaluation.x))
    results = {}
    for name, explain in explainers.items():
        _, explanation = evaluation.explain(name, explain)
        if explanation is None:
            raise TypeError(f"{name} returned no base values; local accuracy needs an Explanation")
        outputs = evaluation.on_scale(explanation.output)(evaluation.x)
        actual = outputs[rows, evaluation.column]
        spread = np.abs(actual - outputs.mean(axis=0)[evaluation.column]).mean()
        if spread == 0:
            raise ValueError("local accuracy needs instances with different predictions")
        error = np.abs(explanation.reconstruction - actual) / spread
        results[name] = {"error": error, "lap": np.where(np.isnan(error), np.nan, error <= tolerance)}
    return _table(results, evaluation, per_instance)


def stability(
    model: Any, explainers: Explainers, X: Any, data: Any = None, *, noise: float | Sequence[float] = 0.01,
    n_samples: int = 10, aggregate: Literal["mean", "max"] = "mean", categorical_features: Sequence[Sequence[Any]] = (),
    seed: int = 0, per_instance: bool = False,
) -> pd.DataFrame:
    """
    Stability of explanations when the instance changes a little, or not at all. Lower is more stable.
    Each instance is compared with ``n_samples`` copies that have a little noise added, not counting those for which the
    model predicts another class. The change between two explanations is the length of their difference relative to the
    length of the longer one, a number between 0 and 2.

    - ``sensitivity`` is this change.
    - ``ris``, relative input stability, divides it by the relative change of the input. This is the length of the noise
      divided by that of the instance, both in units of the spread of each feature, and the latter measured from the
      smallest usual values.
    - ``ros``, relative output stability, divides it by the change of the model output, in log-odds or, if the model
      counts votes or rules out classes with a probability of 0, in probabilities. For regressors and functions, the
      unit is the standard deviation of the predictions. Where the explanation changes and the output does not, ``ros``
      is infinite. This is common for small tree models.
    - ``res``, run explanation stability, is the change between two explanations of the *same* instance. It is 0 for
      deterministic explainers. For explainers that draw random samples, it is the part of ``sensitivity`` that more
      samples would reduce.

    ``sensitivity`` and ``res`` are means over the instances; ``ris`` and ``ros`` are medians, since such ratios have
    outliers.

    Parameters
    ----------
    data
        Background data, ``X`` by default. It defines the spread of each feature: the distance between the 5th and 95th
        percentiles divided by 0.9, or between the 1st and 99th divided by 2 if this is more, but at most the range
        without outliers. If nearly all rows have the same value, so that both are 0, it is this range.
    noise
        Standard deviation of the noise as a fraction of the spread of each feature, which is its range if its values
        are evenly spread: one number, or one per feature. For columns of a data frame that have a type for whole
        numbers, it is rounded up or down at random, so that its average size stays the same. Copies that are not
        changed at all do not count. Missing values, dates and features with only two values are never changed.
    n_samples
        Number of copies of each instance. Every explainer explains these copies, and the instance itself twice.
    aggregate
        ``"mean"`` averages over the copies of an instance; ``ris`` and ``ros`` divide the average change of the
        explanation by that of the input or output. ``"max"`` takes the worst copy, as in the original definitions of
        RIS, ROS and max-sensitivity. This maximum of ``ros`` has no limit: it grows with ``n_samples``, because some
        copies hardly change the output. Copies that do not change it at all are then left out.
    categorical_features
        As for :func:`prediction_gap`. These features are never changed.
    seed
        Determines the noise.
    per_instance
        Return the values of every instance instead of their means and medians.

    Notes
    -----
    A constant explanation has a sensitivity of 0, so stability means nothing without faithfulness. The change is
    relative to the length of the explanation. Compare explainers that measure effects from the same reference: effects
    relative to 0 are longer than those relative to the average and seem more stable.

    References
    ----------
    RIS and ROS: Agarwal et al. (2022). Rethinking stability for attribution-based explanations. arXiv:2203.06877. The
    relative change of whole vectors, instead of single attributions, is from OpenXAI (arXiv:2206.11104, version 5).
    Average sensitivity: Bhatt et al. (2020), arXiv:2005.00631. Max-sensitivity: Yeh et al. (2019), arXiv:1901.09392.
    RES: Ortigossa et al. (2024). T-Explainer. arXiv:2404.16495. It is defined there as the largest distance to the mean
    of several runs, which depends on the number of runs and on the unit of the output. Amparore et al. (2021),
    arXiv:2106.00461, compare the most important features of repeated explanations.
    """
    evaluation = _Evaluation(model, explainers, X, data)
    x, space = evaluation.x, evaluation.space(categorical_features)
    m, n = x.shape
    deviation = np.broadcast_to(np.asarray(noise, dtype=float), n)
    if not (np.isfinite(deviation) & (deviation >= 0)).all():
        raise ValueError("noise must not be negative")
    deviation = deviation * space.spread * [len(np.unique(observed(column))) > 2 for column in evaluation.background.T]
    deviation[[*space.codes, *evaluation.features.dates]] = 0
    if aggregate not in ("mean", "max"):
        raise ValueError(f"unknown aggregate {aggregate!r}")

    random = np.random.default_rng(seed)
    shift = deviation * random.normal(size=(m, n_samples, n))
    whole = evaluation.features.is_whole
    shift[:, :, whole] = np.floor(shift[:, :, whole] + random.random((m, n_samples, whole.sum())))
    shift = np.where(np.isnan(x)[:, None], 0, shift)
    is_changed = shift.any(axis=2)
    if not is_changed.any():
        raise ValueError(
            "no feature is changed: noise is 0 or too small for whole numbers, or data has no feature with more than "
            "two values that is neither categorical nor a date"
        )
    samples = x[:, None] + shift
    outputs = evaluation.predict(samples.reshape(-1, n)).reshape(m, n_samples, -1)
    kept = is_changed & (outputs.argmax(axis=2) == evaluation.column[:, None])
    if not kept.any():
        raise ValueError("no perturbation keeps the predicted class of any instance; reduce noise")
    lost = m - kept.any(axis=1).sum()
    if lost:
        reason = "changed their class or, rounded to whole numbers, nothing" if whole.any() else "changed their class"
        warnings.warn(f"left out {lost} of {m} instances, because all perturbations {reason}", stacklevel=2)

    length = np.linalg.norm(_coordinates(x, space), axis=1, keepdims=True)
    moved = np.divide(shift, space.spread, out=np.zeros_like(shift), where=space.spread > 0)
    input_change = np.linalg.norm(moved, axis=2) / np.where(length > 0, length, 1)
    before, after = evaluation.informative_outputs(x), evaluation.informative_outputs(samples.reshape(-1, n))
    output_change = np.linalg.norm(after.reshape(m, n_samples, -1) - before[:, None], axis=2)

    def combined(change: np.ndarray) -> np.ndarray:
        return _over_kept(np.max, change, kept) if aggregate == "max" else _over_kept(np.mean, change, kept)

    def relative(change: np.ndarray, reference: np.ndarray) -> np.ndarray:
        if aggregate == "max":
            return _over_kept(np.max, _ratio(change, reference), kept & (reference > 0))
        return _ratio(combined(change), combined(reference))

    results = {}
    for name, explain in explainers.items():
        original, _ = evaluation.explain(name, explain)
        again, _ = evaluation.explain(name, explain)
        changed, _ = evaluation.explain(name, explain, samples.reshape(-1, n), np.repeat(evaluation.target, n_samples))
        change = _relative_distance(original[:, None], changed.reshape(m, n_samples, n))
        results[name] = {
            "sensitivity": combined(change),
            "ris": relative(change, input_change),
            "ros": relative(change, output_change),
            "res": _relative_distance(original, again),
        }
    return _table(results, evaluation, per_instance, medians=("ris", "ros"))


def consistency(
    model: Any, explainers: Explainers, X: Any, *, n_neighbors: int = 5,
    categorical_features: Sequence[Sequence[Any]] = (), per_instance: bool = False,
) -> pd.DataFrame:
    """
    Consistency across instances (CAI): do neighbors in the data get similar explanations?
    ``cai`` is the mean cosine similarity between the explanation of an instance and those of its nearest neighbors in
    ``X`` with the same predicted class. ``excess`` is the part of it that exceeds the similarity to the other instances
    of that class. Judge explainers by ``excess``: an explanation that ignores the instance has a ``cai`` of 1, better
    than a correct one, but an ``excess`` of 0. If a class has no other instances, ``excess`` is NaN.
    An ``excess`` of 0 is not always wrong: the slopes of a linear model are the same everywhere. A high one is not
    always right: the deviation of the instance from the average gets it too, although it ignores the model.
    Distances between instances are relative to the spread of each feature, which :func:`stability` defines, and
    outliers count as equal to the largest or smallest of the other values. Neighbors are closer in larger data, so
    that values for different ``X`` cannot be compared. The values that ``per_instance=True`` returns depend on each
    other, because every explanation also counts for its neighbors. The uncertainty of their mean is therefore larger
    than its standard error: about 1.5 times, or twice for slopes.

    Parameters
    ----------
    n_neighbors
        Number of neighbors of each instance.
    categorical_features
        As for :func:`prediction_gap`. Two different categories have the same distance then, whatever their numbers are.
        Missing values count as one more category.
    per_instance
        Return the values of every instance instead of their means.

    References
    ----------
    Interpretation consistency: Chu et al. (2018). Exact and consistent interpretation for piecewise linear neural
    networks: A closed form solution. KDD. arXiv:1802.06259. ``excess`` is an addition of this package.
    """
    evaluation = _Evaluation(model, explainers, X)
    space = evaluation.space(categorical_features)
    scaled = _coordinates(np.clip(evaluation.x, space.low, space.high), space)
    neighbors = {}
    for c in np.unique(evaluation.column):
        members = np.flatnonzero(evaluation.column == c)
        if len(members) > 1:
            search = NearestNeighbors(n_neighbors=min(n_neighbors, len(members) - 1)).fit(scaled[members])
            neighbors[c] = members, search.kneighbors(return_distance=False)
    if not neighbors:
        raise ValueError("consistency needs at least two instances with the same predicted class")
    results = {}
    for name, explain in explainers.items():
        values, _ = evaluation.explain(name, explain)
        length = np.linalg.norm(values, axis=1, keepdims=True)
        # One more coordinate makes two explanations without any effect equal, and different from all others.
        directions = np.hstack([values / np.where(length > 0, length, 1.0), length == 0])
        near, others = np.full((2, len(values)), np.nan)
        for members, nearest in neighbors.values():
            unit_vectors = directions[members]
            similarity = np.einsum("mi,mki->mk", unit_vectors, unit_vectors[nearest])
            near[members] = similarity.mean(axis=1)
            n_others = len(members) - 1 - nearest.shape[1]
            if n_others > 0:
                others[members] = (unit_vectors @ unit_vectors.sum(axis=0) - 1 - similarity.sum(axis=1)) / n_others
        results[name] = {"cai": near, "excess": near - others}
    return _table(results, evaluation, per_instance)


def agreement(
    model: Any, explainers: Explainers, X: Any, reference: Callable[[Any, np.ndarray], Any], *,
    categorical_features: Sequence[Sequence[Any]] = (), per_instance: bool = False,
) -> pd.DataFrame:
    """
    Agreement with another explainer: how far are the attributions from those of the ``reference``?
    ``distance`` is the sum of the absolute differences between the attributions of both, relative to the sum of the
    absolute attributions of the ``reference``. It is 0 if they are the same, and 1 for an explanation that consists of
    zeros. The result is the median over the instances.

    Parameters
    ----------
    reference
        The explainer to compare with, for example TreeSHAP, or a T-Explainer for an older version of the model. In the
        latter case, a warning tells that it explains another model than the one evaluated.
    categorical_features
        As for :func:`prediction_gap`. The attribution of a one-hot encoded feature is the sum over its columns.
    per_instance
        Return the distance of every instance instead of their median.

    Notes
    -----
    This only tells which attributions are right if the ``reference`` is. Two explainers can agree and both be wrong.
    """
    if not callable(reference):
        raise TypeError("reference must be an explainer. For known attributions, pass lambda X, target: attributions.")
    evaluation = _Evaluation(model, explainers, X)
    unit = evaluation.units(categorical_features)
    expected = _sum_by_unit(evaluation.explain("the reference", reference)[0], unit)
    size = np.abs(expected).sum(axis=1)
    results = {}
    for name, explain in explainers.items():
        values = _sum_by_unit(evaluation.explain(name, explain)[0], unit)
        results[name] = {"distance": _ratio(np.abs(values - expected).sum(axis=1), size)}
    return _table(results, evaluation, per_instance, medians=("distance",))


class _Evaluation:
    """The instances under evaluation, with the model output of each that is being explained."""

    def __init__(self, model: Any, explainers: Explainers, X: Any, data: Any = None) -> None:
        if not isinstance(explainers, Mapping):
            raise TypeError('explainers must be a dictionary, for example {"T-Explainer": explainer}')
        self.original = X
        self.features = Features(X)
        self.x, self.index = self.features.matrix(X)
        self.background = self.x if data is None else self.features.matrix(data)[0]
        self.predict = ModelAdapter(model, self.features)
        self.outputs = self.predict(self.x)
        self.column = self.predict.explained_column(self.outputs, stacklevel=4)
        self.target = self.predict.labels(self.column)
        self.predictions = self.outputs[np.arange(len(self.x)), self.column]
        self.explained: set[str] = set()
        """What the explanations so far refer to, for example log-odds."""

    def explain(
        self, name: str, explain: Callable[[Any, Any], Any], x: np.ndarray | None = None, target: Any = None
    ) -> tuple[np.ndarray, Explanation | None]:
        """
        Attributions of an explainer, and the explanation that they belong to if it returns more than an array.
        They are for the instances or for other rows ``x`` with the given targets.
        """
        columns = self.features.columns
        if x is None:
            x, target, rows = self.x, self.target, copy(self.original)
        else:
            rows = self.features.original(x.copy())
        result = explain(rows, np.array(target))  # copies, because some explainers change their input
        explanation = result if isinstance(result, Explanation) else None
        try:
            values = np.asarray(result if explanation is None else explanation.values, dtype=float)
        except (TypeError, ValueError):
            raise TypeError(
                f"{name} should return an array of numbers, a data frame or an xai_evaluation.Explanation, but "
                f"returned {type(result)}. For SHAP and LIME, use the adapters in xai_evaluation.baselines."
            ) from None
        if values.shape != x.shape:
            raise ValueError(f"{name} should return attributions of shape {x.shape}, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} returned attributions that are missing or infinite")
        names = list(getattr(result, "columns", ()) if explanation is None else explanation.feature_names)
        if columns is not None and set(columns) == set(names):
            values = values[:, [names.index(column) for column in columns]]

        output = "prediction" if explanation is None else explanation.output
        if output not in ("prediction", "probability", "log-odds", "logit"):
            raise ValueError(f"{name} explains an unknown output {output!r}; use 'probability' or 'log-odds'")
        self.explained.add(output if output in ("log-odds", "logit") else self.predict.output)
        if explanation is not None and x is self.x:
            claimed = np.asarray(explanation.predictions, dtype=float)
            actual = self.explained_output(x[:, None], output)[:, 0]
            if output == "log-odds":  # those of a probability of 0 are only a limit, which can differ
                claimed, actual = expit(claimed), expit(actual)
            if not np.allclose(claimed, actual, rtol=1e-3, atol=1e-6 + 1e-3 * np.ptp(actual)):
                warnings.warn(f"{name} explains another class, model or output than the one evaluated", stacklevel=3)
        return values, explanation

    def units(self, categorical_features: Sequence[Sequence[Any]]) -> np.ndarray:
        """Number of the feature that each column belongs to. The columns of a categorical feature share theirs."""
        first = np.arange(self.x.shape[1])
        for columns in self.features.groups(categorical_features):
            first[columns] = min(columns)
        return np.unique(first, return_inverse=True)[1]

    def space(self, categorical_features: Sequence[Sequence[Any]]) -> FeatureSpace:
        """What the background data reveals about the values of the features."""
        return FeatureSpace(self.background, self.features.groups(categorical_features), names=self.features.names)

    def draw_rows(self, random: np.random.Generator, n_rows: int) -> np.ndarray:
        """Rows of the background data for each instance, shape ``(m, n_rows, n)``. All rows if there are fewer."""
        size = len(self.background)
        if size <= n_rows:
            return np.broadcast_to(self.background, (len(self.x), *self.background.shape))
        return self.background[random.integers(size, size=(len(self.x), n_rows))]

    def on_scale(self, output: str) -> Callable[[np.ndarray], np.ndarray]:
        """The model with the output that an explanation refers to."""
        if output == "log-odds":
            return self._log_odds
        if output == "logit":
            return lambda x: _centered_logits(self.predict(x))
        return self.predict

    @cached_property
    def _log_odds(self) -> ModelAdapter:
        predict = copy(self.predict)
        # Judged from the instances too, because the background can be a single row far from them, such as zeros.
        predict.use_log_odds(np.vstack([self.background, self.x]), np.vstack([self._background_outputs, self.outputs]))
        return predict

    def explained_output(self, points: np.ndarray, output: str = "prediction") -> np.ndarray:
        """Output for the class of each instance, for several ``points`` per instance: ``(m, k, n) -> (m, k)``."""
        m, k, n = points.shape
        outputs = self.on_scale(output)(points.reshape(-1, n)).reshape(m, k, -1)
        return np.take_along_axis(outputs, self.column[:, None, None], axis=2)[:, :, 0]

    @cached_property
    def _default_output(self) -> str:
        """What the explainers explain by default. They decide without outliers, for which many models return a 0."""
        rows = self.features.without_outliers(self.background)
        is_same = np.array_equal(rows, self.background, equal_nan=True)
        outputs = self._background_outputs if is_same else self.predict(rows)
        return "log-odds" if self.predict.has_log_odds(rows, outputs) else "probability"

    @cached_property
    def _background_outputs(self) -> np.ndarray:
        return self.outputs if self.background is self.x else self.predict(self.background)

    def informative_outputs(self, x: np.ndarray) -> np.ndarray:
        """Outputs whose changes can be compared: log-odds if they are finite, and no units for regressors."""
        if self.predict.probabilistic:
            outputs = self.on_scale(self._default_output)(x)
            return outputs[:, 1:] if outputs.shape[1] == 2 else outputs  # two classes have opposite changes
        spread = self.outputs.std(axis=0)
        return self.predict(x) / np.where(spread > 0, spread, 1)


def _centered_logits(p: np.ndarray) -> np.ndarray:
    logits = np.log(np.maximum(p, np.finfo(float).tiny))
    return logits - logits.mean(axis=1, keepdims=True)


def _coordinates(x: np.ndarray, space: FeatureSpace) -> np.ndarray:
    """
    Position of the rows, in units of the spread of each feature.
    Categories with a number get one-hot columns, and features with missing values one column that tells where they are.
    """
    gaps = np.isnan(x)
    position = np.divide(x - space.low, space.spread, out=np.zeros_like(x), where=space.spread > 0)
    position[:, space.codes], position[gaps] = 0, 0
    return np.hstack([position, gaps[:, gaps.any(axis=0)], *(x[:, [i]] == space.levels[i] for i in space.codes)])


def _sum_by_unit(values: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Sum the attributions of the columns that belong to the same feature."""
    return np.stack([values[:, unit == u].sum(axis=1) for u in range(unit.max() + 1)], axis=1)


def _relative_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Length of the difference of two explanations relative to the longer one; 0 if both are 0."""
    longest = np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1))
    return np.linalg.norm(a - b, axis=-1) / np.where(longest > 0, longest, 1)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Quotient that is 0 for 0 / 0 and infinite for other divisions by 0."""
    result = np.where(numerator > 0, np.inf, numerator)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def _over_kept(function: Callable[..., np.ndarray], values: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Mean or maximum of each row over the entries that are kept, NaN for rows without any."""
    return np.array([function(row[use]) if use.any() else np.nan for row, use in zip(values, kept, strict=True)])


def _correlation(attributed: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Correlation in each row. 0 if nothing is attributed, NaN if nothing happens."""
    a, b = attributed - attributed.mean(axis=1, keepdims=True), actual - actual.mean(axis=1, keepdims=True)
    # Differences that are only rounding errors count as 0.
    size_a, size_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    size_a[size_a <= 1e-9 * np.linalg.norm(attributed, axis=1)] = 0
    size_b[size_b <= 1e-9 * np.linalg.norm(actual, axis=1)] = 0
    product = np.einsum("ms,ms->m", a, b)
    result = np.divide(product, size_a * size_b, out=np.zeros(len(a)), where=(size_a > 0) & (size_b > 0))
    return np.where(size_b > 0, result, np.nan)


def _table(
    results: dict[str, dict[str, np.ndarray]], evaluation: _Evaluation, per_instance: bool,
    medians: Sequence[str] = (),
) -> pd.DataFrame:
    """One row per explainer, or one row per instance with the explainers side by side."""
    if len(evaluation.explained) > 1:
        outputs = " and ".join(sorted(evaluation.explained))
        remedy = "see captum_explainer" if "logit" in outputs else "set log_odds to the same value for all"
        warnings.warn(
            f"explainers of different outputs, {outputs}, cannot be compared: {remedy}. An array counts as an "
            "explanation of what the model returns; for another output, return an xai_evaluation.Explanation.",
            stacklevel=3,
        )
    tables = {name: pd.DataFrame(measures, index=evaluation.index) for name, measures in results.items()}
    if per_instance:
        return pd.concat(tables, axis=1)
    summaries = {
        name: table.mean().where(~table.columns.isin(medians), table.median()) for name, table in tables.items()
    }
    return pd.DataFrame(summaries).T
