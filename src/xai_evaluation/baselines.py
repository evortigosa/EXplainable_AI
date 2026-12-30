"""
SHAP, LIME, Captum and methods of your own behind the interface that :mod:`xai_evaluation.metrics` expects.
Each function returns an explainer, a callable ``explain(X, target)`` that returns an
:class:`xai_evaluation.Explanation`. By default, it explains the most probable class. SHAP and LIME need the extra
``baselines``, and Captum the extra ``captum``.
By default, SHAP and LIME explain the same output as :class:`texplainer.TExplainer` if they get the same data: log-odds
of classifiers that have them, although both are often used for probabilities. Explanations of different outputs cannot
be compared.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ._data import Features
from ._model import ModelAdapter
from .explanation import Explanation

if TYPE_CHECKING:
    import torch


class Explainer(Protocol):
    """What the functions of this module return."""

    def __call__(self, X: Any, target: Any = None, /) -> Explanation:
        """Explain the instances ``X`` for the class ``target``, by default for their most probable one."""
        ...


def shap_explainer(
    model: Any, data: Any, *, tree: bool = False, log_odds: bool | None = None,
    max_evals: int | None = None, seed: int = 0,
) -> Explainer:
    """
    SHAP values.
    Effects are relative to at most 100 rows of ``data``, which are drawn at random. SHAP computes exact values for up
    to 10 features and draws random permutations for more, unless ``tree`` is true.
    TreeSHAP, for ``tree=True``, is exact for any number of features, except for the probabilities of boosted trees,
    which SHAP only approximates. It does not support every tree model: no multiclass gradient boosting, for example, no
    text or categories, and log-odds only for binary gradient boosting. The explainer raises an error if its values miss
    a prediction by more than 1 % of the spread of all predictions.

    Parameters
    ----------
    log_odds
        Whether to explain log-odds instead of probabilities. By default, true for models with ``predict_proba``, except
        those that count votes, like random forests, or rule out classes with a probability of exactly 0, judging from
        ``data``. TreeSHAP explains random forests only in probabilities.
    max_evals
        Number of combinations of features to evaluate for an instance, with all of these rows. By default, it is 500
        for more than 10 features. ``2 * n_features + 1`` is the minimum, which is faster but less precise.
    seed
        Determines the rows and the permutations.
    """
    import shap

    features, background, predict = _prepare(model, data, log_odds)
    background = shap.sample(background, 100, random_state=seed)
    random = np.random.RandomState(seed)
    options: dict[str, Any] = {}
    if tree:
        output = "probability" if predict.output == "probability" else "raw"
        explainer = shap.TreeExplainer(model, _as_numbers(features, background), model_output=output)
        rank = _use_ranks(explainer)
    else:
        options["silent"] = True
        exact = background.shape[1] <= 10 and max_evals is None
        if not exact:  # SHAP's default does not suffice for 250 features or more
            options["max_evals"] = max_evals or max(500, 2 * background.shape[1] + 1)
        with _global_random_state(random):
            algorithm = "exact" if exact else "permutation"  # as SHAP chooses by default
            explainer = shap.Explainer(predict, background, algorithm=algorithm, seed=seed)

    def attribute(x: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with _global_random_state(random):
            result = explainer(rank(_as_numbers(features, x)) if tree else x, **options)
        n_outputs = np.size(result.values) // x.size
        values = np.reshape(result.values, (*x.shape, n_outputs))
        base = np.broadcast_to(np.reshape(result.base_values, (-1, n_outputs)), (len(x), n_outputs))
        rows = np.arange(len(x))
        if tree and predict.probabilistic and n_outputs == 1:  # only the second of two classes is reported
            values, base = values[:, :, 0], base[:, 0]
            first = column == 0
            other = -base if predict.log_odds else 1 - base
            return np.where(first[:, None], -values, values), np.where(first, other, base)
        return values[rows, :, column], base[rows, column]

    explain = _explainer(features, predict, attribute, predict.output)
    if not tree:
        return explain
    spread = np.ptp(predict(background))

    def checked(X: Any, target: Any = None) -> Explanation:
        explanation = explain(X, target)
        error = np.abs(explanation.reconstruction - explanation.predictions).max()
        if error > max(0.01 * spread, 1e-6 * np.abs(explanation.predictions).max()):  # the second for a single row
            raise ValueError(
                f"TreeSHAP does not explain the {predict.output} of {type(model).__name__}: it misses one by "
                f"{error:.2g}. Use tree=False."
            )
        return explanation

    return checked


def _use_ranks(explainer: Any) -> Callable[[np.ndarray], np.ndarray]:
    """
    Let TreeSHAP send every value to the same side of a threshold as the model does.
    SHAP rounds thresholds to 32 bits, so that a value that is equal to one, or close, can get to the wrong side. This
    is common, because thresholds are often values of the data, or midpoints between them. All numbers are therefore
    replaced by their ranks among the thresholds, which are compared exactly. Returns the function that does so for the
    instances.
    """
    trees = explainer.model
    # The precision to which the model rounds its input. SHAP does not know it for the regressors of XGBoost.
    precision = np.float32 if trees.model_type == "xgboost" else trees.input_dtype
    thresholds, ranks = np.unique(trees.thresholds, return_inverse=True)

    def rank(x: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(x), np.nan, np.searchsorted(thresholds, x.astype(precision)))

    trees.thresholds = ranks.reshape(trees.thresholds.shape).astype(float)
    explainer.data = rank(explainer.data)
    explainer.expected_value = trees.predict(explainer.data).mean(axis=0)
    return rank


def lime_explainer(
    model: Any, data: Any, *, log_odds: bool | None = None, categorical_features: Sequence[Sequence[Any]] = (),
    discretize_continuous: bool = True, seed: int = 0, **options: Any,
) -> Explainer:
    """
    LIME: contributions of the features to the prediction of a linear model that is fitted around the instance.
    A contribution is the coefficient of a feature times its deviation from the average of ``data``, so that it has the
    same meaning as SHAP values and the attributions of T-Explainer. Base value and contributions add up to the
    prediction of the linear model, which can be far from that of the explained model. Numbers must not be missing.

    Parameters
    ----------
    log_odds
        As for :func:`shap_explainer`.
    discretize_continuous
        By default, as in LIME itself, the linear model does not get numbers. It only knows whether they are in the same
        quarter of the data as that of the instance.
    categorical_features
        The columns of each categorical feature, by name or position: those of its one-hot encoding, or a single one
        with a number for each category, e.g. ``[["color_red", "color_blue"], ["store"]]``. LIME then draws their values
        from ``data``, although for each column on its own. By default, it treats them as continuous numbers, and the
        model gets fractions even if ``data`` only has whole numbers. Text and columns with a category type need not be
        listed.
    options
        Passed to ``explain_instance``, e.g. ``num_samples``. All features are used unless ``num_features`` is given.
    """
    from lime.lime_tabular import LimeTabularExplainer

    features, background, predict = _prepare(model, data, log_odds)
    _check_complete(features, background)
    options = {"num_features": len(features.names), **options}
    categorical = [column for group in features.groups(categorical_features) for column in group]
    explainer = LimeTabularExplainer(
        background,
        mode="regression",  # of any output; the mode for classification, which only takes probabilities, does the same
        discretize_continuous=discretize_continuous,
        categorical_features=categorical,
        random_state=seed,
    )

    # To the linear model, a category or a quarter is 1 if it is that of the instance, and 0 if it is another one.
    coded = list(explainer.categorical_features)
    codes = explainer.discretizer.discretize if explainer.discretizer else np.asarray
    background_codes = codes(background)[:, coded]

    def attribute(x: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _check_complete(features, x)
        coefficients, intercepts = np.zeros_like(x), np.zeros(len(x))
        for i, (row, c) in enumerate(zip(x, column, strict=True)):
            result = explainer.explain_instance(row, lambda rows, c=c: predict(rows)[:, c], **options)
            used, weights = zip(*result.local_exp[1], strict=True)  # 1 is the label of any regression
            coefficients[i, list(used)] = weights
            intercepts[i] = result.intercept[1]
        deviations = (x - explainer.scaler.mean_) / explainer.scaler.scale_
        shares = np.array([(background_codes == row).mean(axis=0) for row in codes(x)[:, coded]])  # averages of the 1s
        deviations[:, coded] = 1 - shares
        return coefficients * deviations, intercepts + (coefficients[:, coded] * shares).sum(axis=1)

    return _explainer(features, predict, attribute, predict.output)


def custom_explainer(
    model: Any, data: Any,
    method: Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray], tuple[Any, Any]],
    *, log_odds: bool | None = None,
) -> Explainer:
    """
    A method of your own, for the same output as SHAP and LIME, whose results can be compared with theirs.
    For example, the method known as occlusion tells how much a prediction falls if a feature gets its average value::

        def occlusion(predict, data, x):
            average, values = data.mean(axis=0), np.empty(x.shape)
            for i in range(x.shape[1]):
                without = x.copy()
                without[:, i] = average[i]
                values[:, i] = predict(x) - predict(without)
            return values, predict(average[None])

        explain = custom_explainer(model, X_train, occlusion)

    Parameters
    ----------
    data
        Background data. The method gets all of its rows.
    method
        ``method(predict, data, x)`` returns the attributions for the instances ``x``, one row for each, and the base
        value that they are relative to: one number, or one per instance, and NaN if there is none. ``data`` and ``x``
        are matrices of floats, even if the table has other values: a missing number is NaN, a date is the time since
        the earliest one in microseconds, and every text or other category has a number, which only stands for this
        category. A method must not average such numbers. ``predict`` takes such a matrix and returns one number per
        row. For a classifier, this is the log-odds or the probability of the class to explain. The method is called
        once for every such class, with the instances whose prediction of this class is explained.
    log_odds
        As for :func:`shap_explainer`.
    """
    features, background, predict = _prepare(model, data, log_odds)

    def attribute(x: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values, base_values = np.empty(x.shape), np.empty(len(x))
        for c in np.unique(column).tolist():
            rows = column == c

            def explained(z: np.ndarray, c: int = c) -> np.ndarray:
                return predict(np.asarray(z, dtype=float))[:, c]  # the columns of a data frame could have other names

            result = method(explained, background.copy(), x[rows])
            if not isinstance(result, tuple | list) or len(result) != 2:
                raise TypeError("the method should return two things: the attributions, and the base value or NaN")
            if np.shape(result[0]) != x[rows].shape:
                raise ValueError(f"the method returned attributions of shape {np.shape(result[0])} for {x[rows].shape}")
            if np.shape(result[1]) not in ((), (1,), (rows.sum(),)):
                shape = np.shape(result[1])
                raise ValueError(
                    f"the method returned base values of shape {shape}, not one for all or for each instance"
                )
            values[rows], base_values[rows] = result
        return values, base_values

    return _explainer(features, predict, attribute, predict.output)


def captum_explainer(model: Any, data: Any, method: str = "IntegratedGradients", **options: Any) -> Explainer:
    """
    A gradient-based method from ``captum.attr`` for a scikit-learn ``MLPClassifier`` or ``MLPRegressor``.
    Explains the log-odds of the class (binary classifier), its logit relative to the average of all classes (more than
    two classes), or the prediction (regressor).
    Other explainers can only be compared with such logits if they explain them too::

        def logits(X):
            z = np.log(model.predict_proba(X))
            return z - z.mean(axis=1, keepdims=True)

        explainer = TExplainer(logits, data)

        def t_explainer(X, target):
            return dataclasses.replace(explainer(X, np.searchsorted(model.classes_, target)), output="logit")

    Parameters
    ----------
    data
        Only the names of the features are taken from it. The option ``baselines`` tells what effects are relative to.
    method
        Name of the class in ``captum.attr``, e.g. ``"IntegratedGradients"``, ``"InputXGradient"``, ``"DeepLift"``,
        ``"LRP"`` or ``"Saliency"``.
    options
        Passed to its ``attribute`` method, e.g. ``baselines``, the reference input that methods like
        ``"IntegratedGradients"`` compare with. All zeros by default. With the mean of ``data``, effects are
        relative to the average instance. ``"DeepLiftShap"`` and ``"GradientShap"`` need several rows of ``data``
        instead, and average over them.
    """
    import captum.attr
    import torch

    network = mlp_to_torch(model)
    algorithm = getattr(captum.attr, method)(network)
    if "baselines" in options:
        options["baselines"] = torch.tensor(np.atleast_2d(np.asarray(options["baselines"], dtype=float)))

    def logits(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return network(torch.as_tensor(x)).numpy()

    def attribute(x: np.ndarray, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inputs = torch.tensor(x, requires_grad=True)
        values = algorithm.attribute(inputs, target=torch.tensor(column), **options).detach().numpy()
        if method in ("Saliency", "GuidedBackprop", "Deconvolution"):  # slopes, which do not add up
            return values, np.full(len(x), np.nan)
        if method in ("DeepLiftShap", "GradientShap"):  # these compare with the average over all baselines
            return values, logits(np.asarray(options["baselines"])).mean(axis=0)[column]
        reference = np.broadcast_to(np.asarray(options.get("baselines", 0.0)), x.shape)
        return values, logits(reference.copy())[np.arange(len(x)), column]

    features = Features(data)
    if features.categories or features.dates:
        raise ValueError(
            "a network needs numbers. If it is the last step of a pipeline, explain pipeline[-1] with the data from "
            "pipeline[:-1].transform(...)"
        )
    predict = ModelAdapter(logits)
    predict.classes = getattr(model, "classes_", None)
    output = {"logistic": "log-odds", "softmax": "logit", "identity": "prediction"}[model.out_activation_]
    return _explainer(features, predict, attribute, output)


def mlp_to_torch(model: Any) -> torch.nn.Sequential:
    """
    Convert a fitted ``MLPClassifier`` or ``MLPRegressor`` to a PyTorch network without the final activation.
    It returns the log-odds of each class for a binary classifier, which are opposite numbers, and the prediction for a
    regressor. For more classes, it returns their logits minus the average logit. Unlike the logits themselves, these
    are determined by the probabilities.
    """
    import torch

    if not hasattr(model, "out_activation_"):
        raise TypeError(
            f"{type(model).__name__} is no fitted MLPClassifier or MLPRegressor. If it is a pipeline that ends with "
            "one, explain pipeline[-1] with the data from pipeline[:-1].transform(...)"
        )
    if model.out_activation_ not in ("logistic", "softmax", "identity"):
        raise ValueError(f"cannot convert a network with the output activation {model.out_activation_!r}")
    activation = {
        "identity": torch.nn.Identity,
        "logistic": torch.nn.Sigmoid,
        "tanh": torch.nn.Tanh,
        "relu": torch.nn.ReLU,
    }[model.activation]
    weights, biases = list(model.coefs_), list(model.intercepts_)
    if model.out_activation_ == "logistic" and weights[-1].shape[1] == 1:
        weights[-1] = np.hstack([-weights[-1], weights[-1]])
        biases[-1] = np.concatenate([-biases[-1], biases[-1]])
    elif model.out_activation_ == "softmax":
        weights[-1] = weights[-1] - weights[-1].mean(axis=1, keepdims=True)
        biases[-1] = biases[-1] - biases[-1].mean()
    layers: list[torch.nn.Module] = []
    for weight, bias in zip(weights, biases, strict=True):
        linear = torch.nn.Linear(weight.shape[0], weight.shape[1], dtype=torch.float64)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(weight.T))
            linear.bias.copy_(torch.from_numpy(bias))
        # Captum needs a separate module for every activation: it hooks them to apply its rules.
        layers += [linear, activation()]
    return torch.nn.Sequential(*layers[:-1])


def _prepare(model: Any, data: Any, log_odds: bool | None) -> tuple[Features, np.ndarray, ModelAdapter]:
    features = Features(data)
    background, _ = features.matrix(data)
    predict = ModelAdapter(model, features)
    predict.choose_output(features.without_outliers(background), log_odds)  # as TExplainer does
    return features, background, predict


def _as_numbers(features: Features, x: np.ndarray) -> np.ndarray:
    """Rows for TreeSHAP, which only deals with numbers."""
    try:
        return np.asarray(features.original(x, as_array=True), dtype=float)
    except (TypeError, ValueError):
        names = [features.names[i] for i in (*features.categories, *features.dates)]
        raise ValueError(f"TreeSHAP cannot compare text, categories or dates, as in {names}: use tree=False") from None


def _check_complete(features: Features, x: np.ndarray) -> None:
    """Raise if there are missing numbers, for which LIME cannot draw others."""
    gaps = np.flatnonzero(np.isnan(x).any(axis=0))
    if len(gaps):
        raise ValueError(f"LIME does not accept missing numbers: fill the gaps in {[features.names[i] for i in gaps]}")


def _explainer(
    features: Features, predict: ModelAdapter,
    attribute: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]], output: str,
) -> Explainer:
    """An explainer that gets the attributions and base values of output ``column`` from ``attribute(x, column)``."""

    def explain(X: Any, target: Any = None) -> Explanation:
        x, index = features.matrix(X)
        outputs = predict(x)
        column = predict.explained_column(outputs, target)
        values, base_values = attribute(x, column)
        return Explanation(
            values=values,
            base_values=base_values,
            data=features.readable(x),
            predictions=outputs[np.arange(len(x)), column],
            targets=predict.labels(column),
            index=index,
            feature_names=list(features.names),
            output=output,
            n_outputs=outputs.shape[1],
        )

    return explain


@contextmanager
def _global_random_state(random: np.random.RandomState) -> Iterator[None]:
    """Let code that uses numpy's global random numbers draw from ``random`` instead."""
    state = np.random.get_state()  # noqa: NPY002
    np.random.set_state(random.get_state())  # noqa: NPY002
    try:
        yield
    finally:
        random.set_state(np.random.get_state())  # noqa: NPY002
        np.random.set_state(state)  # noqa: NPY002
