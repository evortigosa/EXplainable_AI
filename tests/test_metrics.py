import re
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, softmax
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from texplainer import TExplainer
from xai_evaluation import metrics
from xai_evaluation.datasets import make_categorical


@pytest.fixture(scope="module")
def X():
    return np.random.default_rng(0).uniform(0.2, 1, size=(200, 2))


WEIGHTS = np.array([3.0, 1.0])


def linear(X):
    return X @ WEIGHTS


def linear_in_two(X):
    return linear(X[:, :2])


def always(*values):
    """An explainer that returns the same attributions for every instance."""
    return lambda X, target: np.tile(np.array(values, dtype=float), (len(X), 1))


def noisy(seed=0):
    random = np.random.default_rng(seed)
    return lambda X, target: random.normal(size=X.shape)


def test_evaluation_does_not_depend_on_t_explainer():
    modules = list(Path(metrics.__file__).parent.glob("*.py"))
    assert len(modules) > 5
    for module in modules:
        assert not re.search(r"^\s*(from|import) texplainer", module.read_text(encoding="utf-8"), re.MULTILINE), module


# Prediction gap


def test_prediction_gaps_of_a_linear_model(X):
    explainers = {"right": always(-3, 1), "wrong": always(1, 3)}
    gaps = metrics.prediction_gap(linear, explainers, X, np.zeros(2)[None])
    large, small = 3 * X[:, 0].mean(), X[:, 1].mean()
    np.testing.assert_allclose(gaps.loc["right"], [large, small])
    np.testing.assert_allclose(gaps.loc["wrong"], [small, large])
    np.testing.assert_allclose(gaps.loc["random ranking"], [(large + small) / 2] * 2, rtol=0.03)


def test_opposite_changes_do_not_cancel(X):
    rows = np.array([[0.0, 0.0], [1.0, 1.0]])
    gaps = metrics.prediction_gap(linear, {"right": always(3, 1)}, X, rows)
    # The first feature moves by x in one direction or by 1 - x in the other.
    assert gaps.loc["right", "pgi"] == pytest.approx(3 / 2)


def test_gap_on_unimportant_features_reveals_what_the_other_misses():
    X = np.ones((10, 3))
    explainers = {"right": always(2, 1, 0), "wrong": always(0, 1, 2)}
    gaps = metrics.prediction_gap(lambda X: X[:, :2].max(axis=1), explainers, X, np.zeros((1, 3)), top_k=1)
    assert (gaps.loc[["right", "wrong"], "pgi"] == 0).all()  # either of the first two features is enough
    assert gaps.loc["right", "pgu"] == 0
    assert gaps.loc["wrong", "pgu"] == 1


def test_top_k(X):
    X = np.hstack([X, X + 1, X + 2])[:, :5]
    model, explainers = lambda X: X @ np.arange(5), {"right": always(*range(5))}

    def gaps(**options):
        return metrics.prediction_gap(model, explainers, X, np.zeros((1, 5)), **options).loc["right"]

    effects = (X * np.arange(5)).mean(axis=0)
    np.testing.assert_allclose(gaps(top_k=1), [effects[4], effects[:4].sum()])
    several = [(effects[4] + effects[2:].sum()) / 2, (effects[:4].sum() + effects[:2].sum()) / 2]
    np.testing.assert_allclose(gaps(top_k=[1, 3]), several)
    np.testing.assert_array_equal(gaps(), gaps(top_k=(1, 2)))  # up to a quarter of the features
    for wrong in (0, 5, [], [1, 7]):
        with pytest.raises(ValueError, match="between 1 and 4"):
            gaps(top_k=wrong)
    eight = np.hstack([X, X[:, :3]])
    default, quarter = (
        metrics.prediction_gap(linear_in_two, {"a": noisy()}, eight, **o) for o in ({}, {"top_k": [1, 2]})
    )
    pd.testing.assert_frame_equal(default, quarter)
    for metric in (metrics.prediction_gap, metrics.faithfulness_correlation):
        with pytest.raises(ValueError, match="needs at least two"):
            metric(lambda X: X[:, 0], {"right": always(1)}, X[:, :1])


def test_equal_attributions_are_ranked_at_random():
    X = np.random.default_rng(1).uniform(0.2, 1, size=(2000, 2))
    gaps = metrics.prediction_gap(lambda X: X[:, 0], {"zero": always(0, 0)}, X, np.zeros((1, 2)))
    np.testing.assert_allclose(gaps.loc["zero"], X[:, 0].mean() / 2, rtol=0.1)


def test_replacements_come_from_the_data(X):
    seen = []

    def model(X):
        seen.append(X)
        return linear(X)

    metrics.prediction_gap(model, {"a": always(3, 1)}, X, X + 10, n_rows=7)
    points = np.concatenate(seen[1:])
    assert len(points) == 2 * 2 * 7 * len(X)  # two gaps of one explainer and of the random ranking
    assert np.isin(points[:, 0], np.concatenate([X[:, 0], X[:, 0] + 10])).all()
    seen.clear()
    metrics.prediction_gap(model, {"a": always(3, 1)}, X)
    assert np.isin(np.concatenate(seen)[:, 0], X[:, 0]).all()


def test_all_rows_replace_equally_often(X):
    seen = []

    def model(X):
        seen.append(X[:, 0])
        return linear(X)

    explainers, data = {"a": always(3, 1)}, X[:8] + 10
    metrics.prediction_gap(model, explainers, X, data, n_rows=7)
    drawn = np.concatenate(seen)
    counts = [(drawn == value).sum() for value in data[:, 0]]
    assert sum(counts) == (drawn > 5).sum()
    np.testing.assert_allclose(counts, np.mean(counts), rtol=0.2)
    # No sample is needed if there are not more rows than n_rows.
    expected, result = (metrics.prediction_gap(linear, explainers, X, data, n_rows=n).loc["a"] for n in (1000, 8))
    pd.testing.assert_series_equal(result, expected)


def test_attributions_to_the_columns_of_a_category_count_together():
    random = np.random.default_rng(0)
    X = np.column_stack([np.eye(3)[random.integers(3, size=300)], random.random((300, 2))])
    options = {"categorical_features": [[0, 1, 2]]}
    cancels = {"a": always(5, -4, -1, 1, 0.5)}
    gaps = metrics.prediction_gap(lambda X: X[:, 3], cancels, X, **options).loc["a"]
    assert gaps["pgi"] > 0.2
    assert gaps["pgu"] == 0
    weights = np.array([1, 4, -2, 3, 1])
    exact = {"exact": lambda rows, target: weights * (rows - X.mean(axis=0))}
    result = metrics.faithfulness_correlation(lambda X: X @ weights, exact, X, n_rows=1000, **options)
    assert result.loc["exact", "correlation"] == pytest.approx(1)


def test_categories_are_replaced_as_a_whole():
    X, y = make_categorical(50, n_categories=3, random_state=0)
    categories = list(X.columns[:3])
    classifier = LogisticRegression().fit(X, y)
    seen = []

    class Model:
        classes_ = classifier.classes_

        def predict_proba(self, rows):
            seen.append(rows[categories].sum(axis=1))
            return classifier.predict_proba(rows)

    explainers = {"t": TExplainer(classifier, X, categorical_features=[categories])}
    for metric in (metrics.prediction_gap, metrics.faithfulness_correlation):
        metric(Model(), explainers, X.iloc[::5], X, categorical_features=[categories])
        assert (pd.concat(seen) == 1).all()
        seen.clear()
    metrics.prediction_gap(Model(), explainers, X.iloc[::5], X)
    assert (pd.concat(seen) != 1).any()


# Faithfulness correlation


def test_faithfulness_correlation_sees_signs_and_sizes():
    random = np.random.default_rng(0)
    X, data, weights = random.random((200, 6)), random.random((20, 6)), np.array([3, -2, 1, 0.5, 0, 0])
    explainers = {
        "exact": lambda X, target: weights * (X - data.mean(axis=0)),
        "reversed": lambda X, target: -7 * weights * (X - data.mean(axis=0)),
        "signs only": lambda X, target: np.sign(weights * (X - data.mean(axis=0))),
        "zero": always(*np.zeros(6)),
        "random": noisy(),
    }
    result = metrics.faithfulness_correlation(lambda X: X @ weights, explainers, X, data)["correlation"]
    assert result["exact"] == pytest.approx(1)
    assert result["reversed"] == pytest.approx(-1)
    assert 0.5 < result["signs only"] < 0.95
    assert result["zero"] == 0
    assert abs(result["random"]) < 0.1


def test_every_explainer_is_evaluated_on_the_output_that_it_explains(split):
    X_train, X_test, y_train = split
    model = LogisticRegression().fit(X_train, y_train)
    data = X_train.iloc[:20]
    explainers = {"log-odds": TExplainer(model, data), "probability": TExplainer(model, data, log_odds=False)}
    with pytest.warns(UserWarning, match="cannot be compared"):
        result = metrics.faithfulness_correlation(model, explainers, X_test, data)["correlation"]
    assert result["log-odds"] == pytest.approx(1)
    assert 0.5 < result["probability"] < 0.99
    with pytest.warns(UserWarning, match="cannot be compared"):
        result = metrics.local_accuracy(model, explainers, X_test)
    np.testing.assert_allclose(result["error"], 0, atol=1e-9)


def test_instances_without_any_effect_do_not_count(X):
    def model(X):  # constant for most instances and all replacements
        return np.where(X[:, 0] > 2, linear(X), 0)

    rows = np.vstack([X[:10], X[:5] + 2])
    result = metrics.faithfulness_correlation(model, {"a": always(3, 1)}, rows, X, per_instance=True)["a"]
    np.testing.assert_array_equal(result["correlation"].isna(), [True] * 10 + [False] * 5)


@pytest.mark.parametrize("size", [None, 1, 5])
def test_so_many_features_are_replaced_at_once(X, size):
    X, seen = np.hstack([X, X + 1, X + 2]), []
    metrics.faithfulness_correlation(
        lambda X: seen.append(X) or X[:, 0], {"a": lambda X, target: X}, X[:1], X, subset_size=size
    )
    replaced = [(points != X[0]).sum(axis=1).max() for points in seen[-1].reshape(50, -1, 6)]
    assert set(replaced) == {size or 3}


def test_subset_size(X):
    X = np.hstack([X, X + 1, X + 2])
    model, explainers = lambda X: X[:, 0] * X[:, 1] + X[:, 2], {"a": lambda X, target: X * [1, 1, 1, 0, 0, 0]}
    default, half = (metrics.faithfulness_correlation(model, explainers, X, **o) for o in ({}, {"subset_size": 3}))
    pd.testing.assert_frame_equal(default, half)
    for size in (0, 6):
        with pytest.raises(ValueError, match="between 1 and 5"):
            metrics.faithfulness_correlation(model, explainers, X, subset_size=size)


# Local accuracy


@pytest.mark.parametrize("unit", [0.01, 1, 1000])
def test_local_accuracy(X, unit):
    def model(X):
        return unit * linear(X)

    def explain(shift, scale):
        def explain(X, target):
            exact = TExplainer(model, X)(X)
            return replace(exact, values=scale * exact.values, base_values=exact.base_values + shift * unit)

        return explain

    explainers = {"exact": TExplainer(model, X), "average": explain(0, 0), "shifted": explain(0.1, 1)}
    result = metrics.local_accuracy(model, explainers, X)
    np.testing.assert_allclose(result.loc["exact"], [0, 1], atol=1e-9)
    assert result.loc["average", "error"] == pytest.approx(1)
    spread = np.abs(linear(X) - linear(X).mean()).mean()
    assert result.loc["shifted", "error"] == pytest.approx(0.1 / spread)
    for tolerance, share in ((0.05, 0), (0.1 / spread - 1e-6, 0), (0.1 / spread + 1e-6, 1)):
        assert metrics.local_accuracy(model, explainers, X, tolerance=tolerance).loc["shifted", "lap"] == share


def test_error_is_relative_to_the_average_output_for_the_same_class(X):
    def model(X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])  # most instances get the second class

    average = TExplainer(model, X)
    explainers = {"average": lambda X, target: replace(average(X, target), values=0 * X)}
    result = metrics.local_accuracy(model, explainers, X)
    assert result.loc["average", "error"] == pytest.approx(1)
    exact = {"exact": lambda X, target: replace(average(X, target), values=0 * X, base_values=model(X).max(axis=1))}
    assert metrics.local_accuracy(model, exact, X, tolerance=0).loc["exact"].tolist() == [0, 1]


def test_local_accuracy_uses_the_model_and_not_the_claims_of_the_explainer(X):
    honest = TExplainer(linear, X)(X)
    claims = replace(honest, values=0 * X, predictions=honest.base_values)
    with pytest.warns(UserWarning, match="claims explains another class, model or output"):
        result = metrics.local_accuracy(linear, {"claims": lambda X, target: claims}, X)
    assert result.loc["claims", "error"] == pytest.approx(1)


def test_local_accuracy_needs_additive_explanations(X):
    slopes = {"slopes": TExplainer(linear, X, attribution="gradient")}
    assert metrics.local_accuracy(linear, slopes, X).isna().all(axis=None)
    with pytest.raises(TypeError, match="base values"):
        metrics.local_accuracy(linear, {"array": always(3, 1)}, X)
    with pytest.raises(ValueError, match="different predictions"):
        metrics.local_accuracy(lambda X: 0 * X[:, 0], {"t": TExplainer(lambda X: 0 * X[:, 0], X)}, X)


# Stability


@pytest.mark.filterwarnings("error")
def test_stability_of_known_explanations(X):
    low, scale = X.min(axis=0), (np.quantile(X, 0.95, axis=0) - np.quantile(X, 0.05, axis=0)) / 0.9
    explainers = {
        "constant": always(1, 2),
        "zero": always(0, 0),
        "position": lambda X, target: (X - low) / scale,
        "output": lambda X, target: np.column_stack([linear(X), 0 * X[:, 0]]),
        "random": noisy(),
    }
    result = metrics.stability(linear, explainers, X)
    assert (result.loc[["constant", "zero"]] == 0).all(axis=None)
    assert (result.loc[["position", "output"], "res"] == 0).all()
    # The noise has a standard deviation of 0.01 in two dimensions, so its average length is 0.01 * sqrt(pi / 2).
    lengths = np.linalg.norm((X - low) / scale, axis=1)
    assert result.loc["position", "sensitivity"] == pytest.approx(np.mean(0.01253 / lengths), rel=0.05)
    assert result.loc["position", "ris"] == pytest.approx(1, rel=0.02)
    assert result.loc["output", "ros"] == pytest.approx(np.median(linear(X).std() / linear(X)), rel=0.02)
    # Random explanations change just as much if the instance stays the same.
    assert result.loc["random", "res"] == pytest.approx(result.loc["random", "sensitivity"], rel=0.1)


def test_changes_are_relative_to_the_longer_explanation(X):
    length = iter([1, 3, 1])  # of the explanations for the instances, the same again, and with noise
    explainers = {"growing": lambda X, target: np.full(X.shape, next(length))}
    result = metrics.stability(linear, explainers, X, n_samples=1).loc["growing"]
    assert (result["sensitivity"], result["res"]) == pytest.approx((0, 2 / 3))


def test_ros_uses_log_odds():
    X = np.random.default_rng(0).normal(3, 1, size=(200, 2))  # rather certain predictions

    def model(X, slope):
        return np.column_stack([expit(-slope * X[:, 0]), expit(slope * X[:, 0])])

    class Model:
        classes_ = np.array([0, 1])

        def __init__(self, slope):
            self.predict_proba = lambda X: model(X, slope)

    explain = {"input": lambda X, target: X * [1, 0]}
    gentle, steep = (metrics.stability(Model(slope), explain, X).loc["input", "ros"] for slope in (1, 10))
    assert gentle == pytest.approx(np.median(1 / X[:, 0]), rel=0.02)  # change of the input relative to its length
    assert gentle == pytest.approx(10 * steep, rel=1e-3)


def test_unit_of_ros_does_not_depend_on_the_instances():
    class Model:
        def predict_proba(self, X):  # exactly 0 for some
            p = np.clip(X[:, 0], 0, 1)
            return np.column_stack([1 - p, p])

    data = np.random.default_rng(0).uniform(-0.1, 1.1, size=(300, 2))
    inside = data[(data[:, 0] > 0.1) & (data[:, 0] < 0.4)]
    explain = {"input": lambda X, target: np.asarray(X) * [1, 0]}
    few, more = (metrics.stability(Model(), explain, X, data).loc["input", "ros"] for X in (inside, [*inside, [0, 0]]))
    assert few == pytest.approx(np.median(1 / inside[:, 0]), rel=0.05)  # in probabilities
    assert more == pytest.approx(few, rel=0.05)


def test_ros_uses_probabilities_for_models_that_count_votes(X):
    model = DecisionTreeClassifier(max_depth=1).fit(X, X[:, 0] + np.random.default_rng(0).normal(size=len(X)) > 0.5)
    assert (model.predict_proba(X) > 0).all()
    evaluation = metrics._Evaluation(model, {}, X[:5], X)
    np.testing.assert_allclose(evaluation.informative_outputs(X), model.predict_proba(X)[:, 1:])


def test_ros_uses_all_classes(X):
    class Model:
        def __init__(self, order):
            self.order = order

        def predict_proba(self, X):
            return softmax(np.column_stack([linear(X), 5 * X[:, 1], 0 * X[:, 0]]), axis=1)[:, self.order]

    explain = {"input": lambda X, target: X}
    orders = ([0, 1, 2], [2, 0, 1], [1, 2, 0])
    results = [metrics.stability(Model(order), explain, X).loc["input", "ros"] for order in orders]
    np.testing.assert_allclose(results, results[0])


def test_stability_does_not_depend_on_units(X):
    explainers = {"noisy": lambda X, target: X * [1, 1e-9] + 1e-3 * noisy()(X, target)}
    expected = metrics.stability(linear, explainers, X)
    larger = {"noisy": lambda X, target: 1e6 * explainers["noisy"](X, target)}
    pd.testing.assert_frame_equal(metrics.stability(linear, larger, X), expected)
    unit, shift = np.array([1e3, 0.01]), np.array([-7, 5])
    encoded = {"noisy": lambda X, target: explainers["noisy"]((X - shift) / unit, target)}
    result = metrics.stability(lambda X: 9 * linear((X - shift) / unit), encoded, X * unit + shift)
    pd.testing.assert_frame_equal(result, expected, rtol=1e-6)


def test_worst_changes():
    X = np.random.default_rng(0).random((100, 2))
    tree = DecisionTreeRegressor(max_leaf_nodes=20, random_state=0).fit(X, X[:, 0])
    explainers = {"input": lambda X, target: X, "constant": always(1, 2)}
    average = metrics.stability(tree, explainers, X, per_instance=True)
    assert (average["constant"] == 0).all(axis=None)
    average = average["input"]
    worst = metrics.stability(tree, explainers, X, aggregate="max", per_instance=True)["input"]
    assert (worst["sensitivity"] > average["sensitivity"]).all()
    assert (worst["ris"] >= average["ris"]).all()
    # Some explanations change although the output of the tree does not.
    assert np.isinf(average["ros"]).any()
    np.testing.assert_array_equal(worst["ros"].isna(), np.isinf(average["ros"]))
    with pytest.raises(ValueError, match="unknown aggregate"):
        metrics.stability(tree, explainers, X, aggregate="median")


def test_stability_compares_within_the_predicted_class():
    X = np.column_stack([np.full(50, 0.5001), np.linspace(0, 1, 50)])

    def classifier(X):
        p = (X[:, 0] > 0.5).astype(float)
        return np.column_stack([1 - p, p])

    explainers = {
        "side": lambda X, target: np.where(X[:, :1] > 0.5, [1, 0], [0, 1]),
        "target": lambda X, target: np.outer(2 * target - 1, [1, 2]),
    }
    data = np.random.default_rng(0).random((100, 2))
    result = metrics.stability(classifier, explainers, np.vstack([X, X - [0.2, 0]]), data)
    assert (result["sensitivity"] == 0).all()
    with pytest.warns(UserWarning, match="left out") as warned:
        each = metrics.stability(classifier, explainers, X, data, n_samples=2, per_instance=True)["side"]
    assert f"left out {each['sensitivity'].isna().sum()} of 50 instances" in str(warned[0].message)
    with pytest.raises(ValueError, match="reduce noise"):
        metrics.stability(lambda rows: np.eye(2)[np.isin(rows[:, 1], X[:, 1]).astype(int)], explainers, X, data)


def test_an_outlier_does_not_change_the_unit_of_output_stability(X):
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return softmax(np.outer(X[:, 0] - 0.5, [-20, 20]), axis=1)  # exactly 0 only for the outlier

    explain = {"input": lambda X, target: X}
    with_outlier = np.vstack([X, [1000, 0.5]])
    expected, result = (metrics.stability(Model(), explain, X, data).loc["input", "ros"] for data in (X, with_outlier))
    assert result == pytest.approx(expected, rel=0.05)


def test_what_the_noise_changes(X):
    seen = []
    explainers = {"a": lambda X, target: seen.append(X) or X}
    binary = np.column_stack([X, np.arange(len(X)) % 2])
    metrics.stability(lambda X: X.sum(axis=1), explainers, binary, noise=[0.01, 0, 0.01])
    original, changed = seen[0], seen[-1].reshape(len(X), -1, 3)
    assert (changed[:, :, 0] != original[:, None, 0]).all()
    assert (changed[:, :, 1:] == original[:, None, 1:]).all()
    seen.clear()
    large = X * [1000, 1]
    metrics.stability(lambda X: X.sum(axis=1), explainers, large)
    deviations = (seen[-1].reshape(len(X), -1, 2) - large[:, None]).std(axis=(0, 1))
    np.testing.assert_allclose(deviations / large.std(axis=0), 0.01 * np.sqrt(12), rtol=0.1)  # uniform data
    long_tail = np.random.default_rng(0).exponential(size=(2000, 1))
    metrics.stability(lambda X: X[:, 0], explainers, long_tail)
    spread = np.ptp(np.quantile(long_tail, [0.05, 0.95])) / 0.9  # half of the range
    assert (seen[-1].reshape(2000, -1) - long_tail).std() == pytest.approx(0.01 * spread, rel=0.02)
    for noise, message in ((0, "no feature is changed"), ([0.1, -0.1], "negative"), ([0.1, np.nan], "negative")):
        with pytest.raises(ValueError, match=message):
            metrics.stability(linear, explainers, X, noise=noise)


def test_noise_leaves_whole_numbers_whole_and_categories_alone():
    random = np.random.default_rng(0)
    whole = {"age": random.integers(20, 90, 300), "rooms": random.integers(1, 6, 300), "store": random.permutation(300)}
    data, seen = pd.DataFrame({**whole, "size": random.random(300)}), []

    def model(X):
        return X["age"] + X["size"]

    explainers = {"a": lambda X, target: seen.append(X) or X}
    metrics.stability(model, explainers, data, categorical_features=[["store"]])
    assert list(seen[-1].dtypes) == list(data.dtypes)
    share_changed = (seen[-1].to_numpy() != np.repeat(data.to_numpy(), 10, axis=0)).mean(axis=0)
    # The deviations are 0.7 and 0.045. A number moves with the probability |noise|, or always if that is more than 1.
    np.testing.assert_allclose(share_changed, [0.51, 0.036, 0, 1], atol=0.02)
    metrics.stability(model, explainers, data)
    assert (seen[-1]["store"].to_numpy() != np.repeat(whole["store"], 10)).mean() > 0.8
    with pytest.raises(ValueError, match="too small for whole numbers"):
        metrics.stability(model, explainers, data[["age", "size"]], noise=[1e-9, 0])


def test_stability_of_whole_numbers():
    random = np.random.default_rng(0)

    def model(X):
        return np.asarray(X, dtype=float).sum(axis=1)

    explainers = {
        "input": lambda X, target: X,
        "pseudorandom": lambda X, target: np.cos(1e5 * np.asarray(X, dtype=float).cumsum(axis=1)),
    }
    large = pd.DataFrame(random.integers(0, 1000, (200, 3)))
    expected = metrics.stability(model, explainers, large.astype(float))
    np.testing.assert_allclose(metrics.stability(model, explainers, large), expected, rtol=0.05)

    small = pd.DataFrame(random.integers(1, 6, (200, 3)))  # noise of 1 % moves such numbers in 4 % of the cases
    with pytest.warns(UserWarning, match="or, rounded to whole numbers, nothing"):
        result = metrics.stability(model, explainers, small, per_instance=True)
    unchanged = result["input", "ris"].isna()
    assert 0.2 < unchanged.mean() < 0.4  # 0.96 ** 30
    assert result[unchanged].drop(columns="res", level=1).isna().all(axis=None)
    assert result[~unchanged]["input", "ris"].between(0.2, 1).all()
    assert result["pseudorandom", "sensitivity"].mean() > 1


# Consistency


def test_consistency(X):
    explainers = {
        "constant": always(1, 2),
        "zero": always(0, 0),
        "random": noisy(),
        "sides": lambda X, target: np.where(X[:, :1] > 0.6, 1.0, -1.0) * [1, 1],
    }
    result = metrics.consistency(linear, explainers, X)
    np.testing.assert_allclose(result.loc[["constant", "zero"]], [[1, 0], [1, 0]], atol=1e-9)
    assert result.loc["random"].abs().max() < 0.1
    assert 0.8 < result.loc["sides", "excess"] < 1.1  # two halves with opposite explanations


@pytest.mark.parametrize("n_neighbors", [1, 5, 12])
def test_consistency_by_definition(n_neighbors):
    x = np.random.default_rng(0).random(40)
    signs = np.where(np.sin(20 * x) > 0, 1.0, -1.0)
    neighbors, others = [], []
    for i in range(40):
        same = signs[i] * signs[np.argsort(np.abs(x - x[i]))[1:]]  # from the nearest to the farthest one
        neighbors.append(same[:n_neighbors].mean())
        others.append(same[n_neighbors:].mean())
    explainers = {"signs": lambda X, target: signs[:, None]}
    result = metrics.consistency(lambda X: X[:, 0], explainers, x[:, None], n_neighbors=n_neighbors)
    expected = [np.mean(neighbors), np.mean(neighbors) - np.mean(others)]
    np.testing.assert_allclose(result.loc["signs", ["cai", "excess"]], expected)


def test_consistency_does_not_depend_on_units(X):
    fixed = {"fixed": lambda rows, target: noisy()(X, target) + X}
    expected = metrics.consistency(linear, fixed, X)
    pd.testing.assert_frame_equal(metrics.consistency(lambda X: X[:, 0], fixed, X * [1000, 0.1] - 7), expected)


def test_consistency_ignores_outliers(X):
    fixed = {"fixed": lambda rows, target: X - 0.6}
    spoiled = X.copy()
    spoiled[:2, 0] = 1000
    expected, result = (metrics.consistency(linear, fixed, rows).loc["fixed"] for rows in (X, spoiled))
    assert expected["excess"] > 0.8
    np.testing.assert_allclose(result, expected, atol=0.02)


def test_instances_with_outliers_have_neighbors_too(X):
    X = X.copy()
    X[:10, 1] = 1e6 * np.random.default_rng(0).permutation(10)  # which says nothing about the first feature
    explainers = {"sides": lambda X, target: np.where(X[:, :1] > 0.6, 1.0, -1.0) * [1, 1]}
    result = metrics.consistency(linear, explainers, X, per_instance=True)["sides"][:10]
    assert result["cai"].mean() > 0.9


def test_neighbors_do_not_depend_on_how_categories_are_numbered(X):
    category = np.random.default_rng(0).integers(6, size=len(X))
    one_hot = np.column_stack([X, np.eye(6)[category]])
    numbers = [np.column_stack([X, np.array(n)[category]]) for n in ([0, 1, 2, 3, 4, 5], [30, 0, 7, 3, 999, 5])]
    effects = np.column_stack([X - 0.6, category == 3])

    def explain(rows, target):
        return np.column_stack([effects, np.zeros((len(X), rows.shape[1] - 3))])

    expected = metrics.consistency(linear_in_two, {"a": explain}, one_hot, categorical_features=[range(2, 8)])
    for rows in numbers:
        result = metrics.consistency(linear_in_two, {"a": explain}, rows, categorical_features=[[2]])
        pd.testing.assert_frame_equal(result, expected)
        assert metrics.consistency(linear_in_two, {"a": explain}, rows).loc["a", "excess"] < expected.loc["a", "excess"]


def test_all_other_categories_are_equally_far():
    X = np.array([[0.5, 5], [0.51, 1000], [0.52, 1000], [0.9, 6], [0.1, 6]])  # 6 is no more similar to 5 than 1000 is
    explainers = {"a": lambda X, target: np.array([[1.0, 0]] * 3 + [[-1.0, 0]] * 2)}
    options = {"n_neighbors": 2, "per_instance": True}
    result = metrics.consistency(lambda X: X[:, 0], explainers, X, categorical_features=[[1]], **options)
    assert result.loc[0, ("a", "cai")] == 1


def test_excess_compares_neighbors_with_others(X):
    explainers = {"a": lambda X, target: X - 0.6}
    few = metrics.consistency(linear, explainers, X[:6], per_instance=True)["a"]  # everyone is a neighbor
    assert few["cai"].notna().all()
    assert few["excess"].isna().all()


def test_consistency_compares_within_a_class():
    X = np.arange(12.0)[:, None]

    def classifier(X):  # one instance of class 1, and no other instance of class 2
        c = np.where(X[:, 0] < 9, 0, np.where(X[:, 0] < 11, 1, 2))
        return np.eye(3)[c]

    explainers = {"class": lambda X, target: np.where(np.asarray(target)[:, None] == 1, -1.0, 1.0)}
    result = metrics.consistency(classifier, explainers, X, per_instance=True)["class"]
    np.testing.assert_allclose(result["cai"], [1.0] * 11 + [np.nan])
    with pytest.raises(ValueError, match="at least two instances"):
        metrics.consistency(classifier, explainers, X[:1])


# Agreement


def test_distance_is_relative_to_the_reference(X):
    explainers = {"same": always(3, -1), "zeros": always(0, 0), "half": always(1.5, -0.5), "opposite": always(-3, 1)}
    result = metrics.agreement(linear, explainers, X, always(3, -1))
    np.testing.assert_allclose(result["distance"], [0, 1, 0.5, 2])
    twice = metrics.agreement(linear, explainers, X, always(6, -2))
    np.testing.assert_allclose(twice["distance"], [0.5, 1, 0.75, 1.5])
    with pytest.raises(TypeError, match="reference must be an explainer"):
        metrics.agreement(linear, explainers, X, X)


def test_distance_by_definition(X):
    values, reference = np.random.default_rng(0).normal(size=(2, *X.shape))
    values[3], reference[3:5] = 0, 0  # nothing is attributed to any feature by both, or only by the reference
    arrays = {"a": lambda X, target: values}
    each = metrics.agreement(linear, arrays, X, lambda X, target: reference, per_instance=True)["a", "distance"]
    expected = [sum(abs(v - r)) / sum(abs(r)) for v, r in zip(values[5:], reference[5:], strict=True)]
    np.testing.assert_allclose(each[5:], expected)
    assert each[3:5].tolist() == [0, np.inf]
    result = metrics.agreement(linear, arrays, X, lambda X, target: reference)
    assert result.loc["a", "distance"] == pytest.approx(np.median(each))


def test_columns_of_a_category_agree_if_their_sums_do():
    X = np.column_stack([np.eye(3)[np.arange(30) % 3], np.arange(30)])
    explainers, reference = {"a": always(5, -4, -1, 2)}, always(-1, 0, 1, 1)
    model, categories = lambda X: X[:, 3], {"categorical_features": [[0, 1, 2]]}
    assert metrics.agreement(model, explainers, X, reference).loc["a", "distance"] == 13 / 3
    assert metrics.agreement(model, explainers, X, reference, **categories).loc["a", "distance"] == 1


def test_explanations_of_two_models_can_be_compared(X):
    def before(X):
        return X @ [3.0, 2.0]

    with pytest.warns(UserWarning, match="^the reference explains another class, model or output") as record:
        result = metrics.agreement(linear, {"now": TExplainer(linear, X)}, X, TExplainer(before, X))
    assert [warning.filename for warning in record] == [__file__]
    position = np.abs(X - X.mean(axis=0))
    assert result.loc["now", "distance"] == pytest.approx(np.median(position[:, 1] / (position @ [3, 2])))


# All metrics


def agreement(model, explainers, X, **options):
    """Agreement with the first explainer."""
    reference = next(iter(explainers.values())) if isinstance(explainers, dict) else explainers
    return metrics.agreement(model, explainers, X, reference, **options)


ALL = (
    metrics.prediction_gap,
    metrics.faithfulness_correlation,
    metrics.local_accuracy,
    metrics.stability,
    metrics.consistency,
    agreement,
)


@pytest.mark.parametrize("metric", ALL)
def test_data_frames(split, mlp, metric):
    X_train, X_test, _ = split
    seen = []

    def probe(X, target):
        seen.append((X, target))
        return TExplainer(mlp, X_train)(X, target)

    explainers = {"t": TExplainer(mlp, X_train), "probe": probe}
    result = metric(mlp, explainers, X_test)
    assert list(result.index[:2]) == ["t", "probe"]
    assert all(list(rows.columns) == list(X_test.columns) for rows, _ in seen)
    assert all(np.isin(target, mlp.classes_).all() for _, target in seen)

    each = metric(mlp, explainers, X_test, per_instance=True)
    assert list(each.index) == list(X_test.index)
    repeated = X_test.set_axis([0] * len(X_test))
    pd.testing.assert_series_equal(metric(mlp, explainers, repeated).loc["t"], result.loc["t"])
    for measure in result.columns:
        summary = "median" if measure in ("ris", "ros", "distance") else "mean"
        assert each["t", measure].agg(summary) == pytest.approx(result.loc["t", measure])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("metric", ALL)
def test_models_that_only_know_whole_numbers(metric):
    """If a model turns the numbers of the stores into texts, it knows "20", but neither "20.0" nor "20.1"."""
    random = np.random.default_rng(0)
    data = pd.DataFrame({"size": random.random(200), "store": 10 * random.integers(0, 9, 200), "open": True})
    data.loc[::3, "open"] = False
    effects = {str(10 * k): effect for k, effect in enumerate(random.normal(size=9))}

    def model(X):
        return X["store"].astype(str).map(effects) * (1 + X["size"]) + X["open"].astype(str).map(
            {"True": 2, "False": 0}
        )

    def call_the_model(X, target):
        return X.assign(store=model(X), open=0.0)

    explainers = {"t": TExplainer(model, data, categorical_features=[["store"]])}
    if metric is not metrics.local_accuracy:  # which has no categorical features and needs base values
        metric = partial(metric, categorical_features=[["store"]])
        explainers["other"] = call_the_model
    assert np.isfinite(metric(model, explainers, data[:50])).all(axis=None)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("metric", ALL)
def test_constant_features_do_no_harm(X, metric):
    def model(X):
        return X[:, 0] * X[:, 1]

    X = np.column_stack([X, np.ones(len(X))])
    assert np.isfinite(metric(model, {"a": TExplainer(model, X)}, X).loc["a"]).all()


@pytest.mark.parametrize("metric", ALL)
def test_explanations_are_matched_by_name(split, mlp, metric):
    X_train, X_test, _ = split

    def model(rows):  # accepts the columns in any order
        return mlp.predict_proba(rows[list(X_train.columns)])

    explain, other_order = TExplainer(model, X_train), TExplainer(model, X_train.iloc[:, ::-1])
    expected = metric(model, {"t": explain}, X_test).loc["t"]
    pd.testing.assert_series_equal(metric(model, {"t": other_order}, X_test).loc["t"], expected)
    if metric is not metrics.local_accuracy:
        table = {"t": lambda X, target: other_order(X, target).to_frame()}
        pd.testing.assert_series_equal(metric(model, table, X_test).loc["t"], expected)


def test_the_model_gets_batches_of_limited_size(X):
    sizes = []
    metrics.prediction_gap(lambda X: sizes.append(len(X)) or linear(X), {"a": always(3, 1)}, X, n_rows=100)
    assert sum(sizes) > 50_000
    assert max(sizes) == 10_000


@pytest.mark.parametrize("metric", [metrics.prediction_gap, metrics.faithfulness_correlation, metrics.stability])
def test_the_seed_determines_the_result(X, metric):
    X = np.hstack([X, X**2])
    model, explainers = lambda X: X[:, 0] * X[:, 1] + X[:, 2], {"a": lambda X, target: X * [1, 1, 1, 0]}
    first, again, other = (metric(model, explainers, X, seed=seed) for seed in (0, 0, 1))
    pd.testing.assert_frame_equal(first, again)
    assert not np.allclose(first, other, rtol=1e-6)
    np.testing.assert_allclose(first, other, rtol=0.2)


@pytest.mark.parametrize("metric", ALL)
def test_different_outputs_are_reported(split, mlp, metric):
    X_train, X_test, _ = split
    log_odds, probabilities = TExplainer(mlp, X_train), TExplainer(mlp, X_train, log_odds=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metric(mlp, {"a": log_odds, "b": log_odds}, X_test)
        metric(mlp, {"a": probabilities}, X_test)
    with pytest.warns(UserWarning, match="different outputs, log-odds and probability, cannot be compared: set log_"):
        metric(mlp, {"a": log_odds, "b": probabilities}, X_test)
    if metric is not metrics.local_accuracy:  # which does not accept arrays
        with pytest.warns(UserWarning, match="An array counts as an explanation of what the model returns"):
            metric(mlp, {"a": log_odds, "b": lambda X, target: log_odds(X, target).values}, X_test)


def test_arrays_explain_what_the_model_returns(split, mlp):
    X_train, X_test, _ = split
    log_odds, probabilities = TExplainer(mlp, X_train), TExplainer(mlp, X_train, log_odds=False)
    array = {"array": lambda X, target: probabilities(X, target).values}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = metrics.faithfulness_correlation(mlp, {"explanation": probabilities, **array}, X_test)
    assert result.loc["array", "correlation"] == result.loc["explanation", "correlation"]
    with pytest.warns(UserWarning, match="cannot be compared"):
        metrics.faithfulness_correlation(mlp, {"explanation": log_odds, **array}, X_test)


def test_arrays_can_be_declared_as_explanations_of_log_odds(split, mlp):
    X_train, X_test, _ = split
    explainer = TExplainer(mlp, X_train)

    def mine(X, target):
        array = explainer(X, target).values
        return replace(explainer(X, target), values=array)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for metric in ALL:
            result = metric(mlp, {"mine": mine, "T-Explainer": explainer}, X_test)
            pd.testing.assert_series_equal(result.loc["mine"], result.loc["T-Explainer"], check_names=False)


@pytest.mark.parametrize("convert", [np.asarray, pd.DataFrame])
def test_explainers_may_change_their_input(X, convert):
    def rude(X, target):
        X -= 1
        target += 1
        return X + target[0] + 1

    def polite(X, target):
        return X + target[0] + 1

    data = convert(X.copy())
    result = metrics.stability(lambda X: np.asarray(X) @ WEIGHTS, {"rude": rude, "polite": polite}, data)
    np.testing.assert_allclose(result.loc["rude"], result.loc["polite"])
    np.testing.assert_array_equal(data, X)


@pytest.mark.parametrize("metric", ALL)
def test_explainers_need_names(X, metric):
    with pytest.raises(TypeError, match="explainers must be a dictionary"):
        metric(linear, TExplainer(linear, X), X)


@pytest.mark.parametrize("metric", [m for m in ALL if m not in (metrics.local_accuracy, agreement)])
def test_invalid_explanations_are_reported(X, metric):
    with pytest.raises(ValueError, match=r"narrow should return attributions of shape \(200, 2\)"):
        metric(linear, {"narrow": lambda X, target: X[:, :1]}, X)
    with pytest.raises(TypeError, match="uneven should return an array of numbers, .* returned <class 'list'>"):
        metric(linear, {"uneven": lambda X, target: [[1, 2], [3]]}, X)
    with pytest.raises(ValueError, match="holes returned attributions that are missing or infinite"):
        metric(linear, {"holes": lambda X, target: np.where(X > 0.9, np.nan, X)}, X)
    with pytest.raises(ValueError, match="typo explains an unknown output 'log_odds'"):
        metric(linear, {"typo": lambda X, target: replace(TExplainer(linear, X)(X), output="log_odds")}, X)


@pytest.mark.filterwarnings("ignore:the reference explains another class")
@pytest.mark.parametrize("metric", ALL)
def test_explanations_of_something_else_are_reported(split, mlp, metric):
    X_train, X_test, _ = split
    explainer, other = TExplainer(mlp, X_train), LogisticRegression().fit(X_train, mlp.predict(X_train))
    wrong = {
        "class": lambda X, target: explainer(X, target=mlp.classes_[1]),
        "model": TExplainer(other, X_train),
        "output": lambda X, target: replace(explainer(X, target), output="probability"),
        "similar model": lambda X, target: replace(explainer(X, target), predictions=similar(X, target)),
    }

    def similar(X, target):  # off by 2 % of the range
        predictions = explainer(X, target).predictions
        return predictions + 0.02 * np.ptp(predictions)

    for name, explain in wrong.items():
        with pytest.warns(UserWarning, match=f"{name} explains another class, model or output") as record:
            metric(mlp, {name: explain}, X_test)
        assert all(warning.filename == __file__ for warning in record)


def test_rounding_is_not_reported_as_something_else(X):
    """The explainer sees tiny probabilities in its data, the metrics only 0. They replace a 0 by different values."""

    class Model:
        def predict_proba(self, X):
            return softmax(np.outer(4000 * (X[:, 0] - 0.5), [-1, 1]), axis=1)

    rows = np.repeat([[0.0], [0.49999], [0.5001], [1.0]], X.shape[1], axis=1)
    p = Model().predict_proba(X)
    assert p[p > 0].min() < 1e-30 and set((Model().predict_proba(rows) > 1e-9).sum(axis=1)) == {1, 2}
    with pytest.warns(UserWarning, match="exactly 0 or 1"):
        explanation = TExplainer(Model(), X)(rows)
    explanation = replace(explanation, predictions=explanation.predictions.astype(np.float32))  # as of another library
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics.local_accuracy(Model(), {"t": lambda rows, target: explanation}, rows)


def test_log_odds_of_32_bit_models(split, mlp):
    """The metrics and the explainers replace probabilities of 0, the result of rounding, in the same way."""
    X_train, X_test, _ = split

    class Model:
        classes_ = mlp.classes_

        def predict_proba(self, X):
            p = expit(10 * np.diff(np.log(mlp.predict_proba(X)), axis=1)).astype(np.float32)
            return np.hstack([1 - p, p])

    model = Model()
    assert (model.predict_proba(X_test) == 0).any()
    with pytest.warns(UserWarning, match="exactly 0 or 1"):
        explanation = TExplainer(model, X_train)(X_test)
    values = explanation.predictions[:, None] * np.eye(X_test.shape[1])[0]
    exact = {"exact": lambda X, target: replace(explanation, base_values=0 * explanation.predictions, values=values)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = metrics.local_accuracy(model, exact, X_test)
    np.testing.assert_allclose(result.loc["exact"], [0, 1], atol=1e-6)


def test_log_odds_are_not_judged_from_a_single_row():
    """At a row of zeros, far from all others, the average score and the average probability of a model agree."""
    X = np.random.default_rng(0).normal(10, 1, size=(200, 3))
    model = BaggingClassifier(LogisticRegression(), random_state=0).fit(X, X.sum(axis=1) > 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for metric in (metrics.prediction_gap, metrics.faithfulness_correlation):
            metric(model, {"t": TExplainer(model, X)}, X[:50], np.zeros((1, 3)))


def test_a_probability_of_0_means_the_same_to_metrics_and_explainers(X):
    class Model:
        def predict_proba(self, X):
            return softmax(np.outer(4000 * (X[:, 0] - 0.5), [-1, 1]), axis=1)

    rows = np.repeat([[0.0], [0.49999], [0.5001], [1.0]], X.shape[1], axis=1)  # none of the tiny values that X has
    with pytest.warns(UserWarning, match="exactly 0 or 1") as record:
        expected = TExplainer(Model(), X)(rows).predictions
    assert len(record) == 2 and all(warning.filename == __file__ for warning in record)
    evaluation = metrics._Evaluation(Model(), {}, rows, X)
    np.testing.assert_allclose(evaluation.explained_output(rows[:, None], "log-odds")[:, 0], expected)


def test_metrics_use_the_log_odds_of_the_model_itself(X):
    model = LogisticRegression().fit(X, X[:, 0] > 0.6)
    model.coef_, model.intercept_ = 100 * model.coef_, 100 * model.intercept_
    assert (model.predict_proba(X) == 1).any()  # these cannot tell how large the log-odds are
    result = metrics.local_accuracy(model, {"t": TExplainer(model, X)}, X)
    np.testing.assert_allclose(result.loc["t"], [0, 1], atol=1e-6)


@pytest.mark.parametrize("metric", ALL)
def test_several_outputs_are_reported(X, metric):
    def model(X):
        return np.column_stack([X[:, 0], 100 * X[:, 1]])

    with pytest.warns(UserWarning, match="returns 2 numbers .* for the metrics, the function lambda X") as record:
        metric(model, {"t": TExplainer(model, X)}, X)
    assert [warning.filename for warning in record] == [__file__]


def test_metrics_need_the_probabilities_of_all_classes(X):
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return X[:, 0]  # only of the second class

    with pytest.raises(ValueError, match=r"returned 1 column\(s\) for 2 classes"):
        metrics.prediction_gap(Model(), {"input": lambda X, target: X}, X)
