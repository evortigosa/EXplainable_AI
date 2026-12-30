import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from texplainer import TExplainer
from xai_evaluation import baselines, metrics
from xai_evaluation.datasets import make_categorical


@pytest.mark.parametrize("activation", ["identity", "logistic", "tanh", "relu"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_mlp_to_torch_reproduces_the_model(activation, n_classes):
    torch = pytest.importorskip("torch")
    X, y = load_iris(return_X_y=True)
    X, y = X[y < n_classes], y[y < n_classes]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPClassifier(8, activation=activation, max_iter=50, random_state=0).fit(X, y)
    logits = baselines.mlp_to_torch(model)(torch.tensor(X)).detach()
    # The two outputs of a binary model are the log-odds z and -z, hence the factor 1/2 inside the softmax.
    probabilities = torch.softmax(logits / 2 if n_classes == 2 else logits, dim=1).numpy()
    np.testing.assert_allclose(probabilities, model.predict_proba(X), atol=1e-12)


@pytest.mark.parametrize("method", ["DeepLift", "IntegratedGradients"])
def test_captum_attributions_add_up(split, mlp, method):
    pytest.importorskip("captum")
    X_train, X_test, _ = split
    explanation = baselines.captum_explainer(mlp, X_train, method)(X_test, mlp.predict(X_test))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=0.05)
    p = mlp.predict_proba(X_test).max(axis=1)
    np.testing.assert_allclose(explanation.predictions, np.log(p / (1 - p)), rtol=1e-6)


def test_logits_of_several_classes():
    """They are only determined relative to each other, so both the adapter and the metrics use their average as 0."""
    pytest.importorskip("captum")
    iris = load_iris()
    X = (iris.data - iris.data.mean(axis=0)) / iris.data.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPClassifier((8, 8), max_iter=300, random_state=0).fit(X, iris.target_names[iris.target])
    explain = baselines.captum_explainer(model, X, "DeepLift", baselines=X.mean(axis=0))
    explanation = explain(X, "versicolor")  # the class at position 1
    assert explanation.output == "logit"
    log_p = np.log(model.predict_proba(X))
    np.testing.assert_allclose(explanation.predictions, log_p[:, 1] - log_p.mean(axis=1))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-9)
    assert metrics.local_accuracy(model, {"a": explain}, X).loc["a", "error"] == pytest.approx(0, abs=1e-9)

    # The recipe in the documentation, with which other explainers explain the same
    def logits(X):
        z = np.log(model.predict_proba(X))
        return z - z.mean(axis=1, keepdims=True)

    explainer = TExplainer(logits, X)

    def t_explainer(X, target):
        return replace(explainer(X, np.searchsorted(model.classes_, target)), output="logit")

    target = model.predict(X)
    np.testing.assert_allclose(t_explainer(X, target).predictions, explain(X, target).predictions)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(compared|evaluated)")
        metrics.faithfulness_correlation(model, {"T-Explainer": t_explainer, "DeepLIFT": explain}, X)


def test_captum_baselines(split, mlp):
    pytest.importorskip("captum")
    X_train, X_test, _ = split
    mean = X_train.mean()
    explanation = baselines.captum_explainer(mlp, X_train, "DeepLift", baselines=mean)(X_test, 1)
    p = mlp.predict_proba(mean.to_frame().T)[0, 1]
    np.testing.assert_allclose(explanation.base_values, np.log(p / (1 - p)))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-9)


def test_input_x_gradient_is_not_deep_lift(split, mlp):
    pytest.importorskip("captum")
    X_train, X_test, _ = split
    methods = [baselines.captum_explainer(mlp, X_train, m)(X_test, 1).values for m in ("InputXGradient", "DeepLift")]
    assert np.abs(methods[0] - methods[1]).max() > 0.1


@pytest.mark.parametrize("tree", [False, True])
def test_shap_values_add_up(split, tree):
    pytest.importorskip("shap")
    X_train, X_test, y_train = split
    model = RandomForestClassifier(10, max_depth=4, random_state=0).fit(X_train, y_train)
    target = model.predict(X_test)
    explanation = baselines.shap_explainer(model, X_train.iloc[:50], tree=tree, log_odds=False)(X_test, target)
    np.testing.assert_allclose(explanation.predictions, model.predict_proba(X_test).max(axis=1))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-6)


@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("log_odds", [False, True])
def test_shap_values_of_boosted_trees(split, tree, log_odds):
    pytest.importorskip("shap")
    xgboost = pytest.importorskip("xgboost")
    X_train, X_test, y_train = split
    model = xgboost.XGBClassifier(n_estimators=20, n_jobs=1).fit(X_train, y_train)
    target = model.predict(X_test)
    explanation = baselines.shap_explainer(model, X_train.iloc[:50], tree=tree, log_odds=log_odds)(X_test, target)
    margin = model.predict(X_test, output_margin=True)
    expected = np.where(target == 1, margin, -margin) if log_odds else model.predict_proba(X_test).max(axis=1)
    np.testing.assert_allclose(explanation.predictions, expected, atol=1e-3)
    np.testing.assert_allclose(explanation.reconstruction, expected, atol=1e-3)


@pytest.mark.parametrize("Model", [LinearRegression, LogisticRegression])
def test_lime_contributions_of_a_linear_model_are_its_effects(split, Model):
    pytest.importorskip("lime")
    X_train, X_test, y_train = split
    model, target = Model().fit(X_train, y_train), int(Model is LogisticRegression)
    explain = baselines.lime_explainer(model, X_train, discretize_continuous=False, num_samples=500)
    explanation = explain(X_test.iloc[:3], target)
    # Not exactly, because LIME's linear model has a small ridge penalty.
    np.testing.assert_allclose(
        explanation.values, np.ravel(model.coef_) * (X_test.iloc[:3] - X_train.mean()), rtol=0.03, atol=0.01
    )
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=0.05)


def test_lime_contributions_are_the_effects_of_quarters():
    pytest.importorskip("lime")
    X = np.random.default_rng(0).random((400, 2))
    explanation = baselines.lime_explainer(lambda X: 8 * X[:, 0], X)(X[:20])
    quarter = np.searchsorted(np.percentile(X[:, 0], [25, 50, 75]), X[:, 0])
    average, average_of_quarter = 8 * X[:, 0].mean(), [8 * X[quarter == q, 0].mean() for q in quarter[:20]]
    np.testing.assert_allclose(explanation.values[:, 0], np.subtract(average_of_quarter, average), atol=0.2)
    np.testing.assert_allclose(explanation.values[:, 1], 0, atol=0.2)
    np.testing.assert_allclose(explanation.base_values, average, atol=0.2)


@pytest.mark.parametrize("quarters", [True, False])
def test_lime_contributions_of_categories_are_relative_to_the_average(quarters):
    pytest.importorskip("lime")
    random = np.random.default_rng(0)
    X = np.column_stack([random.random(1000) < 0.9, np.eye(3)[random.choice(3, 1000, p=[0.7, 0.2, 0.1])]]).astype(float)
    weights = np.array([5, 3, 0, -4])
    explain = baselines.lime_explainer(
        lambda X: X @ weights, X, categorical_features=[[0], [1, 2, 3]], discretize_continuous=quarters
    )
    explanation = explain(X[:50])
    np.testing.assert_allclose(explanation.values, weights * (X[:50] - X.mean(axis=0)), atol=0.02)
    np.testing.assert_allclose(explanation.base_values, (X @ weights).mean(), atol=0.02)


@pytest.mark.parametrize("quarters", [True, False])
@pytest.mark.parametrize("encoded", [True, False])
def test_lime_contributions_add_up_to_its_own_local_prediction(encoded, quarters):
    lime_tabular = pytest.importorskip("lime.lime_tabular")
    X, y = make_categorical(300, n_categories=3, random_state=0)
    model = RandomForestClassifier(20, min_samples_leaf=5, random_state=0).fit(X.to_numpy(), y)
    groups = [["cat_core_1", "cat_core_2", "cat_core_3"]] if encoded else []
    options = {} if quarters else {"discretize_continuous": False}  # the default has to be that of LIME
    explain = baselines.lime_explainer(
        model, X, log_odds=False, categorical_features=groups, num_samples=200, **options
    )
    columns = [X.columns.get_loc(c) for group in groups for c in group]
    original = lime_tabular.LimeTabularExplainer(X.to_numpy(), categorical_features=columns, random_state=0, **options)
    options = {"labels": (1,), "num_features": X.shape[1], "num_samples": 200}
    expected = original.explain_instance(X.to_numpy()[0], model.predict_proba, **options).local_pred
    np.testing.assert_allclose(explain(X.iloc[:1], 1).reconstruction, expected)


def test_lime_explains_the_requested_class(split, mlp):
    pytest.importorskip("lime")
    X_train, X_test, _ = split
    values = [baselines.lime_explainer(mlp, X_train, num_samples=300)(X_test.iloc[:2], c).values for c in (0, 1)]
    np.testing.assert_allclose(values[0], -values[1], atol=1e-6)


def test_treeshap_as_an_own_explainer(split):
    """The recipe in the documentation of the metrics."""
    shap = pytest.importorskip("shap")
    X_train, X_test, y_train = split
    model = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
    explainer, tree = TExplainer(model, X_train), shap.TreeExplainer(model)

    def mine(X, target):
        sign = np.where(target == model.classes_[1], 1, -1)  # TreeSHAP always explains the second class
        base_values = sign * np.ravel(tree.expected_value)[0]
        return replace(explainer(X, target), values=sign[:, None] * tree.shap_values(X), base_values=base_values)

    assert len(np.unique(model.predict(X_test))) == 2
    result = metrics.local_accuracy(model, {"mine": mine}, X_test)
    np.testing.assert_allclose(result.loc["mine"], [0, 1], atol=1e-6)


def test_all_explain_the_same_output_by_default(split, mlp):
    for library in ("lime", "shap"):
        pytest.importorskip(library)
    X_train, X_test, y_train = split
    forest = RandomForestClassifier(10, max_depth=1, random_state=0).fit(X_train, y_train)
    assert (forest.predict_proba(X_train) > 0).all()
    for model, output in ((mlp, "log-odds"), (forest, "probability")):
        adapters = (
            baselines.shap_explainer(model, X_train[:50]),
            baselines.lime_explainer(model, X_train, num_samples=50),
        )
        expected = TExplainer(model, X_train)(X_test[:2], 1)
        for explain in adapters:
            explanation = explain(X_test[:2], 1)
            assert explanation.output == expected.output == output
            np.testing.assert_allclose(explanation.predictions, expected.predictions)


@pytest.mark.filterwarnings("ignore:The model returned a probability of exactly 0 or 1")
def test_an_outlier_does_not_change_the_output():
    """All judge from the data without outliers, whether the model returns its own log-odds or not."""
    pytest.importorskip("lime")
    X = np.random.default_rng(0).normal(size=(200, 3))
    model = LogisticRegression().fit(X, X[:, 0] > 0)
    X[0] = [100, 0, 0]
    assert (model.predict_proba(X) == 0).any()
    for f in (model, SimpleNamespace(predict_proba=model.predict_proba, classes_=model.classes_)):
        for explainer in (TExplainer(f, X), baselines.lime_explainer(f, X)):
            assert explainer(X[1:3], True).output == "log-odds"


@pytest.fixture(scope="module")
def adapters():
    """Every adapter for the same network, with its data."""
    for library in ("captum", "lime", "shap"):
        pytest.importorskip(library)
    X, y = load_iris(return_X_y=True, as_frame=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPClassifier(8, max_iter=200, random_state=0).fit(X, y)
    return X, {
        "shap": baselines.shap_explainer(model, X[::10]),
        "lime": baselines.lime_explainer(model, X, num_samples=2000),
        "captum": baselines.captum_explainer(model, X),
    }


@pytest.mark.parametrize("name", ["shap", "lime", "captum"])
def test_the_most_probable_class_is_explained_by_default(adapters, name):
    X, explainers = adapters
    rows = X.iloc[::50]
    outputs = [explainers[name](rows, target).predictions for target in (0, 1, 2)]
    np.testing.assert_array_equal(explainers[name](rows).targets, np.argmax(outputs, axis=0))


def test_explanations_name_the_rows_and_classes(split, mlp):
    for library in ("captum", "lime", "shap"):
        pytest.importorskip(library)
    X_train, X_test, y_train = split
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        named = MLPClassifier(8, max_iter=50, random_state=0).fit(X_train, np.where(y_train == 1, "yes", "no"))
    rows = X_test[:6].set_axis(list("abcdef"))
    adapters = (baselines.shap_explainer, baselines.lime_explainer, baselines.captum_explainer)
    for explainer in (adapter(named, X_train) for adapter in adapters):
        explanation = explainer(rows)
        assert list(explanation.index) == list("abcdef")
        assert explanation.n_outputs == 2
        np.testing.assert_array_equal(explanation.targets, named.predict(rows))


def occlusion(predict, data, x):
    average, values = data.mean(axis=0), np.empty(x.shape)
    for i in range(x.shape[1]):
        without = x.copy()
        without[:, i] = average[i]
        values[:, i] = predict(x) - predict(without)
    return values, predict(average[None])


def test_a_method_of_your_own_explains_the_same_output():
    X, y = load_iris(return_X_y=True, as_frame=True)
    y = np.array(["setosa", "versicolor", "virginica"])[y]
    model = LogisticRegression(max_iter=1000).fit(X, y)
    reversed_columns = X.iloc[::10, ::-1]
    explanation = baselines.custom_explainer(model, X, occlusion)(reversed_columns)
    ours = TExplainer(model, X)(reversed_columns)
    assert explanation.output == "log-odds" == ours.output
    assert set(explanation.targets) == {"setosa", "versicolor", "virginica"}
    for name in ("targets", "predictions", "data", "index", "feature_names", "n_outputs"):
        np.testing.assert_array_equal(getattr(explanation, name), getattr(ours, name))

    p = model.predict_proba(X.assign(**{"petal width (cm)": X["petal width (cm)"].mean()}))[::10]
    expected = explanation.predictions - logit(p)[np.arange(15), np.searchsorted(model.classes_, explanation.targets)]
    np.testing.assert_allclose(explanation.to_frame()["petal width (cm)"], expected)
    accuracy = metrics.local_accuracy(model, {"occlusion": baselines.custom_explainer(model, X, occlusion)}, X)
    assert 0 < accuracy.loc["occlusion", "error"] < 1

    probabilities = baselines.custom_explainer(model, X, occlusion, log_odds=False)(X, target="virginica")
    np.testing.assert_allclose(probabilities.predictions, model.predict_proba(X)[:, 2])
    linear = LinearRegression().fit(X, np.arange(150))
    explanation = baselines.custom_explainer(linear, X, occlusion)(X)
    np.testing.assert_allclose(explanation.values, linear.coef_ * (X - X.mean()), atol=1e-9)
    np.testing.assert_allclose(explanation.reconstruction, linear.predict(X))


def test_methods_of_your_own_are_checked():
    X = np.random.default_rng(0).random((20, 3))

    def rude(predict, data, x):
        values = x - data.mean(axis=0)
        data += 1
        x += 1
        return values, np.nan

    explain = baselines.custom_explainer(lambda X: X.sum(axis=1), X, rude)
    explain(X)
    np.testing.assert_allclose(explain(X).values, X - X.mean(axis=0))
    np.testing.assert_array_equal(explain(X).data, X)
    assert np.isnan(explain(X).base_values).all()
    for base in (1, [1], np.arange(2.0)):
        explain = baselines.custom_explainer(lambda X: X.sum(axis=1), X, lambda predict, data, x, b=base: (x, b))
        np.testing.assert_array_equal(explain(X[:2]).base_values, np.broadcast_to(base, 2))
    several = baselines.custom_explainer(lambda X: X[:, :2], X, lambda predict, data, x: (x, predict(x)))
    np.testing.assert_array_equal(several(X).base_values, X[:, :2].max(axis=1))


def test_methods_of_your_own_may_use_data_frames():
    X = pd.DataFrame(np.random.default_rng(0).random((50, 3)), columns=list("abc"))
    model = RandomForestRegressor(5, random_state=0).fit(X, X["a"])
    explanation = baselines.custom_explainer(model, X, lambda predict, data, x: (0 * x, predict(pd.DataFrame(x))))(X)
    np.testing.assert_allclose(explanation.base_values, explanation.predictions)


@pytest.mark.parametrize(
    "result, error, message",
    [
        (lambda x: x, TypeError, "the method should return two things: the attributions, and the base value"),
        (lambda x: (x[0], 0), ValueError, r"attributions of shape \(3,\) for \(2, 3\)"),
        (lambda x: (x[:, :1], 0), ValueError, r"attributions of shape \(2, 1\) for \(2, 3\)"),
        (
            lambda x: (x, np.zeros(20)),
            ValueError,
            r"base values of shape \(20,\), not one for all or for each instance",
        ),
        (lambda x: (x, np.zeros((2, 1))), ValueError, r"base values of shape \(2, 1\), not one for all"),
    ],
)
def test_wrong_results_of_a_method_are_reported(result, error, message):
    X = np.random.default_rng(0).random((20, 3))
    explain = baselines.custom_explainer(lambda X: X.sum(axis=1), X, lambda predict, data, x: result(x))
    with pytest.raises(error, match=message):
        explain(X[:2])


def test_slopes_have_no_base_value(split, mlp):
    pytest.importorskip("captum")
    explain = baselines.captum_explainer(mlp, split[0], "Saliency", abs=False)
    assert np.isnan(explain(split[1], 1).base_values).all()


@pytest.mark.parametrize("name", ["shap", "lime", "captum"])
def test_column_order_does_not_matter(adapters, name):
    X, explainers = adapters
    explanation = explainers[name](X.iloc[:2, ::-1], 1)
    assert list(explanation.feature_names) == list(X.columns)
    np.testing.assert_array_equal(explanation.data, X.iloc[:2])
    # LIME draws new samples in every call, therefore only a tolerance.
    np.testing.assert_allclose(explanation.values, explainers[name](X.iloc[:2], 1).values, atol=0.1)


@pytest.mark.parametrize("name", ["shap", "lime", "captum"])
def test_explanations_can_be_changed_without_effect_on_the_explainer(adapters, name):
    X, explainers = adapters
    explainers[name](X.iloc[:2], 1).feature_names[0] = "a better name for a plot"
    assert list(explainers[name](X.iloc[:2], 1).feature_names) == list(X.columns)


def test_shap_explainers_do_not_share_random_numbers():
    pytest.importorskip("shap")
    X = np.random.default_rng(0).random((30, 12))

    def model(rows):
        return np.prod(rows[:, :6] + 0.5, axis=1)

    def values(explainer):
        return explainer(X[:2], 0).values

    alone = values(baselines.shap_explainer(model, X, seed=1))
    np.random.seed(5)  # noqa: NPY002
    expected = np.random.random(3)  # noqa: NPY002
    np.random.seed(5)  # noqa: NPY002
    one, two = baselines.shap_explainer(model, X, seed=1), baselines.shap_explainer(model, X, seed=2)
    second, first = values(two), values(one)
    np.testing.assert_array_equal(np.random.random(3), expected)  # noqa: NPY002
    np.testing.assert_array_equal(first, alone)
    assert np.abs(second - first).max() > 1e-6
    assert np.abs(values(one) - first).max() > 1e-6  # repeated runs still differ


def test_the_seed_determines_the_rows_that_shap_compares_with():
    shap = pytest.importorskip("shap")
    X = np.random.default_rng(0).random((300, 3))
    first, again, other = (
        baselines.shap_explainer(lambda X: X.prod(axis=1), X, seed=seed)(X[:5]).base_values[0] for seed in (0, 0, 1)
    )
    assert first == again != other
    assert first == pytest.approx(shap.sample(X, 100).prod(axis=1).mean())  # what SHAP does by default


@pytest.mark.parametrize("n_features, is_exact", [(10, True), (12, False)])
def test_shap_draws_random_samples_if_there_are_more_than_ten_features(n_features, is_exact):
    pytest.importorskip("shap")
    X = np.random.default_rng(0).random((20, n_features))
    explainers = [baselines.shap_explainer(lambda X: np.prod(X + 0.5, axis=1), X, seed=seed) for seed in (0, 0, 1)]
    one, same, other = (explain(X[:1]).values for explain in explainers)
    np.testing.assert_array_equal(one, same)
    assert np.allclose(one, other, atol=1e-12) == is_exact


def test_lime_can_select_features():
    pytest.importorskip("lime")
    X = np.random.default_rng(0).random((50, 4))
    explain = baselines.lime_explainer(lambda X: X @ [5.0, 0.1, 3.0, 0.0], X, num_samples=200, num_features=2)
    np.testing.assert_array_equal(explain(X[:3]).values != 0, [[True, False, True, False]] * 3)


def test_lime_draws_the_same_samples_for_the_same_seed():
    pytest.importorskip("lime")
    X = np.random.default_rng(0).random((50, 3))
    explainers = [baselines.lime_explainer(lambda X: X.prod(axis=1), X, num_samples=100, seed=s) for s in (0, 0, 1)]
    one, same, other = (explain(X[:1]).values for explain in explainers)
    np.testing.assert_array_equal(one, same)
    assert not np.allclose(one, other)


@pytest.mark.parametrize("n_features", [6, 12])
def test_shap_with_fewer_evaluations(n_features):
    pytest.importorskip("shap")
    X, calls = np.random.default_rng(0).random((30, n_features)), []

    def model(rows):
        calls.append(len(rows))
        return np.prod(rows + 0.5, axis=1)

    counts = []
    for options in ({}, {"max_evals": 2 * n_features + 1}):
        explainer = baselines.shap_explainer(model, X, **options)
        calls.clear()
        explanation = explainer(X[:1], 0)
        counts.append(sum(calls))
        np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    assert counts[1] < counts[0] / 2


def test_shap_handles_many_features():
    pytest.importorskip("shap")
    X = np.random.default_rng(0).random((5, 260))
    weights = np.arange(260) % 3
    explanation = baselines.shap_explainer(lambda rows: rows @ weights, X)(X[:1], 0)
    np.testing.assert_allclose(explanation.values, weights * (X[:1] - X.mean(axis=0)), atol=1e-9)


@pytest.mark.parametrize("name", ["shap_explainer", "lime_explainer"])
def test_models_that_only_know_whole_numbers(name):
    pytest.importorskip("shap" if name == "shap_explainer" else "lime")
    random = np.random.default_rng(0)
    data = pd.DataFrame({"size": random.random(100), "store": random.integers(0, 3, 100)})

    def model(X):
        return X["store"].astype(str).map({"0": 1.0, "1": 5.0, "2": 0.0}) + X["size"]

    options = {"categorical_features": [["store"]]} if name == "lime_explainer" else {}
    explanation = getattr(baselines, name)(model, data, **options)(data[:5], 0)
    np.testing.assert_allclose(explanation.predictions, model(data[:5]))
    assert np.corrcoef(explanation.to_frame()["store"], model(data[:5]))[0, 1] > 0.9


def test_boolean_columns():
    pytest.importorskip("shap")
    X = pd.DataFrame({"flag": [True, False] * 20, "size": np.linspace(0, 1, 40)})
    model = RandomForestClassifier(5, max_depth=2, random_state=0).fit(X, X["flag"])
    for tree in (True, False):
        explanation = baselines.shap_explainer(model, X, tree=tree, log_odds=False)(X.iloc[:2], True)
        np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-6)


@pytest.mark.parametrize("kind", ["Classifier", "Regressor"])
@pytest.mark.parametrize(
    ("library", "name"),
    [
        ("sklearn.ensemble", "RandomForest"),
        ("sklearn.ensemble", "GradientBoosting"),
        ("sklearn.ensemble", "HistGradientBoosting"),
        ("lightgbm", "LGBM"),
        ("xgboost", "XGB"),
    ],
)
def test_treeshap_is_exact(library, name, kind):
    """Also for values that are equal to a threshold, or would be after rounding, and for large predictions."""
    pytest.importorskip("shap")
    random = np.random.default_rng(0)
    # Thresholds are values of the data, or midpoints between two, which are often the same as a third one. The last
    # feature is a time stamp in seconds. In 32 bits, it only has steps of two minutes.
    X = np.column_stack([random.integers(0, 30, size=(600, 3)) / 10, 1.6e9 + random.integers(0, 400, 600)])
    y = X[:, 0] * X[:, 1] + X[:, 2] + 5 * (X[:, 3] > 1.6e9 + 200)
    y, target = (y > 6, True) if kind == "Classifier" else (1e6 * y, 0)
    options = {} if library == "sklearn.ensemble" else {"n_jobs": 1}
    model = getattr(pytest.importorskip(library), name + kind)(random_state=0, **options).fit(X[::2], y[::2])
    explanation = baselines.shap_explainer(model, X[::2], tree=True)(X[1::6], target)
    if kind == "Regressor":
        np.testing.assert_allclose(explanation.predictions, model.predict(X[1::6]))
    tolerance = 1e-5 * np.ptp(explanation.predictions)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=tolerance)


def test_treeshap_does_not_return_wrong_values(split):
    pytest.importorskip("shap")
    X_train, X_test, y_train = split
    model = RandomForestClassifier(20, max_depth=1, random_state=0).fit(X_train, y_train)
    explanation = baselines.shap_explainer(model, X_train, tree=True)(X_test, 1)
    assert explanation.output == "probability"
    explain = baselines.shap_explainer(model, X_train, tree=True, log_odds=True)  # SHAP explains probabilities
    with pytest.raises(ValueError, match="does not explain the log-odds of RandomForestClassifier: .* Use tree=False"):
        explain(X_test, 1)


def test_treeshap_accepts_a_single_background_row():
    pytest.importorskip("shap")
    X, y = load_diabetes(return_X_y=True)
    model = RandomForestRegressor(10, max_depth=3, random_state=0).fit(X, y)
    explanation = baselines.shap_explainer(model, X[:1], tree=True)(X[:5], 0)
    np.testing.assert_allclose(explanation.base_values, model.predict(X[:1])[0])
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)


@pytest.mark.parametrize(("method", "tolerance"), [("DeepLiftShap", 1e-6), ("GradientShap", 0.5)])
@pytest.mark.parametrize("n_baselines", [3, 40])
def test_captum_methods_with_many_baselines(split, mlp, method, tolerance, n_baselines):
    torch = pytest.importorskip("torch")
    pytest.importorskip("captum")
    X_train, X_test, _ = split
    torch.manual_seed(0)
    options = {"n_samples": 500} if method == "GradientShap" else {}
    explain = baselines.captum_explainer(mlp, X_train, method, baselines=X_train[:n_baselines], **options)
    explanation = explain(X_test[:3], 1)
    average = TExplainer(mlp, X_train[:n_baselines])(X_test[:3], 1).base_values
    np.testing.assert_allclose(explanation.base_values, average)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=tolerance)


def test_captum_explains_regressors():
    pytest.importorskip("captum")
    X, y = load_diabetes(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPRegressor(hidden_layer_sizes=(16,), max_iter=100, random_state=0).fit(X, y)
    explanation = baselines.captum_explainer(model, X, "DeepLift", baselines=X.mean(axis=0))(X[:5], 0)
    assert explanation.output == "prediction"
    np.testing.assert_allclose(explanation.predictions, model.predict(X[:5]))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, rtol=1e-6)


def test_captum_needs_a_network(split, mlp):
    pytest.importorskip("captum")
    with pytest.raises(TypeError, match="Pipeline is no fitted MLPClassifier or MLPRegressor. If it is a pipeline"):
        baselines.captum_explainer(make_pipeline(StandardScaler(), mlp), split[0])


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
def test_networks_with_other_outputs_are_rejected():
    pytest.importorskip("torch")
    model = MLPRegressor(max_iter=1).fit(np.eye(20), np.arange(20))
    model.out_activation_ = "exp"  # of a network for counts, with loss="poisson" in scikit-learn 1.7
    with pytest.raises(ValueError, match="output activation 'exp'"):
        baselines.mlp_to_torch(model)
