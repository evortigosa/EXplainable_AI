import copy
import pickle
import re
import tracemalloc
import warnings
from functools import partial
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy.sparse import csr_matrix
from scipy.special import expit, log_expit, logsumexp, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine, make_classification
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from texplainer import TExplainer
from texplainer._differences import FiniteDifferences, _observed_window, representative_rows, typical_values
from xai_evaluation import metrics
from xai_evaluation._data import Features
from xai_evaluation._space import FeatureSpace
from xai_evaluation.datasets import make_categorical


@pytest.fixture(scope="module")
def uniform():
    return np.random.default_rng(0).random((200, 3))


def shapley_values(model, data, rows):
    """By definition: the effect of replacing one feature after the other, averaged over all orders and all of data."""
    orders = list(permutations(range(data.shape[1])))
    values = np.zeros(rows.shape)
    for i, row in enumerate(rows):
        for order in orders:
            mixed = data.copy()
            before = model(mixed)
            for feature in order:
                mixed[:, feature] = row[feature]
                after = model(mixed)
                values[i, feature] += np.mean(after - before) / len(orders)
                before = after
    return values


def test_linear_model_is_explained_exactly():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    model = LinearRegression().fit(X, y)
    explanation = TExplainer(model, X)(X)
    np.testing.assert_allclose(explanation.gradients, np.tile(model.coef_, (len(X), 1)))
    # These are also the exact SHAP values of a linear model.
    np.testing.assert_allclose(explanation.values, model.coef_ * (X - X.mean()), atol=1e-9)
    np.testing.assert_allclose(explanation.reconstruction, model.predict(X))


def test_slope_is_the_average_derivative_inside_the_bounds(uniform):
    def model(X):
        return np.sin(3 * X[:, 0])

    step, x = 0.2, np.array([0.0, 0.1, 0.5, 1.0])
    low, high = np.maximum(x - step, 0), np.minimum(x + step, 1)
    median = np.sort(uniform[:, 0])[99]
    for attribution in ("gradient", "taylor", "symmetric"):
        explainer = TExplainer(model, uniform, attribution=attribution, step=step, feature_range=(0, 1))
        slopes = explainer(np.column_stack([x, x, x])).gradients
        if attribution in ("taylor", "symmetric"):  # the way to the median is part of the window
            low, high = np.minimum(low, median), np.maximum(high, median)
        np.testing.assert_allclose(slopes[:, 0], (np.sin(3 * high) - np.sin(3 * low)) / (high - low))
        assert (slopes[:, 1:] == 0).all()


def test_tiny_step_gives_the_gradient(split):
    X_train, X_test, y_train = split
    model = LogisticRegression().fit(X_train, y_train)
    explainer = TExplainer(model, X_train, attribution="gradient", step=1e-4, log_odds=False)
    explanation = explainer(X_test, target=1)
    p = model.predict_proba(X_test)[:, 1]
    np.testing.assert_allclose(explanation.gradients, (p * (1 - p))[:, None] * model.coef_, rtol=1e-3)


def test_model_is_never_asked_to_extrapolate(uniform):
    seen = []

    def model(X):
        seen.append(X.copy())
        return X.sum(axis=1)

    TExplainer(model, uniform, step=1)(uniform)
    points = np.vstack(seen)
    assert (points >= uniform.min(axis=0)).all() and (points <= uniform.max(axis=0)).all()


def test_other_features_stay_at_the_instance(uniform):
    def model(X):
        return X[:, 0] * X[:, 1]

    # The second value lies outside the background data. It must not be changed when others are perturbed.
    explanation = TExplainer(model, uniform, feature_range=(0, 1))([0.5, 1.5, 0.5])
    np.testing.assert_allclose(explanation.gradients, [[1.5, 0.5, 0]])


def test_global_random_state_is_left_alone(split, mlp):
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    TExplainer(mlp, split[0])(split[1])
    np.testing.assert_array_equal(np.random.get_state()[1], before)  # noqa: NPY002


def test_same_prediction_same_explanation(split, mlp):
    X_train, X_test, _ = split
    explainer = TExplainer(mlp, X_train)
    values = explainer(X_test).values
    np.testing.assert_array_equal(values, explainer(X_test).values)
    np.testing.assert_array_equal(values, TExplainer(mlp, X_train)(X_test).values)
    # The way the work is batched does not matter, beyond rounding.
    for size in (1, 7):
        np.testing.assert_allclose(TExplainer(mlp, X_train, batch_size=size)(X_test).values, values, atol=1e-12)
    single = np.vstack([explainer(X_test.iloc[i]).values for i in range(len(X_test))])
    np.testing.assert_allclose(single, values, atol=1e-12)


@pytest.mark.parametrize("model", [LinearRegression(), RandomForestRegressor(20), DecisionTreeRegressor(max_depth=4)])
def test_order_and_names_of_columns_and_rows_do_not_matter(model):
    """Even if many predictions are the same, as those of trees are."""
    random = np.random.default_rng(0)
    size, count, color = random.normal(size=300), random.poisson(2, 300), random.integers(0, 3, 300)
    X = pd.DataFrame({"size": size, "count": count, "red": color == 0, "blue": color == 1, "noise": random.random(300)})
    model.set_params(**{"random_state": 0} if "random_state" in model.get_params() else {})
    model.fit(X.to_numpy(dtype=float), size * count + 2 * (color == 0))
    rows, columns = X[:50].astype(float), [["red", "blue"]]
    values = TExplainer(lambda X: model.predict(X.to_numpy(dtype=float)), X, categorical_features=columns)(rows).values

    order = [3, 1, 4, 0, 2]
    array, positions = X.to_numpy(dtype=float)[:, order], [[order.index(2), order.index(3)]]
    for data in (array, random.permutation(array)):
        explainer = TExplainer(lambda X: model.predict(X[:, np.argsort(order)]), data, categorical_features=positions)
        np.testing.assert_allclose(explainer(rows.to_numpy()[:, order]).values, values[:, order], atol=1e-9)


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
@pytest.mark.parametrize("weight", [1, 0.3])
def test_order_does_not_matter_in_balanced_data(weight):
    """There, neither the predictions nor the correlations of the features with them tell many rows apart."""
    data = pd.DataFrame(list(product([-1.0, 1.0], repeat=8)), columns=list("abcdefgh"))

    def model(X):
        return X["a"] * X["b"] * X["c"] + weight * X["d"] * X["e"]

    expected = TExplainer(model, data)(data[:20]).to_frame()
    for seed in range(3):
        shuffled = data.sample(frac=1, random_state=seed).sample(frac=1, axis=1, random_state=seed)
        pd.testing.assert_frame_equal(TExplainer(model, shuffled)(data[:20]).to_frame()[data.columns], expected)
    # Nor does the sign: half of the outputs are above the average, and half of them below.
    pd.testing.assert_frame_equal(-TExplainer(lambda X: -model(X), data)(data[:20]).to_frame(), expected)


class Renumbered:
    """The same classifier with its classes in another order."""

    def __init__(self, model, order):
        self.model, self.order, self.classes_ = model, list(order), model.classes_[list(order)]

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, self.order]


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    "model",
    [
        make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=16, max_iter=100, random_state=0)),
        GradientBoostingClassifier(n_estimators=20, random_state=0),
        DecisionTreeClassifier(max_depth=2, random_state=0),  # with few different predictions
    ],
)
def test_order_of_the_classes_does_not_matter(model, n_classes):
    X, y = load_wine(return_X_y=True)
    X, names = X[y < n_classes], np.array(["dry", "sweet", "bitter"])[:n_classes]
    model.fit(X, names[y[y < n_classes]])
    expected = TExplainer(Renumbered(model, range(n_classes)), X)
    for order in permutations(range(n_classes)):
        explainer = TExplainer(Renumbered(model, order), X)
        for target in (None, *names):
            explanation = explainer(X[::9], target)
            np.testing.assert_array_equal(explanation.targets, expected(X[::9], target).targets)
            np.testing.assert_allclose(explanation.values, expected(X[::9], target).values, atol=1e-9)
        if n_classes == 2:
            np.testing.assert_allclose(explainer(X[::9], "dry").values, -explainer(X[::9], "sweet").values, atol=1e-9)


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
@pytest.mark.parametrize(
    "model",
    [
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=16, max_iter=100, random_state=0)),
        GradientBoostingRegressor(n_estimators=20, random_state=0),
        DecisionTreeRegressor(max_depth=2, random_state=0),
    ],
)
def test_the_sign_of_the_output_does_not_matter(model):
    X, y = load_diabetes(return_X_y=True)
    model.fit(X, y / 100)
    expected = TExplainer(model.predict, X)(X[::20]).values
    for f, sign in ((lambda X: -model.predict(X), -1), (lambda X: 5 - model.predict(X), -1)):
        np.testing.assert_allclose(TExplainer(f, X)(X[::20]).values, sign * expected, atol=1e-9)


def test_memory_is_limited():
    data = np.random.default_rng(0).random((100, 100))  # all changes at once would need 160 MB
    tracemalloc.start()
    try:
        TExplainer(lambda X: X.sum(axis=1), data, batch_size=500)(data)
        assert tracemalloc.get_traced_memory()[1] < 5e6
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("attribution", ["symmetric", "taylor", "gradient"])
def test_units_do_not_matter(split, mlp, attribution):
    X_train, X_test, _ = split
    scale, shift = np.array([10.0, 200.0, 0.5, 3.0]), np.array([5.0, -100.0, 2.0, 0.0])

    def in_other_units(X):
        return mlp.predict_proba(pd.DataFrame((X - shift) / scale, columns=X_train.columns))

    expected = TExplainer(mlp, X_train, attribution=attribution, log_odds=False)(X_test).values
    explainer = TExplainer(in_other_units, X_train.to_numpy() * scale + shift, attribution=attribution)
    np.testing.assert_allclose(explainer(X_test.to_numpy() * scale + shift).values, expected, atol=1e-9)


def test_attributions_follow_from_the_slopes(split, mlp):
    X_train, X_test, _ = split
    x = X_test.to_numpy()
    factors = {"taylor": x - X_train.mean().to_numpy(), "gradient": 1}  # all features range from 0 to 1
    for attribution, factor in factors.items():
        explanation = TExplainer(mlp, X_train, attribution=attribution)(X_test)
        np.testing.assert_allclose(explanation.values, explanation.gradients * factor)


def test_target_selects_the_class():
    X, y = load_iris(return_X_y=True, as_frame=True)
    names = np.array(["setosa", "versicolor", "virginica"])
    model = LogisticRegression(max_iter=500).fit(X, names[y])
    explainer, rows = TExplainer(model, X, log_odds=False), X.iloc[::30]
    explanation = explainer(rows)
    np.testing.assert_array_equal(explanation.targets, model.predict(rows))
    np.testing.assert_allclose(explanation.predictions, model.predict_proba(rows).max(axis=1))
    np.testing.assert_allclose(
        explanation.base_values, model.predict_proba(X).mean(axis=0)[names.searchsorted(explanation.targets)]
    )
    np.testing.assert_array_equal(explainer(rows, target=explanation.targets).values, explanation.values)
    # Probabilities add up to 1, so the effects on all classes cancel, except for the division of their remainders.
    for attribution, tolerance in (("taylor", 1e-12), ("symmetric", 0.03)):
        of_all_classes = TExplainer(model, X, log_odds=False, attribution=attribution)
        np.testing.assert_allclose(sum(of_all_classes(rows, name).values for name in names), 0, atol=tolerance)
    for unknown in ("unknown", ["setosa"] * 4 + ["unknown"]):
        with pytest.raises(ValueError, match="unknown target"):
            explainer(rows, target=unknown)
    # Labels are never mistaken for column positions.
    numbered = LogisticRegression(max_iter=500).fit(X, y + 1)  # the same model, with the labels 1, 2 and 3
    np.testing.assert_allclose(
        TExplainer(numbered, X, log_odds=False)(rows, target=1).values, explainer(rows, "setosa").values
    )
    with pytest.raises(ValueError, match="2 entries for 5 instances"):
        explainer(rows, target=["setosa", "virginica"])


@pytest.mark.parametrize("step", [0.01, 0.4, 1])
def test_discrete_features_move_between_observed_values(step):
    data = pd.DataFrame({"binary": [0, 1] * 50, "ordinal": [1, 2, 3, 5] * 25, "constant": 1.0})

    def model(X):  # changes only at values that never occur, so that other displacements would give other slopes
        return 2.0 * (X["binary"] > 0.99) + np.floor(X["ordinal"] + 1e-9) + X["constant"]

    slopes = TExplainer(model, data, step=step)(data.iloc[:4]).gradients
    np.testing.assert_allclose(slopes, np.tile([2.0, 1.0, 0.0], (4, 1)))


@pytest.mark.parametrize(
    ("levels", "x", "reach", "window"),
    [
        (np.arange(11), 5, 3.4, (2, 8)),  # the outermost levels inside
        (np.arange(11), 5, 0.4, (4, 6)),  # none inside: the next ones
        (np.arange(11), 0, 3, (0, 3)),
        (np.arange(11), 10, 3, (7, 10)),
        ([0, 4, 5.4, 10], 4, 3, (0, 10)),  # 5.4 is not even halfway to the end of the window
        ([0, 2.6, 4, 10], 4, 3, (0, 10)),
        ([0, 2.4, 5.6, 10], 4, 3, (2.4, 5.6)),
        (np.arange(21) * 0.1, 1.0, 0.2, (0.8, 1.2)),  # 1.0 + 0.2 < 12 * 0.1 because of rounding
        (np.arange(21) * 0.1, 11 * 0.1, 0.2, (0.9, 1.3)),  # 11 * 0.1 - 0.2 > 0.9
    ],
)
def test_windows_of_discrete_features(levels, x, reach, window):
    lower, upper = _observed_window(np.array([float(x)]), np.asarray(levels, dtype=float), reach)[:, 0]
    assert (lower, upper) == pytest.approx(window)


def test_features_whose_values_repeat_are_discrete():
    twice = np.repeat(np.arange(10.0), 2)
    np.testing.assert_array_equal(FeatureSpace(twice[:, None]).levels[0], np.arange(10))
    assert not FeatureSpace(np.append(twice, 10)[:, None]).levels  # a little less than twice on average


def test_rounding_errors_do_not_create_levels():
    data = np.tile([[0.3], [0.1 + 0.2], [0.5], [0.9]], (25, 1))
    np.testing.assert_allclose(FeatureSpace(data).levels[0], [0.3, 0.5, 0.9])


def test_uneven_levels_do_not_inflate_slopes():
    random = np.random.default_rng(0)
    data = np.column_stack([random.choice([0, 0.001, 50], 1000), random.random(1000)])

    def model(X):
        return 0.2 * (X[:, 0] > 0.0005)

    explanation = TExplainer(model, data)(np.array([[0, 0.5], [0.001, 0.5], [50, 0.5], [20, 0.5], [60, 0.5]]))
    np.testing.assert_allclose(explanation.gradients[:, 0], [0.004, 0.004, 0, 0, 0])
    assert np.abs(explanation.values).max() < 0.2


@pytest.mark.parametrize("drop_first", [False, True])
def test_categories_add_up_to_their_exact_effect(drop_first):
    X, y = make_categorical(150, n_categories=3, p=0.8, random_state=0)
    categories = list(X.columns[:3])
    share = X[categories].mean()
    if drop_first:
        X = X.drop(columns=categories[0])
    model = RandomForestClassifier(30, random_state=0).fit(X, y)
    encoded = [c for c in categories if c in X.columns]
    rows = X.iloc[::10]
    options = {"categorical_features": [encoded], "log_odds": False, "background_rows": len(X)}
    explanation = TExplainer(model, X, attribution="taylor", **options)(rows, target=1)

    def outputs_for_every_category(rows):
        outputs = pd.DataFrame(index=rows.index, columns=categories, dtype=float)
        for category in categories:
            switched = rows.copy()
            switched[encoded] = 0
            if category in encoded:
                switched[category] = 1
            outputs[category] = model.predict_proba(switched)[:, 1]
        return outputs

    outputs = outputs_for_every_category(rows)
    average = outputs @ share
    total = explanation.to_frame()[encoded].sum(axis=1)
    np.testing.assert_allclose(total, model.predict_proba(rows)[:, 1] - average, atol=1e-12)
    # Each slope is the effect of a category relative to the average one, or to the one that is left out.
    slopes = outputs[encoded].sub(outputs[categories[0]] if drop_first else average, axis=0)
    np.testing.assert_allclose(explanation.gradients[:, : len(encoded)], slopes, atol=1e-12)


@pytest.mark.parametrize("n_columns", [2, 3])
def test_single_columns_of_a_category_are_explained_correctly(n_columns):
    weights, category = np.array([1.0, 4.0, 1.0]), np.random.default_rng(0).choice(3, 200, p=[0.5, 0.3, 0.2])
    number = np.random.default_rng(1).random(200) + category  # depends on the category
    data, group = np.column_stack([np.eye(3)[category][:, 3 - n_columns :], number]), list(range(n_columns))
    if n_columns == 3:  # relative to the average category, otherwise to the one that is left out
        effects = weights - weights[category].mean()
    else:
        effects = weights[1:] - weights[0]

    def model(X):
        return X[:, group] @ weights[-n_columns:] + (weights[0] if n_columns == 2 else 0) * (1 - X[:, group].sum(1))

    for attribution in ("symmetric", "taylor"):
        values = TExplainer(model, data, attribution=attribution, categorical_features=[group])(data).values
        np.testing.assert_allclose(values[:, group], effects * (data - data.mean(axis=0))[:, group], atol=1e-12)
        np.testing.assert_allclose(values[:, -1], 0, atol=1e-12)


@pytest.mark.parametrize("n_columns", [2, 3])
def test_single_columns_count_for_their_own_category(n_columns):
    """If a row gets another category, the columns of both get what their categories change."""
    random = np.random.default_rng(0)
    category = random.choice(3, 120, p=[0.5, 0.3, 0.2])
    binary = (random.random(120) < np.array([0.2, 0.5, 0.8])[category]).astype(int)  # depends on the category
    one_hot, table = np.eye(3)[category], random.normal(size=(3, 2))
    data, group = np.column_stack([one_hot[:, 3 - n_columns :], binary]), list(range(n_columns))

    def model(X):
        return table[(X[:, group] @ np.arange(3 - n_columns, 3)).astype(int), X[:, -1].astype(int)]

    # The output for every row in every category, compared with the category that is left out or with the average one.
    share = one_hot.mean(axis=0)
    changes = (table - (table[0] if n_columns == 2 else share @ table))[:, binary].T
    of_rows = one_hot * changes.mean(axis=0) - (one_hot * changes).mean(axis=0)
    of_x = (one_hot - share) * changes

    explanation = TExplainer(model, data, categorical_features=[group], background_rows=120)(data)
    expected = (of_rows + of_x)[:, 3 - n_columns :] / 2
    np.testing.assert_allclose(explanation.values[:, group], expected, atol=1e-12)
    np.testing.assert_allclose(explanation.remainder, 0, atol=1e-12)  # there is only one pair of features


def test_categories_without_an_effect_get_nothing():
    category = np.random.default_rng(0).choice(3, 200, p=[0.5, 0.3, 0.2])
    data = np.column_stack([np.eye(3)[category][:, 1:], np.random.default_rng(1).random(200) + category])
    # For this model, the third category is the same as the first one, which is left out.
    explanation = TExplainer(lambda X: X[:, 0] * X[:, 2], data, categorical_features=[[0, 1]])(data)
    np.testing.assert_allclose(explanation.values[:, 1], 0, atol=1e-12)
    assert np.abs(explanation.values[:, 0]).min() > 0.1


@pytest.mark.parametrize("n_columns", [2, 3])
def test_attributions_consist_of_two_effects_and_a_share_of_the_remainder(n_columns):
    random = np.random.default_rng(0)
    table = random.normal(size=(3, 2, 2))  # an arbitrary function of a category and two binary features
    category, *binary = random.integers(0, [3, 2, 2], (120, 3)).T
    one_hot = np.eye(3)[category][:, 3 - n_columns :]  # with two columns, the first category is left out
    data, group = np.column_stack([one_hot, *binary]), list(range(n_columns))

    def model(X):
        category = (X[:, group] @ np.arange(3 - n_columns, 3)).astype(int)
        return table[category, X[:, -2].astype(int), X[:, -1].astype(int)]

    of_rows, of_x = [], []
    x, z = np.repeat(data, 120, axis=0), np.tile(data, (120, 1))  # all pairs of an instance and a background row
    for columns in (group, [-2], [-1]):
        x_as_z, z_as_x = x.copy(), z.copy()
        x_as_z[:, columns], z_as_x[:, columns] = z[:, columns], x[:, columns]
        of_rows.append((model(z_as_x) - model(z)).reshape(120, 120).mean(axis=1))
        of_x.append((model(x) - model(x_as_z)).reshape(120, 120).mean(axis=1))
    mean, difference = np.add(of_rows, of_x) / 2, np.abs(np.subtract(of_rows, of_x))
    remainder = model(data) - model(data).mean() - mean.sum(axis=0)
    expected = mean + difference / difference.sum(axis=0) * remainder

    explanation = TExplainer(model, data, categorical_features=[group], background_rows=120)(data)
    values = np.column_stack([explanation.values[:, group].sum(axis=1), explanation.values[:, -2:]])
    np.testing.assert_allclose(values, expected.T, atol=1e-12)
    np.testing.assert_allclose(explanation.remainder, remainder, atol=1e-12)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    assert np.abs(remainder).max() > 0.2


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_remainders_are_divided_like_shapley_values():
    """If several features only have an effect together, each of them counts the same. All others keep their effect."""
    data = np.array([(*c, *c[:2]) for c in product([0.0, 0.0, 0.0, 1.0], repeat=3)])
    rows = np.array([[1, 1, 1, 0, 1], [0, 0, 0, 1, 0]])
    for effect in (np.min, np.max, lambda X, axis: X.sum(axis) % 2):  # all of them are 1, any of them, an odd number

        def model(X, effect=effect):
            return effect(X[:, :3], axis=1) + 2 * X[:, 3]

        explanation = TExplainer(model, data)(rows)
        np.testing.assert_allclose(explanation.values, shapley_values(model, data, rows), atol=1e-12)
        np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-12)
        assert np.abs(explanation.remainder[0]) > 0.1


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
@pytest.mark.parametrize("coded", [False, True])
def test_predictions_with_more_reasons_than_they_need(coded):
    """If four criteria are met and any two are enough, none of them matters much, but together they do."""
    repeats = {0: 200, 1: 5, 2: 2, 3: 1, 4: 1}
    combinations = [c for c in product([0, 1], repeat=4) for _ in range(repeats[sum(c)])]
    data = np.array([(*c, other) for c in combinations for other in (0, 1)], dtype=float)
    rows = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1.0]])

    def model(X):
        return 1.0 * (X[:, :4].sum(axis=1) >= 2) - 0.01 * X[:, 4]

    exact, options = shapley_values(model, data, rows), {"background_rows": 1000}
    if coded:  # the first criterion as two columns
        data, rows = (np.column_stack([X, 1 - X[:, 0]]) for X in (data, rows))
        options["categorical_features"] = [[0, 5]]
    explanation = TExplainer(model, data, **options)(rows)
    values = explanation.values
    np.testing.assert_allclose(values[:, 0] + (values[:, 5] if coded else 0), exact[:, 0], atol=0.005)
    np.testing.assert_allclose(values[:, 1:4], exact[:, 1:4], atol=0.005)
    # What the criteria do together does not change the small effect of the last feature.
    np.testing.assert_allclose(values[:, 4], [0.005, -0.005], atol=1e-12)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    assert (explanation.remainder > 0.75).all()


def test_without_effects_of_single_features_there_is_no_division(uniform):
    def model(X):  # no change of one value changes the output from the only background row or from the instance
        return 1.0 * (X.sum(axis=1) >= 2) + 1e-17 * X[:, 0]

    explainer = TExplainer(model, np.zeros((1, 4)))
    with pytest.warns(UserWarning) as warned:
        explanation = explainer(np.ones((1, 4)))
    assert [warning.filename for warning in warned] == [__file__] * 2
    assert "can be far off, because the effects of single features" in str(warned[0].message)
    assert "do not add up" in str(warned[1].message)
    np.testing.assert_allclose(explanation.values, 0, atol=1e-12)
    np.testing.assert_allclose(explanation.remainder, 1)
    np.testing.assert_allclose(explanation.reconstruction, 0, atol=1e-12)


@pytest.mark.parametrize("weight, expected", [(0.32, []), (0.35, [UserWarning])])
def test_large_remainders_are_reported(weight, expected):
    # The last four features only have an effect together: the mean is half of it for each, twice as much in total.
    explainer = TExplainer(lambda X: X[:, 0] + weight * X[:, 1:].prod(axis=1), np.zeros((1, 5)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explanation = explainer(np.ones((1, 5)))
    share = np.abs(explanation.remainder).sum() / np.abs(explanation.values).sum()
    assert (0.24 < share < 0.25 or 0.25 < share < 0.26) and (share > 0.25) == bool(expected)
    assert [w.category for w in caught] == expected


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rounding_errors_are_no_remainder(uniform, dtype):
    explanation = TExplainer(lambda X: np.full(len(X), 1000 / 3, dtype=dtype), uniform)(uniform[:5])
    np.testing.assert_allclose(explanation.values, 0, atol=1e-4)


@pytest.mark.parametrize("offset", [0, 1000])
def test_attributions_that_do_not_add_up_are_reported(offset):
    """Even if only a little is missing. It is usual for a Taylor expansion, and slopes are not meant to add up."""

    def model(X):  # any two of the first four features are enough for the first effect
        return 0.01 * (X[:, :4].sum(axis=1) >= 2) + X[:, 4] + offset

    data, rows = np.zeros((1, 5)), np.array([[0, 0, 0, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0.0]])
    explainer = TExplainer(model, data)
    with pytest.warns(UserWarning, match="^The attributions of 2 of 3 instances do not add up to") as record:
        explanation = explainer(rows)
    assert [warning.filename for warning in record] == [__file__]
    np.testing.assert_allclose(explanation.predictions - explanation.reconstruction, [0, 0.01, 0.01], atol=1e-9)
    np.testing.assert_allclose(explanation.remainder, [0, 0.01, 0.01], atol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(rows[:1])
        for attribution in ("taylor", "gradient"):
            TExplainer(model, data, attribution=attribution)(rows)


@pytest.mark.filterwarnings("error")
def test_rounding_errors_of_the_sum_are_not_reported():
    """Not even if a prediction and the average are exactly 0, as many are here."""
    data = np.array(list(product([-1.0, 1.0], repeat=5)))
    TExplainer(lambda X: X[:, :3].prod(axis=1) + X[:, 3] * X[:, 4], data)(data)


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
@pytest.mark.parametrize("n_categories, n_rows", [(1200, 2400), (60, 80)])
def test_all_categories_with_a_number_are_measured(n_categories, n_rows):
    """Even if there are many or rare ones, or one with an extreme number, which is no outlier here."""
    random = np.random.default_rng(0)
    numbers, effects = np.append(np.arange(n_categories - 1), 99_999), random.normal(size=n_categories)
    data = np.column_stack([np.resize(numbers, n_rows), random.random(n_rows)])

    def of_category(X):
        return effects[np.searchsorted(numbers, X[:, 0])]

    def model(X):
        return of_category(X) + X[:, 1]

    rows = data[::7]
    expected = np.column_stack([of_category(rows) - of_category(data).mean(), rows[:, 1] - data[:, 1].mean()])
    listed = TExplainer(model, data, categorical_features=[[0]], background_rows=5, feature_range=(0, 1))
    np.testing.assert_allclose(listed(rows).values, expected, atol=1e-9)
    np.testing.assert_allclose(listed(rows).remainder, 0, atol=1e-9)
    assert np.abs(TExplainer(model, data, background_rows=5)(rows).remainder).max() > 0.5
    # A category that the data do not have is not mistaken for something between two others.
    new = np.array([[n_categories, 0.5]])
    expected = of_category(new)[0] - of_category(data).mean(), 0.5 - data[:, 1].mean()
    np.testing.assert_allclose(listed(new).values, [expected], atol=1e-9)


@pytest.mark.parametrize("batch_size", [7, 10_000])
@pytest.mark.parametrize("attribution", ["symmetric", "taylor"])
def test_numbers_of_categories_have_no_meaning(uniform, attribution, batch_size):
    """Whatever they are, the attribution is the sum of those of one-hot columns, which do not have such numbers."""
    random = np.random.default_rng(0)
    category, weights = (
        random.choice(5, size=len(uniform), p=[0.5, 0.2, 0.15, 0.1, 0.05]),
        random.normal(size=(5, 3, 2)),
    )

    def effects(category, X):  # they depend on all other features
        return np.sin(np.einsum("mi,mik->mk", 3 * X, weights[category])) + weights[category, 0]

    options = {"attribution": attribution, "background_rows": len(uniform), "batch_size": batch_size}
    target, columns = np.arange(20) % 2, list(range(5))
    one_hot = np.column_stack([np.eye(5)[category], uniform])
    explainer = TExplainer(
        lambda X: effects(X[:, :5].argmax(axis=1), X[:, 5:]), one_hot, categorical_features=[columns], **options
    )
    expected = explainer(one_hot[:20], target).values
    for numbers in (np.arange(5), np.array([3, 99_999, 0, -7, 2.5])):

        def model(X, numbers=numbers):
            return effects((X[:, :1] == numbers).argmax(axis=1), X[:, 1:])

        data = np.column_stack([numbers[category], uniform])
        explanation = TExplainer(model, data, categorical_features=[[0]], **options)(data[:20], target)
        np.testing.assert_allclose(explanation.values[:, 0], expected[:, columns].sum(axis=1), atol=1e-9)
        np.testing.assert_allclose(explanation.values[:, 1:], expected[:, 5:], atol=1e-9)
        assert (np.isnan(explanation.gradients) == [True, False, False, False]).all()


@pytest.mark.parametrize("share", [0, 0.3])
def test_binary_columns_need_not_be_listed(uniform, share):
    data, rows = uniform.copy(), uniform[:20].copy()
    data[:, 0], rows[:, 0] = data[:, 0] < share, np.arange(20) % 2

    def model(X):
        return np.where(X[:, 0] > 0, X[:, 1], X[:, 2] ** 2)

    listed, not_listed = (TExplainer(model, data, categorical_features=c)(rows) for c in ([[0]], []))
    np.testing.assert_allclose(listed.values, not_listed.values, atol=1e-12)


def test_new_categories_of_binary_columns(uniform):
    """A third category and a missing one can occur later. The features interact in pairs, so that all is exact."""
    data, effects = np.column_stack([uniform[:, 0].round(1), np.arange(200) % 2]), {0: 1.0, 1: 3.0, 2: -5.0}

    def model(X):
        return X[:, 0] * [effects.get(category, 9.0) for category in X[:, 1]]

    rows = np.array([[0.5, 2], [0.7, np.nan], [0.1, 1]])
    for listed in ([[1]], []):
        explanation = TExplainer(model, data, categorical_features=listed, background_rows=200)(rows)
        np.testing.assert_allclose(explanation.values, shapley_values(model, data, rows), atol=0.02)
        np.testing.assert_allclose(explanation.values[:, 1], shapley_values(model, data, rows)[:, 1], atol=1e-2)


def test_new_numbers_of_categories_are_not_between_others(uniform):
    """The number of a new category does not make it similar to those with the next numbers."""
    data = np.column_stack([np.array([1, 2, 9])[np.arange(200) % 3], np.arange(200) % 2, uniform[:, 0].round(1)])
    effects = {1: 0.0, 2: 1.0, 9: 5.0, 4: -3.0, 0: 7.0}

    def model(X):
        category = np.array([effects[number] for number in X[:, 0]])
        return category * X[:, 1] + X[:, 1] * X[:, 2] + 2 * category * X[:, 2]

    rows = np.array([[4, 1, 0.5], [9, 0, 0.5], [0, 1, 0.5]])
    options = {"background_rows": 200, "further_values": 20}
    values = TExplainer(model, data, categorical_features=[[0]], **options)(rows).values
    np.testing.assert_allclose(values, shapley_values(model, data, rows), atol=1e-9)


@pytest.mark.parametrize("number", [0, 1, 7])
def test_a_single_category(uniform, number):
    """The model is not asked about other categories, which do not exist."""
    data = np.column_stack([uniform[:, 0], np.full(200, number)])
    names = {number: "Lyon"}

    def model(X):
        return X[:, 0] ** 2 + [len(names[n]) for n in X[:, 1]]

    explanation = TExplainer(model, data, categorical_features=[[1]])(data[:5])
    assert (explanation.values[:, 1] == 0).all()
    np.testing.assert_allclose(explanation.reconstruction, model(data[:5]))


def test_categorical_features_by_position():
    """Also if the names of the columns have two levels, and the positions are from numpy."""
    X, y = make_categorical(50, random_state=0)
    model = LogisticRegression().fit(X.to_numpy(), y)
    names = pd.MultiIndex.from_product([["a", "b"], range(X.shape[1])])[: X.shape[1]]
    explanations = [
        TExplainer(lambda X: model.predict_proba(np.asarray(X)), data, categorical_features=[group])(data)
        for data in (X, X.set_axis(names, axis=1))
        for group in ([0, 1], np.array([0, 1]), [-X.shape[1], 1 - X.shape[1]], list(data.columns[:2]))
    ]
    for explanation in explanations[1:]:
        np.testing.assert_array_equal(explanation.values, explanations[0].values)


def test_names_of_columns_count_before_their_positions():
    features = Features(pd.DataFrame(np.zeros((1, 3)), columns=[1, 2, 0]))
    assert features.groups([[1, 2], [0]]) == [[0, 1], [2]]


def test_categorical_features_are_validated():
    X, y = make_categorical(50, random_state=0)
    model = LogisticRegression().fit(X, y)
    pair = ["cat_core_1", "cat_core_2"]
    with pytest.raises(ValueError, match="groups of columns"):
        TExplainer(model, X, categorical_features=pair)
    for unknown in ("nope", 9, 1.5, ["cat_core_2"]):
        with pytest.raises(ValueError, match=rf"unknown columns in categorical_features: {re.escape(str([unknown]))}"):
            TExplainer(model, X, categorical_features=[["cat_core_1", unknown]])
    with pytest.raises(ValueError, match="a group without columns"):
        TExplainer(model, X, categorical_features=[pair, []])
    with pytest.raises(ValueError, match="first one at position 2. If their category is new or missing, explain the"):
        TExplainer(model, X, categorical_features=[pair])(X[:3].assign(cat_core_1=[1, 0, 0], cat_core_2=[0, 1, 0]))
    with pytest.raises(ValueError, match="only one categorical feature"):
        TExplainer(model, X, categorical_features=[pair, pair])
    with pytest.raises(ValueError, match="one-hot encode"):
        TExplainer(model, X, categorical_features=[["cat_core_1", "core_1"]])
    numbered = X.assign(core_1=np.arange(len(X)) % 3)
    with pytest.raises(ValueError, match=r"no slope, which 'gradient' .* or one-hot encode \['core_1'\]"):
        TExplainer(model, numbered, attribution="gradient", categorical_features=[["core_1"]])
    explainer = TExplainer(model, X, categorical_features=[pair])
    for same in (np.array(pair), X.columns[X.columns.isin(pair)], [X.columns.get_loc(c) for c in pair]):
        values = TExplainer(model, X, categorical_features=[same])(X.iloc[:3]).values
        np.testing.assert_array_equal(values, explainer(X.iloc[:3]).values)
    for first, second in ((0, 0), (1, 1), (0.5, 0.5)):
        rows = X.iloc[:5].copy()
        rows.iloc[2, :2] = first, second  # one wrong row among others
        with pytest.raises(
            ValueError, match=r"^1 of 5 rows .* \['cat_core_1', 'cat_core_2'\], the first one at position 2"
        ):
            explainer(rows)


def test_steps_after_the_encoder_can_be_explained():
    random = np.random.default_rng(0)
    X = pd.DataFrame({"color": random.choice(["red", "green", "blue"], 200), "size": random.normal(50, 10, 200)})
    encoder = ColumnTransformer(
        [("color", OneHotEncoder(sparse_output=False), ["color"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    pipeline = make_pipeline(encoder, StandardScaler(), LogisticRegression()).set_output(transform="pandas")
    pipeline.fit(X, (X["color"] == "red") | (X["size"] > 60))
    colors = ["color_blue", "color_green", "color_red"]
    with pytest.raises(ValueError, match="must be 0 and 1. If a pipeline scales them, explain the whole pipeline"):
        TExplainer(pipeline[-1], pipeline[:-1].transform(X), categorical_features=[colors])
    encoded = pipeline[:1].transform(X)
    explanation = TExplainer(pipeline[1:], encoded, categorical_features=[colors])(encoded, target=True)
    assert list(explanation.feature_names) == [*colors, "size"]
    np.testing.assert_allclose(explanation.predictions, pipeline.decision_function(X))
    np.testing.assert_allclose(explanation.values[:, 3], explanation.gradients[:, 3] * (X["size"] - X["size"].mean()))
    # The whole pipeline gets the original columns. The attribution of a category is the sum over its columns.
    original = TExplainer(pipeline, X)(X, target=True).to_frame()
    np.testing.assert_allclose(original, explanation.merge({"color": colors}).to_frame(), atol=1e-9)


def test_logistic_regression_is_explained_exactly(split):
    X_train, X_test, y_train = split
    model = LogisticRegression().fit(X_train, y_train)
    explanation = TExplainer(model, X_train)(X_test, target=1)
    assert explanation.output == "log-odds"
    np.testing.assert_allclose(explanation.predictions, model.decision_function(X_test))
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    np.testing.assert_allclose(explanation.gradients, np.tile(model.coef_, (len(X_test), 1)))


def test_what_is_explained_by_default(split, mlp):
    X_train, X_test, y_train = split
    forest = RandomForestClassifier(10, random_state=0).fit(X_train, y_train)  # has probabilities of 0 and 1
    for model, output in ((mlp, "log-odds"), (forest, "probability"), (forest.predict_proba, "prediction")):
        explainer = TExplainer(model, X_train)
        assert explainer(X_test).output == output
        assert explainer.log_odds == (output == "log-odds")
    with pytest.warns(UserWarning, match='so the base values and "symmetric" attributions are not exact'):
        explainer = TExplainer(forest, X_train, log_odds=True)
    with pytest.warns(UserWarning, match="like a random forest, use log_odds=False"):
        assert explainer(X_test).output == "log-odds"
    assert TExplainer(mlp, X_train, log_odds=False)(X_test).output == "probability"
    # Outliers for which the model is absolutely certain do not matter.
    with_outliers = X_train.copy()
    with_outliers.iloc[:3, 0] = 1e6
    assert mlp.predict_proba(with_outliers).min() == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert TExplainer(mlp, with_outliers).log_odds


def test_models_that_rule_out_a_class_are_explained_in_probabilities():
    X, y = make_classification(1000, 5, n_informative=3, n_redundant=0, weights=[0.95], random_state=0)
    forest = RandomForestClassifier(20, min_samples_leaf=3, random_state=0).fit(X, y)
    p = forest.predict_proba(X)
    assert (p[:, 1] == 0).mean() > 0.5 and (p[:, 0] > 0).all()  # only the rare class is ever ruled out
    for model in (forest, Renumbered(forest, [0, 1])):  # of a known and of an unknown type
        assert not TExplainer(model, X).log_odds
        assert not TExplainer(model, X[p[:, 1] == 0][:20]).log_odds  # never predicted in a small sample


def explained_output(model, **options):
    """What is explained by default for overlapping classes, for which none of these models returns exactly 0."""
    X, y = make_classification(300, 4, flip_y=0.5, random_state=0)
    assert (model.fit(X, y).predict_proba(X) > 0).all()
    return TExplainer(model, X, background_rows=1, **options)(X[:1]).output


STUMP, FOREST = DecisionTreeClassifier(max_depth=1), RandomForestClassifier(10, max_depth=1, random_state=0)
NEIGHBORS, REGRESSION = KNeighborsClassifier(50), LogisticRegression()


@pytest.mark.parametrize(
    "model",
    [
        FOREST,
        ExtraTreesClassifier(10, max_depth=1, random_state=0),
        STUMP,
        NEIGHBORS,
        RadiusNeighborsClassifier(9),
        BaggingClassifier(STUMP, random_state=0),
        BaggingClassifier(LinearSVC(dual=False), 30, max_samples=0.03, random_state=0),  # its members only vote
        VotingClassifier([("forest", FOREST), ("neighbors", NEIGHBORS)], voting="soft"),
        OneVsRestClassifier(FOREST),
        StackingClassifier([("regression", REGRESSION)], final_estimator=STUMP),
        make_pipeline(StandardScaler(), FOREST),
        GridSearchCV(make_pipeline(StandardScaler(), NEIGHBORS), {"kneighborsclassifier__n_neighbors": [50]}),
        RFE(FOREST),
        SelfTrainingClassifier(FOREST),
        CalibratedClassifierCV(FOREST),
        CalibratedClassifierCV(REGRESSION, method="isotonic"),  # shares of the rows with similar scores
    ],
)
def test_models_that_count_votes_are_explained_in_probabilities(model):
    assert explained_output(model) == "probability"
    assert explained_output(model, log_odds=True) == "log-odds"


@pytest.mark.parametrize(
    "model",
    [
        REGRESSION,
        BaggingClassifier(REGRESSION, random_state=0),
        BaggingClassifier(make_pipeline(StandardScaler(), REGRESSION), random_state=0),
        VotingClassifier([("forest", FOREST), ("regression", REGRESSION)], voting="soft"),
        StackingClassifier([("forest", FOREST)]),  # with a logistic regression at the end
        GridSearchCV(REGRESSION, {"C": [1]}),
        SelfTrainingClassifier(REGRESSION),
        CalibratedClassifierCV(REGRESSION),
        GradientBoostingClassifier(n_estimators=10),
        AdaBoostClassifier(n_estimators=10),  # its trees vote, but the probabilities are a sigmoid of the result
    ],
)
def test_models_that_do_not_count_votes_are_explained_in_log_odds(model):
    assert explained_output(model) == "log-odds"
    assert explained_output(model, log_odds=False) == "probability"


def test_forests_with_a_threshold_count_votes():
    if not hasattr(sklearn.model_selection, "FixedThresholdClassifier"):
        pytest.skip("since scikit-learn 1.5")
    model = sklearn.model_selection.FixedThresholdClassifier(FOREST, threshold=0.4)
    assert explained_output(model) == "probability"


def test_other_models_with_the_same_name_are_judged_from_their_probabilities(uniform):
    class VotingClassifier:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0] / 2, X[:, 0] / 2])

    assert TExplainer(VotingClassifier(), uniform)(uniform[:1]).output == "log-odds"


@pytest.mark.parametrize("method", ["sigmoid", "temperature"])
def test_a_forest_that_is_calibrated_later_counts_votes(method):
    frozen = pytest.importorskip("sklearn.frozen", reason="since scikit-learn 1.6")
    if method == "temperature" and tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
        pytest.skip("since scikit-learn 1.8")
    explained_output(FOREST)  # fits it
    assert explained_output(CalibratedClassifierCV(frozen.FrozenEstimator(FOREST), method=method)) == "probability"


@pytest.mark.parametrize(
    ("library", "name", "options"),
    [
        ("xgboost", "XGBRFClassifier", {}),
        ("lightgbm", "LGBMClassifier", {"boosting_type": "rf", "subsample": 0.5, "subsample_freq": 1, "verbose": -1}),
    ],
)
def test_forests_whose_trees_return_log_odds_do_not_count_votes(library, name, options):
    model = getattr(pytest.importorskip(library), name)(n_estimators=10, n_jobs=1, **options)
    assert explained_output(model) == "log-odds"


def test_neighbors_weighted_by_distance_are_explained_in_probabilities():
    X, y = make_classification(500, 20, random_state=0)
    model = KNeighborsClassifier(weights="distance").fit(X, y)
    X = X + 1e-7  # close to the known rows, but not equal
    p = model.predict_proba(X)
    assert (p == 0).any() and p[p > 0].min() < 1e-6  # tiny votes
    assert not TExplainer(model, X).log_odds and not TExplainer(Renumbered(model, [0, 1]), X).log_odds


def test_rare_votes_in_32_bits_are_explained_in_probabilities(uniform):
    class Model:
        def predict_proba(self, X):  # as a forest with leaves of many instances, in a library that uses 32 bits
            p = np.where(X[:, 0] > 0.5, X[:, 0], np.where(X[:, 1] > 0.5, 1e-5, 0)).astype(np.float32)
            return np.column_stack([1 - p, p])

    assert not TExplainer(Model(), uniform).log_odds


def test_rounding_errors_are_not_mistaken_for_tiny_probabilities(uniform):
    class Model:
        def predict_proba(self, X):  # as isotonic calibration, which is exactly 0 up to the first case of a class
            p = np.maximum(X[:, 0] - 0.5, 0) + 1e-16 * (X[:, 1] > 0.9)
            return np.column_stack([1 - p, p])

    assert not TExplainer(Model(), uniform).log_odds


@pytest.mark.parametrize("first, then", [(np.float32, np.float32), (np.float32, float), (float, float)])
def test_certain_32_bit_models_are_explained_in_log_odds(uniform, first, then):
    class Model:
        def predict_proba(self, X):  # log-odds from -5 to 25, maybe converted to 64 bits before or after 1 - p
            p = expit(30 * X[:, 0] - 5).astype(np.float32).astype(first)
            return np.column_stack([1 - p, p]).astype(then)

    assert (Model().predict_proba(uniform) == 0).any()
    with pytest.warns(UserWarning, match="rows of the background data"):
        explainer = TExplainer(Model(), uniform)
    with pytest.warns(UserWarning, match="not reliable"):
        highest = explainer(uniform, target=1).predictions.max()
    assert highest == pytest.approx(np.log(2 / np.finfo(np.float32).eps))  # 1 - p is below the precision of 32 bits


def test_certain_predictions_are_explained():
    class Model:
        """Every feature adds to the evidence, but none decides alone."""

        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-8 * (X - 0.5).sum(axis=1)))
            return np.column_stack([1 - p, p])

    X = np.random.default_rng(0).random((500, 10))
    certain = X[np.abs(8 * (X - 0.5).sum(axis=1)) > 12]
    flat = TExplainer(Model(), X, log_odds=False)(certain)
    assert np.abs(flat.predictions - flat.base_values).min() > 0.4
    assert np.abs(flat.gradients).max() < 0.01  # the probability says nothing about the surroundings
    explanation = TExplainer(Model(), X)(certain)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions, atol=1e-6)


@pytest.mark.parametrize("flip", [False, True])
def test_extremely_certain_predictions_are_explained_exactly(flip):
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = 10 * (X - X.mean()) / X.std()  # large numbers weaken the regularization
    model = LogisticRegression(max_iter=5000).fit(X, y != flip)
    assert np.abs(model.decision_function(X)).max() > 100  # the probability of the other class is below 1e-43
    explanation = TExplainer(model, X)(X, target=True)
    np.testing.assert_allclose(explanation.predictions, model.decision_function(X))
    np.testing.assert_allclose(explanation.gradients, np.tile(model.coef_, (len(X), 1)), rtol=1e-6)


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize(
    ("library", "name", "exact"),
    [("xgboost", "XGBClassifier", {"output_margin": True}), ("lightgbm", "LGBMClassifier", {"raw_score": True})],
)
def test_boosted_trees_are_explained_through_their_exact_log_odds(split, target, library, name, exact):
    X_train, X_test, y_train = split
    options = {"n_estimators": 300, "reg_lambda": 0, "learning_rate": 0.5, "n_jobs": 1}
    model = getattr(pytest.importorskip(library), name)(**options).fit(X_train, y_train)
    margin = model.predict(X_test, **exact)
    p = model.predict_proba(X_test).astype(float)
    assert np.abs(np.log(p[:, 1] / p[:, 0]) / margin - 1).max() > 2e-7  # rounded
    explanation, sign = TExplainer(model, X_train)(X_test, target=target), 1 if target == 1 else -1
    np.testing.assert_allclose(explanation.predictions, sign * margin)
    np.testing.assert_allclose(explanation.base_values, sign * model.predict(X_train, **exact).mean(), rtol=1e-6)


def test_scores_that_are_not_log_odds_are_not_used(uniform):
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.column_stack([expit(-X[:, 0]), expit(X[:, 0])])

        def decision_function(self, X):
            return 2 * X[:, 0]

    np.testing.assert_allclose(TExplainer(Model(), uniform)(uniform, target=1).predictions, uniform[:, 0])


def test_log_odds_of_several_classes_keep_their_precision():
    X, y = load_wine(return_X_y=True)
    X = 1000 * (X - X.mean(axis=0)) / X.std(axis=0)  # large numbers weaken the regularization
    model = LogisticRegression(max_iter=5000).fit(X, y)
    scores = model.decision_function(X)
    others = np.stack([logsumexp(np.delete(scores, c, axis=1), axis=1) for c in range(3)], axis=1)
    top = scores.argmax(axis=1)
    expected = (scores - others)[np.arange(len(X)), top]
    assert expected.max() > 37  # where 1 - p is 0
    np.testing.assert_allclose(TExplainer(model, X)(X).predictions, expected, rtol=1e-6)


def test_probabilities_that_do_not_add_up_to_1_are_independent(uniform):
    p = TExplainer(lambda X: X[:, :3], uniform, log_odds=True)(uniform).predictions  # as in multi-label models
    np.testing.assert_allclose(p, np.log(1 / (1 / uniform[:, :3].max(axis=1) - 1)))


def test_limits_of_independent_probabilities_are_independent():
    """That one label is nearly impossible does not tell how certain another one is."""
    data = np.array([[1.0, -600.0], [2.0, -5.0], [-3.0, 4.0]])
    explainer = TExplainer(expit, data, log_odds=True)
    with pytest.warns(UserWarning, match="exactly 0 or 1"):
        explanation = explainer([[40.0, -600.0]], target=0)
    np.testing.assert_allclose(explanation.predictions, -np.log(np.finfo(float).epsneg))


def test_probabilities_that_add_up_to_1_by_chance_are_independent():
    def model(X):  # two independent labels, both certain
        return expit(np.column_stack([X[:, 0], X[:, 1]]))

    background = np.array([[30.0, -90.0], [-90.0, 30.0], [31.0, -91.0]])  # exactly one of them for each of these rows
    explanation = TExplainer(model, background, log_odds=True)(np.array([[25.0, 20.0], [-20.0, -5.0]]))
    np.testing.assert_allclose(explanation.predictions, [25, -5], rtol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lost_precision_is_reported(uniform, dtype):
    def certain(X):
        p = (X[:, 0] > 0.5).astype(dtype)
        return np.column_stack([1 - p, p])

    with pytest.warns(UserWarning, match="exactly 0 or 1 for 200 of 200 rows of the background data"):
        explainer = TExplainer(certain, uniform, log_odds=True)
    for target in (0, 1, None):
        with pytest.warns(UserWarning, match="5 of 5 instances are not reliable, because .* exactly 0 or 1"):
            explanation = explainer(uniform[:5], target)
    np.testing.assert_allclose(explanation.predictions, np.log(2 / np.finfo(dtype).eps), rtol=1e-6)
    for shift in (-0.1, 0.1):
        with pytest.raises(ValueError, match="needs a model that returns probabilities"):
            TExplainer(lambda X, shift=shift: X[:, 0] + shift, np.eye(3), log_odds=True)


def test_warnings_count_rows_and_point_to_the_caller(uniform):
    def model(X):  # one of three classes is impossible for some rows, while the others remain uncertain
        possible = X[:, 0] < 0.7
        return np.column_stack([0.3 * possible, 0.3 + 0.2 * X[:, 1], 0.7 - 0.3 * possible - 0.2 * X[:, 1]])

    options = {"log_odds": True, "step": 0.1, "feature_range": (0, 1), "further_values": 0}
    impossible = uniform[:, 0] >= 0.7
    with pytest.warns(UserWarning, match=f"for {impossible.sum()} of 200 rows of the background data") as at_creation:
        slopes = TExplainer(model, uniform, attribution="taylor", **options)
    # All rows that average effects are measured with get values above 0.7.
    impossible[representative_rows(uniform, slopes._model(uniform), 30)] = True
    with pytest.warns(UserWarning, match=f"for {impossible.sum()} of 200 rows of the background data"):
        explainer = TExplainer(model, uniform, background_rows=30, **options)
    n = np.sum(uniform[:, 0] + 0.1 >= 0.7)
    with pytest.warns(UserWarning, match=f"of {n} of {len(uniform)} instances are not reliable") as at_explanation:
        explainer(uniform, target=0)
    assert {w.filename for w in (*at_creation, *at_explanation)} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(uniform, target=1)  # does not depend on the impossible class


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_all_rounded_predictions_behind_an_attribution_are_reported(uniform):
    """Also those for further values and other categories, and those for the background data with a value beyond it."""
    data = np.column_stack([np.arange(200) % 4, uniform[:, :2]])
    x = np.array([[1, 0.5, 0.5], [1, 0.9, 0.5], [2, 0.5, 0.5], [2, 0.5, 5]])

    def model(X, impossible):
        p = np.where(impossible(X), 0, 0.2 + 0.1 * X[:, 0])
        return np.column_stack([p, 1 - p])

    def explain(impossible, n):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer = TExplainer(
                partial(model, impossible=impossible), data, log_odds=True, categorical_features=[[0]]
            )
        with pytest.warns(UserWarning, match=f"^The attributions of {n} of 4 instances are not reliable"):
            explainer(x, target=0)

    explain(lambda X: (X[:, 0] == 3) & (X[:, 1] == 0.9), 1)  # the second instance, if it gets the last category
    explain(lambda X: (X[:, 0] == 2) & (X[:, 1] == 0.5) & (X[:, 2] < 0.2), 2)  # out of reach of the windows
    explain(lambda X: (X[:, 2] == 5) & (X[:, 1] < 0.1), 1)  # rows that get the value of the last instance


@pytest.mark.filterwarnings("error")
def test_log_odds_next_to_those_of_rounded_probabilities_are_not_reported(uniform):
    def network(X):  # with a 32-bit softmax, whose probabilities close to 0 are not rounded
        logits = np.column_stack([np.zeros(len(X)), np.log(2.0**24) + 1e-5 * (1 + X[:, 0])])
        return softmax(logits, axis=1).astype(np.float32)

    TExplainer(network, uniform, log_odds=True)(uniform)


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_rounded_predictions_are_reported_even_if_the_windows_miss_them(uniform):
    def model(X):  # certain only in an interval that is narrower than the windows
        p = np.where(np.abs(X[:, 0] - 0.2) < 0.01, 1.0, 0.5)
        return np.column_stack([1 - p, p])

    with pytest.warns(UserWarning, match="rows of the background data"):
        explainer = TExplainer(model, uniform[:, :1], log_odds=True)
    with pytest.warns(UserWarning, match="of 1 of 1 instances"):
        explainer(np.array([[0.2]]), target=1)

    def of_three_classes(X):  # the last one is ruled out for a combination of values that no row has
        p = np.where((X[:, 0] > 0.5) & (X[:, 1] > 0.5), 0.0, 0.2)
        return np.column_stack([np.full(len(X), 0.4), 0.6 - p, p])

    rows = uniform[~(uniform[:, :2] > 0.5).all(axis=1)]
    with pytest.warns(UserWarning, match=f"[1-9][0-9]* of {len(rows)} rows of the background data or after a change"):
        TExplainer(of_three_classes, rows, log_odds=True)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("target", [0, 1])
def test_windows_that_reach_lost_precision_are_reported(uniform, target, sign):
    def model(X):  # log-odds from -40 to 60; those above 37 cannot be told, because 1 - p is 0
        p = expit(100 * sign * (X[:, 0] - 0.5) + 10)
        return np.column_stack([1 - p, p] if target == 1 else [p, 1 - p])

    options = {"log_odds": True, "step": 0.1, "feature_range": (0, 1), "further_values": 0}
    distance = sign * (uniform[:, 0] - 0.5)  # rounded above 0.267
    with pytest.warns(UserWarning, match=f"for {np.sum(distance > 0.267)} of {len(uniform)} rows"):
        TExplainer(model, uniform, attribution="taylor", **options)
    with pytest.warns(UserWarning, match="for 200 of 200 rows"):  # all of them get values up to 1
        explainer = TExplainer(model, uniform, background_rows=len(uniform), **options)
    with pytest.warns(UserWarning, match=f"of {np.sum(distance + 0.1 > 0.267)} of {len(uniform)} instances"):
        explainer(uniform, target)
    fine = uniform[distance < 0.1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(explainer(fine, target).gradients[:, 0], 100 * sign, rtol=0.01)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_lost_precision_does_not_reverse_slopes(uniform, n_classes):
    def model(X):  # the log-odds of class 1 are 2000 times the first feature, minus 1000
        scores = 1000 * X[:, 0] - 500
        p = softmax(np.column_stack([-scores, scores, -1000 + 0 * scores])[:, :n_classes], axis=1)
        return np.column_stack([1 - p[:, 1], p[:, 1]]) if n_classes == 2 else p

    with pytest.warns(UserWarning, match="more certain"):
        options = {"attribution": "gradient", "log_odds": True, "step": 0.1, "feature_range": (0, 1)}
        explainer = TExplainer(model, uniform, **options)
        slopes = explainer(uniform, target=1).gradients[:, 0]
    assert slopes.min() == 0
    assert slopes.max() < 2100
    np.testing.assert_allclose(slopes[np.abs(uniform[:, 0] - 0.35) < 0.05], 2000)  # log-odds from -600 to 0


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_averages_of_rounded_probabilities_are_not_extreme():
    X, y = load_breast_cancer(return_X_y=True)
    X = 10 * (X - X.mean(axis=0)) / X.std(axis=0)  # so that some predictions are extremely certain
    model = BaggingClassifier(LogisticRegression(max_iter=1000), 10, random_state=0).fit(X, y)
    p = model.predict_proba(X)
    assert (p == 0).any() and p[p > 0].min() < np.finfo(float).epsneg  # an average of 0 and of rounded numbers
    with pytest.warns(UserWarning, match="exactly 0 or 1"):
        log_odds = TExplainer(model, X, log_odds=True)(X, target=1).predictions
    scores = np.stack(
        [part.decision_function(X[:, f]) for part, f in zip(model, model.estimators_features_, strict=True)]
    )
    exact = logsumexp(log_expit(scores), axis=0) - logsumexp(log_expit(-scores), axis=0)
    assert (np.abs(log_odds) < np.abs(exact) + 3).all()


@pytest.mark.parametrize("n_rows", [12, 20, 40])
@pytest.mark.parametrize("code", [-999, 999])
def test_a_single_outlier_among_few_rows_changes_little(n_rows, code):
    data = np.random.default_rng(0).normal(size=(n_rows, 2))
    spoiled = data.copy()
    spoiled[np.abs(data[:, 0]).argmin(), 0] = code
    clean, with_outlier = (TExplainer(lambda X: np.tanh(X[:, 0]) + X[:, 1], d)(data).values for d in (data, spoiled))
    assert np.abs(with_outlier - clean).max() < 0.3


@pytest.mark.parametrize("n_rows", [1, 2, 3, 4, 50])
def test_binary_features_are_always_compared_at_0_and_1(n_rows):
    data = np.array([[0, 0.5], [1, 0.2], [0, 0.3], [1, 0.6]] * 13)[:n_rows]
    values = TExplainer(lambda X: 1.0 * (X[:, 0] > 0.9), data)(np.array([[0, 0.5], [1, 0.5]])).values
    np.testing.assert_allclose(values, [[-data[:, 0].mean(), 0], [1 - data[:, 0].mean(), 0]])


def test_one_outlier_changes_little():
    data = np.random.default_rng(0).normal(size=(500, 2))

    def model(X):
        return np.tanh(X[:, 0]) + X[:, 1]

    rows, spoiled = data[:20], np.vstack([data, [[1e6, 0.0]]])
    for attribution in ("taylor", "symmetric", "gradient"):
        clean, with_outlier = (TExplainer(model, d, attribution=attribution)(rows) for d in (data, spoiled))
        np.testing.assert_allclose(with_outlier.gradients, clean.gradients, atol=0.01)
        np.testing.assert_allclose(with_outlier.values, clean.values, atol=0.05)
        np.testing.assert_allclose(with_outlier.base_values, clean.base_values, atol=0.01)
    without_guard = TExplainer(model, spoiled, feature_range=(data.min(), 1e6))(rows)
    assert np.abs(without_guard.gradients[:, 0]).max() < 1e-4  # as if the feature had no effect


@pytest.mark.parametrize("attribution", ["symmetric", "taylor"])
@pytest.mark.parametrize("bounds", [None, (-5, 5)])
def test_linear_models_are_explained_exactly_despite_outliers(attribution, bounds):
    data = np.random.default_rng(0).normal(size=(100, 2))
    data[0, 0] = -999  # a code for a missing value
    explanation = TExplainer(lambda X: X @ [2.0, -1.0], data, attribution=attribution, feature_range=bounds)(data)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    np.testing.assert_allclose(explanation.gradients, np.tile([2.0, -1.0], (100, 1)))


@pytest.mark.parametrize("attribution", ["symmetric", "taylor", "gradient"])
def test_values_beyond_the_given_limits_are_moved_to_them(uniform, attribution):
    beyond = 3 * uniform - 1

    def explain(data):
        model = lambda X: X[:, 0] ** 2 * X[:, 1]  # noqa: E731
        return TExplainer(model, data, attribution=attribution, feature_range=(0, 1))(uniform)

    explanation, expected = explain(beyond), explain(np.clip(beyond, 0, 1))
    np.testing.assert_allclose(explanation.base_values, expected.base_values)
    np.testing.assert_allclose(explanation.values, expected.values)


def test_range_ignores_outliers_but_not_rare_values():
    random = np.random.default_rng(0)

    def used(column):
        return FeatureSpace(np.asarray(column, dtype=float)[:, None]).range[0]

    assert used(random.random(500)) > 0.99
    normal = random.normal(size=500)
    assert used(normal) == used([*normal, 1e6]) == used([*normal, 1e6, -999]) == np.ptp(normal)
    assert used(np.repeat([0, 1, 2, 3, 50], [900, 60, 25, 14, 1])) == 3
    for share in (0.2, 0.06, 0.051, 0.049, 0.03):  # features that are mostly 0
        k = int(share * 2000)
        assert 45 < used(np.concatenate([np.zeros(2000 - k), random.uniform(0, 100, k)])) <= 100
    mostly_zero = np.repeat([0, 1, 2, 500], [900, 60, 39, 1])
    assert used(mostly_zero) == used(mostly_zero + 1000) == 2
    assert used([0] * 999 + [1]) == 1
    assert used([3, 3, 3]) == 0
    amounts = np.concatenate([np.zeros(600), random.random(300), np.full(100, -999)])  # mostly 0, and a code
    assert used(amounts) == used(-amounts) < 1
    even = np.linspace(-1, 1, 101)  # nine tenths of them are between -0.9 and 0.9, so outliers begin at 9
    assert used([*even, 8.8]) == pytest.approx(9.8) and used([*even, 9.2]) == 2


def test_ends_of_the_range_are_typical_values():
    normal = np.random.default_rng(0).normal(size=500)
    for column in (normal, np.append(normal, 100), np.append(normal**3, [-1e3, 1e3])):
        space = FiniteDifferences(column[:, None])
        assert np.isin([column.min(), space.low[0], space.high[0], column.max()], space.values[0]).all()


def test_step_is_relative_to_the_bulk_of_the_data():
    random = np.random.default_rng(0)

    def spread(column, bounds=None):
        return FeatureSpace(np.asarray(column, dtype=float)[:, None], bounds=bounds).spread[0]

    assert spread(np.linspace(-1, 3, 1000)) == pytest.approx(4)
    for draw in (random.standard_normal, random.standard_exponential, lambda n: random.standard_t(3, n)):
        column = draw(100_000)
        # The step covers as much of a small sample as of a large one, although the extremes grow with the sample.
        assert spread(column[:300]) == pytest.approx(spread(column), rel=0.2)
        assert np.ptp(column) > 1.4 * np.ptp(column[:300])
        assert spread(column) < 0.6 * np.ptp(column)
    assert spread(random.normal(size=50), bounds=(-10, 10)) == 20
    assert spread([0] * 999 + [1]) == 1
    mostly_zero = [spread(np.concatenate([np.zeros(2000 - k), random.uniform(0, 100, k)])) for k in (90, 98, 102, 110)]
    assert min(mostly_zero) > 25


def test_a_full_step_reaches_both_ends_of_the_range():
    """Rounding must not keep a window just short of a jump at the first or the last value."""
    for low, high in np.sort(np.random.default_rng(0).normal(size=(100, 2))):
        options = {"data": [[low], [high]], "attribution": "gradient", "step": 1}
        for jump in (lambda X, low=low: X[:, 0] > low, lambda X, high=high: X[:, 0] >= high):
            np.testing.assert_allclose(TExplainer(lambda X, f=jump: 1.0 * f(X), **options)([[low], [high]]).values, 1)


def test_window_of_a_row_beyond_the_data_reaches_into_the_data(uniform):
    data = np.vstack([uniform, np.zeros(3), np.ones(3)])
    rows = np.array([[1.5, 0.5, 0.5], [-3.0, 0.5, 0.5]])
    step = 0.3 * FeatureSpace(data).spread[0]
    slopes = TExplainer(lambda X: X[:, 0] ** 2, data, attribution="gradient")(rows).gradients[:, 0]
    np.testing.assert_allclose(slopes, [1.5 + (1 - step), -3 + step])


def test_single_background_row_is_a_baseline(split, mlp):
    X_train, X_test, _ = split
    baseline = X_train.iloc[:1]
    explainer = TExplainer(mlp, baseline)
    explanation = explainer(X_test, target=1)
    base = explainer(baseline, target=1).predictions[0]
    np.testing.assert_allclose(explanation.base_values, base)
    of_baseline, of_x = pd.DataFrame(index=X_test.index), pd.DataFrame(index=X_test.index)
    for feature in X_test:
        changed = baseline.loc[baseline.index.repeat(len(X_test))].assign(**{feature: X_test[feature].to_numpy()})
        of_baseline[feature] = explainer(changed, target=1).predictions - base
        replaced = X_test.assign(**{feature: baseline[feature].iloc[0]})
        of_x[feature] = explanation.predictions - explainer(replaced, target=1).predictions
    mean, difference = (of_baseline + of_x) / 2, (of_baseline - of_x).abs()
    remainder = explanation.predictions - base - mean.sum(axis=1)
    np.testing.assert_allclose(explanation.remainder, remainder, atol=1e-9)
    expected = mean + difference.mul(remainder / difference.sum(axis=1), axis=0)
    np.testing.assert_allclose(explanation.values, expected, atol=1e-9)


@pytest.mark.parametrize(
    ("model", "is_equal"),
    [
        (lambda X: np.prod(1 + X, axis=1), True),  # the features support each other
        (lambda X: 1 - np.exp(-X.sum(axis=1)), True),  # or replace each other
        (lambda X: X[:, 0] * X[:, 1] * X[:, 2] - X[:, 1] * X[:, 2], False),
    ],
)
def test_a_single_background_row_gives_the_attributions_of_appley(uniform, model, is_equal):
    """Only if the difference between both effects has the same sign for all features (equations 4 to 10 there)."""
    baseline = np.zeros(3)
    alone, last = np.empty(uniform.shape), np.empty(uniform.shape)
    for i in range(3):
        only, without = np.tile(baseline, (len(uniform), 1)), uniform.copy()
        only[:, i], without[:, i] = uniform[:, i], baseline[i]
        alone[:, i], last[:, i] = model(only) - model(baseline[None]), model(uniform) - model(without)
    share = (last - alone) / np.abs(last - alone).sum(axis=1, keepdims=True)
    weight = share + (1 - share.sum(axis=1, keepdims=True)) * np.abs(share)
    joint = model(uniform) - model(baseline[None]) - alone.sum(axis=1)
    values = TExplainer(model, baseline[None])(uniform).values
    assert np.allclose(values, alone + weight * joint[:, None], atol=1e-9) == is_equal


@pytest.mark.parametrize("batch_size", [30, 10_000])
def test_average_effects_beyond_the_data_are_measured(uniform, batch_size):
    """If only two features interact, the mean of both effects is the exact SHAP value, however far away the values."""

    def model(X):
        return np.column_stack([X[:, 0] ** 2 * X[:, 1] + 3 * X[:, 2], -X[:, 0]])

    data, rows = uniform[:60].round(1), np.array([[5, 1, 0.5], [-3, 2, 9], [0.5, 0.3, 0.5]])
    explanation = TExplainer(model, data, step=1, background_rows=60, batch_size=batch_size)(rows, target=[0, 0, 1])
    exact = [shapley_values(lambda X, k=k: model(X)[:, k], data, rows[[i]])[0] for i, k in enumerate((0, 0, 1))]
    np.testing.assert_allclose(explanation.values, exact, atol=0.05 * np.abs(exact).max())
    np.testing.assert_allclose(explanation.values[:, 2], np.array(exact)[:, 2], atol=1e-9)


@pytest.mark.parametrize("bounds", [(1, 0), (0, np.inf), (np.nan, 1), ([0, 0, 1], [1, 1, 0])])
def test_feature_range_must_be_finite_and_ordered(uniform, bounds):
    with pytest.raises(ValueError, match="feature_range must be"):
        TExplainer(lambda X: X[:, 0], uniform, feature_range=bounds)


def test_feature_range_must_fit_to_the_data(uniform):
    with pytest.raises(ValueError, match=r"half of the values of \['x0', 'x2'\] are outside feature_range"):
        TExplainer(lambda X: X[:, 0], uniform * [100, 1, -100], feature_range=(0, 1))


def test_pairwise_interactions_are_explained_exactly(uniform):
    def quadratic(X):
        return X @ [1.0, -2.0, 0.0] + 3 * X[:, 0] ** 2 - X[:, 2] ** 2 + 4 * X[:, 0] * X[:, 1] - X[:, 1] * X[:, 2]

    def of_binary_features(X):
        a, b, c = (X > 0.5).T
        return 2 * (a ^ b) - (b | c) + 3.0 * c

    def check(model, data, atol=1e-9, **options):
        explanation = TExplainer(model, data, background_rows=len(data), **options)(data[:20])
        np.testing.assert_allclose(explanation.values, shapley_values(model, data, data[:20]), atol=atol)
        np.testing.assert_allclose(explanation.reconstruction, model(data[:20]), atol=3 * atol)

    # Exactly, if the windows cover all values and if there are few enough to measure the average effect of each.
    check(quadratic, uniform.round(1), step=1, feature_range=(0, 1))
    check(quadratic, uniform, step=1, feature_range=(0, 1), atol=0.02)
    for step in (0.01, 0.3, 1):
        check(of_binary_features, np.random.default_rng(1).integers(0, 2, (120, 3)).astype(float), step=step)
    taylor = TExplainer(quadratic, uniform, attribution="taylor")(uniform)
    assert taylor.remainder is None
    assert np.abs(taylor.reconstruction - taylor.predictions).mean() > 0.1


@pytest.mark.parametrize("further_values", [0, 1, 4])
def test_attributions_are_the_mean_of_two_points_of_view(uniform, further_values):
    def model(X):
        return np.sin(5 * X[:, 0]) * np.exp(X[:, 1]) + X[:, 1] * X[:, 2]

    data, step = uniform.round(1), 0.2
    options = {"step": step, "further_values": further_values, "feature_range": (0, 1)}
    explanation = TExplainer(model, data, background_rows=len(data), **options)(data[:20])
    for x, values, remainder in zip(data[:20], explanation.values, explanation.remainder, strict=True):
        effects = []
        for i in range(3):

            def with_value(rows, v, i=i):
                rows = np.array(np.broadcast_to(rows, (len(v), 3)))
                rows[:, i] = v
                return model(rows)

            def average(v, i=i, with_value=with_value):
                return np.array([with_value(data, np.full(len(data), w)).mean() for w in v])

            # The rows get the value of x.
            of_rows = average([x[i]])[0] - model(data).mean()
            # x gets the values of the rows. How it differs from them is known at some points only.
            ordered = np.sort(data[:, i])
            known = {min(max(x[i] - step, 0), ordered[99]), x[i], max(min(x[i] + step, 1), ordered[99])}
            for k in range(further_values):  # what the middle of each of so many equal parts of the rows is closest to
                known.add(round(np.quantile(ordered, (k + 0.5) / further_values) - 1e-9, 1))
            known = sorted(known)
            special = np.interp(data[:, i], known, with_value(x, known) - average(known))
            of_x = model(x[None])[0] - np.mean(average(data[:, i]) + special)
            effects.append([of_rows, of_x])
        mean, difference = np.mean(effects, axis=1), np.abs(np.diff(effects, axis=1))[:, 0]
        assert remainder == pytest.approx(model(x[None])[0] - model(data).mean() - mean.sum(), abs=1e-9)
        np.testing.assert_allclose(values, mean + difference / difference.sum() * remainder, atol=1e-9)


@pytest.mark.parametrize("step", [0.03, 0.3])
def test_features_that_do_not_interact_are_explained_correctly(step):
    random = np.random.default_rng(0)
    count = random.choice(5, 1000, p=[0.8, 0.1, 0.05, 0.03, 0.02])
    mostly_zero = np.where(random.random(1000) < 0.9, 0, random.exponential(1000, 1000))
    data = np.column_stack([random.random(1000), random.lognormal(0, 1.5, 1000), count, mostly_zero])
    effects = [
        lambda x: -30 * (x - 0.5) ** 2,  # highest in the middle of the range
        lambda x: np.log1p(x),
        lambda x: 3.0 * (x == 4),  # only the highest value matters, which is rare
        lambda x: 2.0 * (x > 0),  # any value but the most frequent one
    ]
    rows = np.vstack([data[:200], data[data.argmax(axis=0)], data[count == 4]])
    values = TExplainer(lambda X: sum(f(x) for f, x in zip(effects, X.T, strict=True)), data, step=step)(rows).values
    for f, x, column, value in zip(effects, rows.T, data.T, values.T, strict=True):
        exact = f(x) - f(column).mean()
        np.testing.assert_allclose(value, exact, atol=0.05 * np.abs(exact).max())


def test_both_sides_of_a_window_count_for_themselves():
    def model(X):  # the first feature matters only above 0.5, and only together with the second one
        return np.maximum(X[:, 0] - 0.5, 0) * X[:, 1]

    data = np.column_stack([np.tile(np.linspace(0, 1, 11), 2), np.repeat([0, 1], 11)])
    explainer = TExplainer(model, data, step=1, feature_range=(0, 1))
    # Half of the rows react as the instance, so three quarters of the effect at (0.5, 1) belong to the first feature.
    np.testing.assert_allclose(explainer([0.5, 1]).values[0, 0], -0.75 * np.maximum(data[:, 0] - 0.5, 0).mean())


def test_background_is_explained_by_0_on_average(split, mlp):
    X_train = split[0]
    values = TExplainer(mlp, X_train, background_rows=len(X_train))(X_train, target=1).values
    assert np.abs(values).mean() > 0.5
    assert np.abs(values.mean(axis=0)).max() < 0.1  # 0 for exact SHAP values


def test_coding_of_groups_does_not_matter(uniform):
    arm = np.resize([0.0, 1.0], len(uniform))  # equally frequent

    def model(X):
        return 2 * X[:, 0] * X[:, 1] + X[:, 2]

    data, options = np.column_stack([uniform[:, 0], arm, uniform[:, 1]]), {"background_rows": len(uniform)}
    other = data * [1, -1, 1] + [0, 1, 0]
    expected = TExplainer(model, data, **options)(data).values
    values = TExplainer(lambda X: model(X * [1, -1, 1] + [0, 1, 0]), other, **options)(other).values
    np.testing.assert_allclose(values, expected, atol=1e-12)


def test_background_rows_limit_the_number_of_predictions(uniform):
    calls = []

    def model(X):
        calls.append(len(X))
        return X[:, 0] ** 2

    data = np.column_stack([uniform[:, 0], np.resize([0, 1], len(uniform)), np.resize([0, 1, 7], len(uniform))])
    n_values = len(typical_values(uniform[:, :1])[0]) + 2 + 3
    assert n_values <= 25
    for rows, used in ((1, 1), (10, 10), (1000, 200)):
        calls.clear()
        explainer = TExplainer(model, data, background_rows=rows)
        assert sum(calls) == 200 + n_values * used
        calls.clear()
        assert np.isfinite(explainer(data[:5]).values).all()
        # Five known rows, and further values, if there are more than two.
        assert sum(calls) == 5 + 5 * (1 + 2 * 3 + 4 + 3)
    with pytest.raises(ValueError, match="background_rows must be positive"):
        TExplainer(model, uniform, background_rows=0)
    with pytest.raises(ValueError, match="further_values must not be negative"):
        TExplainer(model, uniform, further_values=-1)
    for attribution in ("taylor", "gradient"):
        calls.clear()
        explainer = TExplainer(model, data, attribution=attribution)
        assert sum(calls) == 200
        explainer(data[:5])
        assert sum(calls) == 200 + 5 + 5 * (1 + 2 * 3)


class SlowModel:
    """It takes no time, but moves the clock."""

    def __init__(self, monkeypatch, per_row, per_call=0.0, first_call=0.0):
        self.per_row, self.per_call, self.first_call, self.now = per_row, per_call, first_call, 0.0
        monkeypatch.setattr("texplainer._timing.perf_counter", lambda: self.now)

    def __call__(self, X):
        self.now += self.per_row * len(X) + self.per_call + self.first_call
        self.first_call = 0
        return X[:, 0]

    def with_probabilities(self):
        """The same as a classifier, which is also asked for its scores."""
        return SimpleNamespace(predict_proba=lambda X: expit(np.outer(self(X), [-1, 1])), decision_function=self)


@pytest.mark.parametrize(
    "size, per_row, options, seconds, remedy",
    [
        ((100, 10), 0.1, {"background_rows": 20}, 10, "fewer background_rows or typical_values"),  # after the data
        ((1000, 30), 0.003, {}, 33, "fewer background_rows or typical_values"),  # after 10,000 changes, which tell more
        ((40_000, 3), 0.004, {}, 80, "a sample as data"),  # after two of five batches
        ((40_000, 3), 0.006, {"attribution": "taylor"}, 120, "a sample as data"),
    ],
)
def test_a_long_creation_is_announced_early(monkeypatch, size, per_row, options, seconds, remedy):
    data = np.random.default_rng(0).random(size)
    model = SlowModel(monkeypatch, per_row)
    with warnings.catch_warnings(), pytest.raises(UserWarning):
        warnings.simplefilter("error")
        TExplainer(model, data, **options)
    assert model.now == pytest.approx(seconds)
    model = SlowModel(monkeypatch, per_row)
    with pytest.warns(UserWarning, match=f"^Creating this explainer .* It takes less time with {remedy}") as record:
        explainer = TExplainer(model, data, **options)
    assert [warning.filename for warning in record] == [__file__]
    assert f"about {model.now / 60:.0f} minutes" in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(data[:1000])


def test_the_message_about_time_points_to_the_caller_wherever_it_comes_from(monkeypatch):
    model = SlowModel(monkeypatch, 0.0085).with_probabilities()  # the scores are the second call
    with pytest.warns(UserWarning, match="from the first 18,000 of") as record:
        TExplainer(model, np.random.default_rng(0).random((9000, 10)))
    assert [warning.filename for warning in record] == [__file__]


def test_the_message_about_time_knows_the_number_of_predictions(monkeypatch):
    """One-hot columns are only measured with a 1, and features with gaps also without a value."""
    data = np.column_stack([np.eye(4)[np.arange(100) % 4], np.arange(100) % 2, np.arange(100) % 7])
    data[:5, 4:] = np.nan
    model, n_predictions = SlowModel(monkeypatch, 0.1), 100 + 100 * (4 * 1 + 3 + 8)
    with pytest.warns(UserWarning, match=f"of {n_predictions:,} predictions"):
        TExplainer(model, data, categorical_features=[[0, 1, 2, 3]])
    assert model.now == pytest.approx(0.1 * n_predictions)


def test_a_slow_start_is_mentioned_if_only_the_first_call_is_known(monkeypatch):
    """Whether the others are as slow, only the next one could tell. It would take 5 minutes then."""
    data = np.random.default_rng(0).random((1000, 30))
    model = SlowModel(monkeypatch, per_row=1e-5, first_call=3)
    with pytest.warns(UserWarning, match="predictions, unless the model only needed so long to start. It takes less"):
        TExplainer(model, data[:100])
    assert model.now < 4
    with pytest.warns(UserWarning, match="from the first 11,000 of [0-9,]+ predictions. It takes less"):
        TExplainer(SlowModel(monkeypatch, per_row=0.003), data)


@pytest.mark.parametrize("size", [(50, 30), (300, 30), (12_000, 3)])
@pytest.mark.parametrize(
    "times", [{"per_row": 0.0009}, {"per_row": 0, "per_call": 1}, {"per_row": 0, "per_call": 0.1, "first_call": 2.5}]
)
def test_an_ordinary_creation_is_not_announced(monkeypatch, size, times):
    """Even if the first call takes a while, or every call, however few rows it gets."""
    model = SlowModel(monkeypatch, **times)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TExplainer(model, np.random.default_rng(0).random(size))
    assert 2 < model.now < 90


def test_only_typical_calls_tell_how_long_all_predictions_take(monkeypatch):
    """Neither the first one, nor one for a few outliers, nor what happens between two calls."""
    model = SlowModel(monkeypatch, per_row=1e-5, per_call=0.1, first_call=5)

    def slow_choice(*args):
        model.now += 60
        return representative_rows(*args)

    monkeypatch.setattr("texplainer.explainer.representative_rows", slow_choice)
    data = np.random.default_rng(0).random((1000, 60))
    data[0] = 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TExplainer(model, data)
    assert model.now < 70


def test_attributions_are_exact_if_features_interact_in_pairs_and_all_values_are_tried():
    random = np.random.default_rng(0)
    data = np.column_stack([random.integers(0, 6, 60), random.choice([-3, 0, 1, 7], 60), random.random(60).round(1)])

    def model(X):
        return 1.0 * (X[:, 0] > 3) * (X[:, 1] > 0) + (X[:, 1] > 1) * (X[:, 2] > 0.7) - (X[:, 0] < 2) * (X[:, 2] < 0.4)

    exact = shapley_values(model, data, data)
    errors = []
    for further_values in (0, 4, 8, 11):
        explanation = TExplainer(model, data, further_values=further_values)(data)
        errors.append(np.abs(explanation.values - exact).sum() / np.abs(exact).sum())
    assert errors[0] > 2 * errors[1] > 4 * errors[2]
    assert errors[3] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(explanation.remainder, 0, atol=1e-9)


@pytest.mark.parametrize("n_rows", [1, 2, 3, 4])
def test_attributions_are_exact_for_very_few_rows(n_rows):
    data = np.array([[1.0, 10.0], [2.0, 30.0], [2.0, 10.0], [1.0, 30.0]])[:n_rows]

    def product(X):
        return X[:, 0] * X[:, 1]

    np.testing.assert_allclose(TExplainer(product, data)(data).values, shapley_values(product, data, data), atol=1e-12)


def test_all_values_are_tried_if_there_are_not_more_than_asked_for():
    data = np.repeat([1.0, 2.0, 3.0, 4.0], [30, 2, 2, 2])[:, None]
    np.testing.assert_array_equal(FiniteDifferences(data, further_values=4).further[1], [1, 2, 3, 4])


def test_equal_distances_to_further_values_do_not_depend_on_units():
    """The middle of an equal part of the data can be between two of its values. Rounding errors must not decide."""
    data = np.repeat(np.arange(8.0), 2)[:, None]  # the middle of all is 3.5
    for scale in np.random.default_rng(0).lognormal(0, 3, 200):
        space = FiniteDifferences(data * scale, further_values=3)
        np.testing.assert_allclose(space.further[1] / scale, [1, 3, 6])


def test_many_instances_are_explained_in_parts(split, mlp, monkeypatch):
    X_train, X_test, _ = split
    explainer = TExplainer(mlp, X_train)
    at_once = explainer(X_test)
    monkeypatch.setattr("texplainer.explainer._CELLS_AT_ONCE", 7 * X_test.shape[1])
    in_parts = explainer(X_test)
    for name in ("values", "gradients", "remainder", "predictions", "base_values"):
        np.testing.assert_allclose(getattr(in_parts, name), getattr(at_once, name), atol=1e-12)
    monkeypatch.setattr("texplainer.explainer._CELLS_AT_ONCE", 1)  # less than one instance
    np.testing.assert_allclose(explainer(X_test[:3]).values, at_once.values[:3], atol=1e-12)


def test_many_categories_do_not_take_much_memory(monkeypatch):
    data = np.column_stack([np.arange(500) % 100, np.linspace(0, 1, 500)])
    explainer = TExplainer(lambda X: X.sum(axis=1), data, categorical_features=[[0]])
    monkeypatch.setattr("texplainer.explainer._CELLS_AT_ONCE", 10_000)
    sizes, windows = [], explainer._space.windows

    def counted(model, X, *args, **options):
        sizes.append(X.shape[1] * len(X) + X.shape[0] * 100)
        return windows(model, X, *args, **options)

    monkeypatch.setattr(explainer._space, "windows", counted)
    explainer(data)
    assert len(sizes) > 1 and max(sizes) <= 10_000


def test_typical_values():
    random = np.random.default_rng(0)
    few, many = typical_values(np.column_stack([np.resize(np.arange(20), 25), np.arange(25)]))
    np.testing.assert_array_equal(few, np.arange(20))
    assert len(many) <= 20
    twice = np.repeat(np.arange(30.0), 2)[:, None]
    assert len(typical_values(twice)[0]) == 30 and len(typical_values(twice[1:])[0]) <= 20
    tail = random.lognormal(0, 2, 5000)
    [values] = typical_values(tail[:, None])
    quantiles = np.quantile(tail, np.linspace(0, 1, 10), method="nearest")
    evenly_spaced = [min(tail, key=lambda v: abs(v - at)) for at in np.linspace(tail.min(), tail.max(), 12)]
    np.testing.assert_array_equal(values, np.unique([*quantiles, *evenly_spaced]))
    # The values next to frequent ones are always among them.
    for n_zeros, others in ((600, random.normal(size=1000)), (9000, random.random(1000)), (9000, -random.random(1000))):
        [values] = typical_values(np.concatenate([np.zeros(n_zeros), others])[:, None])
        assert 0 in values and len(values) <= 23
        assert np.isin(np.quantile(others, np.linspace(0, 1, 10), method="nearest"), values).all()
        assert not (others < 0).any() or others[others < 0].max() in values
        assert not (others > 0).any() or others[others > 0].min() in values


@pytest.mark.parametrize("options, n_values", [({}, 250), ({"typical_values": 20}, 70), ({"typical_values": 4}, 38)])
def test_the_number_of_typical_values_limits_the_number_of_predictions(options, n_values):
    """Also if values repeat. All categories are measured in any case."""
    data, calls = np.column_stack([np.linspace(0, 1, 1000) ** 2, np.arange(1000) % 200, np.arange(1000) % 30]), []

    def model(X):
        calls.append(len(X))
        return 2 * X[:, 0] - X[:, 1] + 5 * (X[:, 2] == 7)

    explainer = TExplainer(model, data, categorical_features=[[2]], background_rows=10, **options)
    assert (sum(calls) - 1000) / 10 == pytest.approx(n_values, abs=3)
    exact = np.column_stack([2 * data[:, 0], -data[:, 1], 5 * (data[:, 2] == 7)])
    np.testing.assert_allclose(explainer(data).values, exact - exact.mean(axis=0), atol=1e-9)
    with pytest.raises(ValueError, match="typical_values must be at least 4"):
        TExplainer(model, data, typical_values=3)


@pytest.mark.parametrize(
    "sizes, complete",
    [
        ([1000], [True]),
        ([1001], [False]),
        ([500, 5, 300, 100, 300], [False, True, True, True, True]),  # those with few values go first
        ([400, 300, 400], [False, True, False]),  # and the order of the columns does not matter
        ([50] * 21, [True] * 21),  # up to 50 per column
        ([51] * 21, [False] * 21),
    ],
)
def test_values_that_repeat_are_typical_if_there_are_few_in_total(sizes, complete):
    data = np.column_stack([np.resize(np.arange(size), 2002) for size in sizes])
    typical = typical_values(data)
    assert [len(values) == size for values, size in zip(typical, sizes, strict=True)] == complete
    assert all(is_complete or len(values) <= 20 for values, is_complete in zip(typical, complete, strict=True))


@pytest.mark.parametrize("weights", [[0, 0, 0], [1, 0, 0], [1, 2, 3], [100, 10, 1]])
def test_representative_rows(weights):
    axis = np.arange(10.0)
    grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    outputs = grid @ np.array(weights, dtype=float)[:, None]
    chosen = grid[representative_rows(grid, outputs, 100)]
    assert len(np.unique(chosen, axis=0)) == 100
    np.testing.assert_allclose(chosen.mean(axis=0), 4.5, atol=0.5)
    # The columns of the grid are independent. Those of every tenth row would be the same.
    assert np.abs(np.corrcoef(chosen.T) - np.eye(3)).max() < 0.2
    order = np.random.default_rng(0).permutation(1000)
    np.testing.assert_array_equal(grid[order][representative_rows(grid[order], outputs[order], 100)], chosen)
    assert sorted(representative_rows(grid, outputs, 5000)) == list(range(1000))


def test_units_and_rounding_errors_do_not_decide_which_rows_represent_the_others():
    random = np.random.default_rng(0)
    data = random.normal(size=(400, 4))
    outputs = data[:, :1].round()
    rounded = outputs * (1 + 1e-15 * random.normal(size=outputs.shape))
    chosen = representative_rows(data * [1e-6, 1, 7, 1e5], rounded, 50)
    np.testing.assert_array_equal(chosen, representative_rows(data, outputs, 50))


@pytest.mark.parametrize("n_outputs", [1, 2, 3, 4])
def test_numbers_of_the_classes_do_not_decide_which_rows_represent_the_others(n_outputs):
    """Nor does the sign of a single output, even if many rows are equal in some way."""
    random = np.random.default_rng(0)
    for n_features in 50 * [1, 3]:
        data = random.integers(0, 3, (90, n_features)).astype(float)  # up to 3 or 27 different rows
        outputs = random.integers(0, 3, (27, n_outputs))[(data @ 3 ** np.arange(n_features)).astype(int)] / 2
        chosen = data[representative_rows(data, outputs, 20)]
        for order in permutations(range(n_outputs)):
            other = outputs[:, order] if n_outputs > 1 else 7 - outputs
            np.testing.assert_array_equal(data[representative_rows(data, other, 20)], chosen)


def test_missing_values_do_not_hide_how_the_rows_differ():
    """They count like the lowest value then."""
    data = np.random.default_rng(0).normal(size=(300, 3))
    outputs = 1.0 * (data[:, :1] > 0)  # many rows have the same output
    data[::4, 1] = np.nan
    filled = np.where(np.isnan(data), np.nanmin(data, axis=0), data)
    np.testing.assert_array_equal(representative_rows(data, outputs, 50), representative_rows(filled, outputs, 50))


def test_an_outlier_does_not_hide_how_the_other_rows_differ():
    data = np.random.default_rng(0).normal(size=(300, 3))
    data[0] = 1e9
    outputs = 1.0 * (data[:, :1] > 0)  # many rows have the same output
    chosen = representative_rows(data, outputs, 50)
    np.testing.assert_array_equal(representative_rows(data[:, [2, 0, 1]], outputs, 50), chosen)


@pytest.mark.parametrize("largest", [1e3, 1e300])
def test_rows_with_unusually_large_outputs_are_represented_like_the_others(largest):
    data = np.random.default_rng(0).normal(size=(1000, 2))
    outputs = data[:, :1].copy()
    unusual = np.arange(1000) < 40
    outputs[unusual] = np.geomspace(largest / 100, largest, 40)[:, None]
    chosen = representative_rows(data, outputs, 100)
    order = outputs[np.sort(chosen[unusual[chosen]]), 0]  # four rows, one of each ten
    np.testing.assert_array_equal(np.searchsorted(outputs[:40, 0], order) // 10, range(4))


def test_representative_rows_represent_the_predictions():
    random = np.random.default_rng(0)
    data = random.normal(size=(5000, 20))
    p = 1 / (1 + np.exp(-3 - 5 * data[:, :1]))  # a class with a share of 28 %
    chosen = representative_rows(data, np.hstack([1 - p, p]), 100)
    np.testing.assert_allclose(np.mean(p[chosen] > 0.5), np.mean(p > 0.5), atol=0.011)
    np.testing.assert_allclose(p[chosen].mean(), p.mean(), atol=0.005)  # the standard error of 100 random rows is 0.04


def test_short_windows_do_not_inflate_attributions():
    data = 1 - np.linspace(0, 1, 201)[:, None] ** 2  # dense below 1, where the output changes suddenly
    values = TExplainer(lambda X: 1.0 * (X[:, 0] > 1 - 1e-5), data, background_rows=201)(np.array([[1.2], [1.0]]))
    assert np.abs(values.values).max() < 1


@pytest.mark.parametrize("bounds", [None, (0, 1)])
@pytest.mark.parametrize("noise", [0, 1e-16])  # as in the sum of shares, which is not always exactly 1
def test_constant_features_count_in_full(uniform, bounds, noise):
    data = uniform.copy()
    data[:, 1] = 0.5 + noise * np.arange(len(data))
    explanation = TExplainer(lambda X: X[:, 0] + 3 * X[:, 1], data, feature_range=bounds)(uniform)
    np.testing.assert_allclose(explanation.values[:, 1], 3 * (uniform[:, 1] - 0.5), atol=1e-12)


@pytest.mark.parametrize("dropped", [None, 0, 1])
def test_model_only_sees_values_that_occur(dropped):
    X, y = make_categorical(150, n_categories=3, p=0.8, random_state=0)
    categories = list(X.columns[:3])
    X["ordinal"] = np.resize([1, 2, 7], len(X))
    if dropped is not None:
        X = X.drop(columns=categories.pop(dropped))
    seen = []

    def model(rows):
        seen.append(rows)
        return rows.sum(axis=1)

    TExplainer(model, X, categorical_features=[categories])(X.iloc[:5])
    rows = pd.concat(seen)
    assert rows[categories].isin([0, 1]).all().all() and rows["ordinal"].isin([1, 2, 7]).all()
    assert rows[categories].sum(axis=1).between(1 if dropped is None else 0, 1).all()


def test_categories_that_never_occur_are_compared_like_others(uniform):
    data = np.column_stack([np.eye(3)[np.resize([0, 1], len(uniform))], uniform[:, 0]])
    options = {"categorical_features": [[0, 1, 2]], "background_rows": len(data), "step": 1}
    explainer = TExplainer(lambda X: X[:, 0] + X[:, 2] * X[:, 3], data, **options)
    effect = explainer(np.array([[0, 0, 1, 0.9]])).values[0, :3].sum()  # relative to the average category, worth 0.5
    np.testing.assert_allclose(effect, ((0.9 - 0.5) + (data[:, 3].mean() - 0.5)) / 2)


def test_attributions_far_from_the_average_are_plausible(uniform):
    def model(X):
        return 1.0 * (X[:, 0] > 0.5)

    beyond = np.array([[2, 0.5, 0.5], [1e6, 0.5, 0.5], [-999, 0.5, 0.5]])
    average = model(uniform).mean()
    values = TExplainer(model, uniform)(beyond).values
    np.testing.assert_allclose(values, [[1 - average, 0, 0], [1 - average, 0, 0], [-average, 0, 0]], atol=0.03)

    long_tail = np.exp(1.5 * np.random.default_rng(0).normal(size=(2000, 1)))  # from 0.01 to 200, with a mean of 3
    values = TExplainer(lambda X: np.tanh(X[:, 0]), long_tail)(long_tail).values
    np.testing.assert_allclose(values, np.tanh(long_tail) - np.tanh(long_tail).mean(), atol=0.06)
    in_other_units = TExplainer(lambda X: np.sqrt(1000 * X[:, 0]), long_tail / 1000)(long_tail / 1000).values
    np.testing.assert_allclose(in_other_units, TExplainer(lambda X: np.sqrt(X[:, 0]), long_tail)(long_tail).values)


def test_what_happens_beyond_the_data_counts_in_full(uniform):
    def model(X):
        return X[:, 0] + X[:, 1] * X[:, 2] + np.maximum(X[:, 0] - 1, 0) ** 2

    explainer, highest = TExplainer(model, uniform, step=1), uniform.max(axis=0)
    beyond, inside = np.array([[3, 0.4, 0.9]]), np.array([[highest[0], 0.4, 0.9]])
    difference = explainer(beyond).values - explainer(inside).values
    np.testing.assert_allclose(difference, [[(model(beyond) - model(inside))[0], 0, 0]], atol=1e-3)


def test_outliers_are_compared_like_other_rows(uniform):
    data = uniform.copy()
    data[:4, 0] = 1000

    def model(X):
        return 5.0 * (X[:, 0] > 100) + X[:, 1]

    explanation = TExplainer(model, data)(data)
    np.testing.assert_allclose(explanation.base_values, model(data).mean())
    np.testing.assert_allclose(explanation.values[:, 0], 5.0 * (data[:, 0] > 100) - 5 * 4 / 200, atol=1e-9)


def test_rare_codes(uniform):
    data = uniform.copy()
    data[:6, 0] = -999  # for a missing value, say

    def model(X):  # the second feature matters only if the first one is missing
        return 4.0 * (X[:, 0] < -100) * X[:, 1] + np.maximum(X[:, 0], 0)

    rows = np.array([[-999, 0.95, 0.5], [-999, 0.05, 0.5], [0.5, 0.5, 0.5]])
    values = TExplainer(model, data, background_rows=len(data))(rows).values
    np.testing.assert_allclose(values, shapley_values(model, data, rows), atol=0.2)


@pytest.mark.parametrize("share, is_outlier", [(0.02, True), (0.2, True), (0.45, True), (0.6, False)])
def test_codes_that_many_rows_have(uniform, share, is_outlier):
    """A code for missing values must not stretch the windows, or the model would get values that never occur."""
    data = np.concatenate([uniform[:100], uniform[:100, ::-1]])
    data[: int(share * 200), 0] = -999
    seen = []

    def model(X):
        seen.append(np.unique(X[:, 0]))
        return np.where(X[:, 0] == -999, 1, 2 * X[:, 0]) * (1 + X[:, 1])

    explainer = TExplainer(model, data, background_rows=200)
    assert (explainer._space.low[0] >= 0) == is_outlier
    rows = np.array([[-999, 0.9, 0.5], [0.8, 0.2, 0.5]])
    seen.clear()
    explanation = explainer(rows)
    if is_outlier:
        assert not any(((-999 < values) & (values < 0)).any() for values in seen)
        np.testing.assert_allclose(explanation.values, shapley_values(model, data, rows), atol=0.05)


@pytest.mark.parametrize("further_values", [0, 4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_the_size_of_a_code_does_not_matter(uniform, sign, further_values):
    """The empty cells of a map can have the value -3.4e38, for example."""

    def model(X):
        return np.where(np.abs(X[:, 0]) > 100, 0.2, X[:, 0]) * np.sin(3 * X[:, 1])

    def attributions(code):
        data = uniform.copy()
        data[::10, 0] = sign * code
        return TExplainer(model, data, further_values=further_values)(uniform[1:9]).values

    for code in (1e6, 1e10, 1e20, 3.4e38, 1e300):
        np.testing.assert_allclose(attributions(code), attributions(999), atol=1e-6)


def test_rare_codes_are_not_combined_with_other_instances(uniform):
    data, seen = np.column_stack([np.resize([0.0, 1.0, 2.0, 3.0], 200), uniform[:, 0]]), []
    data[:4, 0] = 999

    def model(X):
        seen.append(X[:, 0].max())
        return X.sum(axis=1)

    explainer = TExplainer(model, data)
    assert max(seen) == 999  # how the predictions for average rows change
    seen.clear()
    explainer(data[4:])
    assert max(seen[1:]) == 3  # the first call also predicts known rows as they are


def test_rare_values_of_binary_features(uniform):
    data = uniform.copy()
    data[:, 0] = np.resize([0] * 19 + [1], len(data))
    explainer = TExplainer(lambda X: X[:, 0] * X[:, 1], data, step=1, background_rows=200)
    values = explainer(np.array([[1, 0.9, 0]])).values
    np.testing.assert_allclose(values[0, 0], np.mean((1 - data[:, 0]) * (0.9 + data[:, 1]) / 2))


@pytest.mark.filterwarnings("ignore:X does not have valid feature names")
def test_results_do_not_change_with_the_data_of_the_caller(split, mlp):
    X_train, X_test, _ = split
    background, rows = X_train.to_numpy(copy=True), X_test.to_numpy(copy=True)
    explainer = TExplainer(mlp, background)
    explanation = explainer(rows)
    data, values = rows.copy(), explanation.values.copy()
    background[:], rows[:] = 0, 0
    np.testing.assert_array_equal(explanation.data, data)
    np.testing.assert_array_equal(explainer(data).values, values)


def test_input_types(split, mlp):
    X_train, X_test, _ = split
    explainer = TExplainer(mlp, X_train)
    expected = explainer(X_test)
    assert list(expected.index) == list(X_test.index)
    np.testing.assert_array_equal(explainer(X_test[X_test.columns[::-1]]).values, expected.values)
    np.testing.assert_array_equal(explainer(X_test.to_numpy()).values, expected.values)
    # A single row is matched by name, too.
    np.testing.assert_allclose(explainer(X_test.iloc[0][::-1]).values, expected.values[:1])
    np.testing.assert_allclose(explainer(X_test.to_numpy()[0]).values, expected.values[:1])


def test_integer_and_boolean_columns():
    data = pd.DataFrame({"flag": [True, False] * 20, "count": [1, 2, 3, 4] * 10, 7: np.linspace(0, 1, 40)})

    def model(X):
        return X["flag"] + 2 * X["count"] - 3 * X[7]

    np.testing.assert_allclose(TExplainer(model, data)(data.iloc[:3]).gradients, np.tile([1, 2, -3], (3, 1)))


def test_sparse_data(uniform):
    def model(X):
        return X[:, 0]

    expected = TExplainer(model, uniform)(uniform[:3]).values
    np.testing.assert_array_equal(TExplainer(model, csr_matrix(uniform))(csr_matrix(uniform[:3])).values, expected)


@pytest.mark.parametrize("convert", [np.asarray, pd.DataFrame])
def test_models_may_change_their_input(uniform, convert):
    def polite(X):
        return np.asarray(X)[:, 0] * np.asarray(X)[:, 1]

    def rude(X):
        X /= 2
        return 4 * polite(X)

    data = convert(uniform.copy())
    expected = TExplainer(polite, data)(data[:3]).values
    np.testing.assert_allclose(TExplainer(rude, data)(data[:3]).values, expected)
    np.testing.assert_array_equal(data, uniform)


def test_a_regressor_with_several_outputs_needs_a_target(uniform):
    model = LinearRegression().fit(uniform, uniform[:, :2])
    explainer = TExplainer(model, uniform)
    with pytest.raises(ValueError, match="2 quantities"):
        explainer(uniform[:3])
    np.testing.assert_allclose(explainer(uniform[:3], target=1).predictions, uniform[:3, 1])


def test_data_frames_of_other_libraries_are_converted(uniform):
    class Table:  # as those of Polars or PyArrow
        def __init__(self, frame):
            self.frame = frame

        def to_pandas(self):
            return self.frame

    data = pd.DataFrame(uniform, columns=["a", "b", "c"])
    explainer = TExplainer(lambda X: X["a"] * X["b"], Table(data))
    explanation = explainer(Table(data[["c", "b", "a"]]))
    assert explanation.feature_names == ["a", "b", "c"]
    np.testing.assert_array_equal(explanation.values, TExplainer(lambda X: X["a"] * X["b"], data)(data).values)
    scores = [metrics.stability(lambda X: X["a"] * X["b"], {"T": explainer}, X, X) for X in (data, Table(data))]
    pd.testing.assert_frame_equal(*scores)


@pytest.mark.parametrize("dtypes", [[float, float], [int, int], [int, float], ["Int64", "Int64"]])
def test_models_get_the_same_columns_as_in_the_data(dtypes):
    columns = pd.MultiIndex.from_product([["size"], ["width", "height"]], names=["kind", "what"])
    data = pd.DataFrame(np.random.default_rng(0).integers(0, 9, (50, 2)), columns=columns).astype(
        dict(zip(columns, dtypes, strict=True))
    )

    def area(X):
        pd.testing.assert_index_equal(X.columns, columns, exact=True)
        assert (X.dtypes == data.dtypes).all()
        return X["size"]["width"] * X["size"]["height"] / 7

    explanation = TExplainer(area, data)(data)
    assert explanation.feature_names == [("size", "width"), ("size", "height")]
    np.testing.assert_allclose(explanation.reconstruction, area(data).astype(float), atol=1e-9)


@pytest.mark.filterwarnings("error")  # scikit-learn warns about missing and about unexpected column names
@pytest.mark.parametrize("convert", [pd.DataFrame, np.asarray])
def test_models_get_column_names_if_they_know_them(uniform, convert):
    data = pd.DataFrame(uniform, columns=["a", "b", "c"])
    model = LinearRegression().fit(convert(data), uniform[:, 0])
    np.testing.assert_allclose(TExplainer(model, data)(data[:3]).predictions, uniform[:3, 0])


@pytest.mark.filterwarnings("error")
def test_any_object_with_predict_is_a_model(uniform):
    class Model:
        def predict(self, X):
            return X[:, 0]

    np.testing.assert_allclose(TExplainer(Model(), uniform)(uniform[:3]).gradients[:, 0], 1)


@pytest.mark.parametrize("labels", [["no", "yes"], ("no", "yes"), np.array(["no", "yes"])])
def test_any_object_with_predict_proba_is_a_model(uniform, labels):
    class Model:
        classes_ = labels

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0] / 2, X[:, 0] / 2])

    explanation = TExplainer(Model(), uniform, log_odds=False)(uniform[:3], target="yes")
    np.testing.assert_allclose(explanation.gradients[:, 0], 0.5)
    assert explanation.targets.tolist() == ["yes"] * 3


def test_probabilities_of_all_classes_are_needed(uniform):
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return X[:, 0]  # only of the second class

    with pytest.raises(ValueError, match=r"returned 1 column\(s\) for 2 classes"):
        TExplainer(Model(), uniform)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda X: X.iloc[:, :3], "missing features"),
        (lambda X: X.to_numpy()[:, :3], "expected 4 features"),
        (lambda X: X.assign(name=["a", None] * 40).to_numpy(), r"expected 4 features, got an array of shape \(80, 5\)"),
        (lambda X: np.zeros((5, 4, 2)), r"expected 4 features, got an array of shape \(5, 4, 2\)"),
        (lambda X: X.where(X < X.max(), -np.inf), "infinite values in core_1, core_2, noise_1, noise_2: replace"),
        (lambda X: X.assign(core_1="a", core_2="1"), r"numbers in \['core_1', 'core_2'\], but these rows have not"),
        (lambda X: X.assign(core_1=[None, "a"] * (len(X) // 2)), r"numbers in \['core_1'\], but these rows have not"),
        (lambda X: X.assign(core_1=pd.Timestamp("2024-01-01")), r"numbers in \['core_1'\], but these rows have not"),
        (lambda X: X.assign(core_1=pd.Categorical([1] * len(X))), r"numbers in \['core_1'\], but these rows have not"),
        (lambda X: X.to_numpy().astype(object) + 1j, "an array must hold numbers"),
        (lambda X: X[X["core_1"] > 2], "no rows"),
    ],
)
def test_invalid_instances(split, mlp, change, message):
    X_train, X_test, _ = split
    with pytest.raises(ValueError, match=message):
        TExplainer(mlp, X_train)(change(X_test))


@pytest.mark.parametrize("options", [{"step": 0}, {"step": 1.5}, {"attribution": "x"}, {"batch_size": 0}])
def test_invalid_options(split, mlp, options):
    with pytest.raises(ValueError):
        TExplainer(mlp, split[0], **options)


def test_a_removed_option_tells_what_to_use(uniform):
    def model(X):
        return X @ [2.0, -1.0, 3.0]

    message = r'attribution="gradient_x_input" was removed. .* multiply explanation.gradients by explanation.data'
    with pytest.raises(ValueError, match=message):
        TExplainer(model, uniform, attribution="gradient_x_input")
    explanation = TExplainer(model, uniform, attribution="gradient")(uniform)
    np.testing.assert_allclose(explanation.gradients * explanation.data, uniform * [2, -1, 3])


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda explainer: pickle.loads(pickle.dumps(explainer))])
def test_explainers_can_be_saved_and_copied(split, mlp, duplicate):
    X_train, X_test, y_train = split
    forest = RandomForestClassifier(10, random_state=0).fit(X_train, y_train)
    for model in (mlp, forest, LogisticRegression().fit(X_train, y_train)):
        explainer = TExplainer(model, X_train, attribution="symmetric")
        np.testing.assert_array_equal(duplicate(explainer)(X_test).values, explainer(X_test).values)


def test_explanations_do_not_share_the_names_of_the_features(split, mlp):
    X_train, X_test, _ = split
    explainer = TExplainer(mlp, X_train)
    explanation = explainer(X_test)
    explanation.feature_names[0] = "a better name for a plot"
    assert list(explainer(X_test).feature_names) == list(X_train.columns)


def test_repeated_column_names():
    data = pd.DataFrame(np.eye(3), columns=["a", "b", "a"])
    with pytest.raises(ValueError, match=r"repeated column names: \['a'\]"):
        TExplainer(lambda X: X.sum(axis=1), data)


def test_repeated_column_names_in_the_rows():
    """Those of columns that are not needed do not matter."""
    data = pd.DataFrame(np.arange(40.0).reshape(20, 2), columns=["a", "b"])
    explainer = TExplainer(lambda X: X["a"] + X["b"], data)
    np.testing.assert_array_equal(explainer(data.assign(c=1)[["c", "a", "b", "c"]]).values, explainer(data).values)
    with pytest.raises(ValueError, match=r"repeated column names: \['a'\]"):
        explainer(data[["a", "b", "a"]])


@pytest.mark.filterwarnings("ignore:Allowing arbitrary scalar fill_value:FutureWarning")
@pytest.mark.parametrize("dtype", ["int64", "uint8", "Int64", "bool", "boolean", "Sparse[int64]", "Sparse[bool]"])
def test_whole_numbers_stay_whole_numbers(dtype):
    """A model that turns 3 into the category "3" would not know "3.0"."""
    values = np.arange(60) % (2 if "bool" in dtype else 5)
    data = pd.DataFrame({"size": np.linspace(0, 1, 60), "kind": values}).astype({"kind": dtype})
    effects = {str(v): float(v) ** 2 for v in data["kind"].drop_duplicates()}
    types = set()

    def model(X):
        types.add(str(X["kind"].dtype))
        return X["kind"].astype(str).map(effects).astype(float) + X["size"]

    values = TExplainer(model, data)(data.astype(float) if dtype == "int64" else data).to_frame()
    expected = data["kind"].astype(float) ** 2
    np.testing.assert_allclose(values["kind"], expected - expected.mean(), atol=1e-9)
    assert types == {dtype.removeprefix("Sparse[").removesuffix("]")}


def test_fractions_between_whole_numbers_are_not_cut_off():
    data = pd.DataFrame({"year": np.arange(1900, 1960)})
    explanation = TExplainer(lambda X: X["year"] / 7, data)(data)
    np.testing.assert_allclose(explanation.gradients, 1 / 7)


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_functions_may_return_whole_numbers_by_chance(uniform):
    def score(X):  # a list of numbers, which are whole for some rows
        return [1 if row[0] > 0.5 else float(row[1]) for row in X]

    explainer = TExplainer(score, uniform, batch_size=1, background_rows=5)
    np.testing.assert_allclose([explainer(row).values[0] for row in uniform[:9]], explainer(uniform[:9]).values)


def test_unsupported_models(split):
    X_train, _, y_train = split
    for model in (RidgeClassifier().fit(X_train, y_train), RandomForestClassifier(3).fit(X_train, y_train).predict):
        with pytest.raises(TypeError, match=r"Classifier.predict returns class labels, .* Pass the model itself if"):
            TExplainer(model, X_train)
    for model in (IsolationForest(n_estimators=5, random_state=0), KMeans(2, n_init=1, random_state=0)):
        with pytest.raises(TypeError, match=r"whole numbers. If they are labels, .* they have no useful slope"):
            TExplainer(model.fit(X_train), X_train)
    for labels in (np.array([0, 1], dtype=object), np.array([False, True], dtype=object)):
        with pytest.raises(TypeError, match="returns whole numbers"):
            TExplainer(lambda X, labels=labels: labels[(X["core_1"] > 0.5).astype(int)], X_train)
    for labels in (np.array(["no", "yes"]), np.array(["0", "1"]), np.array(["0", "1"], dtype=object)):
        with pytest.raises(TypeError, match="does not return numbers. If these are class labels"):
            TExplainer(lambda X, labels=labels: labels[(X["core_1"] > 0.5).astype(int)], X_train)
    with pytest.raises(TypeError, match="RandomForestClassifier predicts several targets"):
        TExplainer(RandomForestClassifier(3).fit(X_train, np.column_stack([y_train, y_train])), X_train)
    with pytest.raises(TypeError, match="callable"):
        TExplainer("model", X_train)
    with pytest.raises(ValueError, match="returned shape"):
        TExplainer(lambda X: np.zeros(3), X_train)
    with pytest.raises(ValueError, match="non-finite"):
        TExplainer(lambda X: np.where(np.arange(len(X)) == 5, np.inf, 0), X_train)


def test_a_changed_model_is_reported(split):
    X_train, X_test, _ = split
    model = RandomForestRegressor(20, random_state=0).fit(X_train[:80], X_train["core_1"][:80])
    explainer = TExplainer(model, X_train)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(X_test)
    model.fit(X_train[80:], X_train["core_1"][80:])
    with pytest.warns(UserWarning, match="create a new explainer") as record:
        explainer(X_test)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TExplainer(model, X_train)(X_test)


@pytest.mark.parametrize("attribution", ["symmetric", "taylor"])
def test_any_change_of_any_output_is_reported(uniform, attribution):
    """Also if it only lowers one of several outputs, which have other units, for the last rows."""
    change, data = np.zeros(1), uniform[uniform[:, 0].argsort()]
    data[0, 1] = 1e4  # an outlier, which is predicted as it is

    def model(X):
        return np.column_stack([1e6 * X[:, 0], X[:, 1] - change * (X[:, 0] > 0.7)])

    explainer = TExplainer(model, data, attribution=attribution)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(data[50:60], target=0)
    change[0] = 200
    with pytest.warns(UserWarning, match="no longer returns"):
        explainer(data[50:60], target=0)


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
def test_a_model_with_another_number_of_classes_is_reported(uniform):
    labels = np.arange(200) % 2
    model = LogisticRegression().fit(uniform, labels)
    explainer = TExplainer(model, uniform)
    model.fit(uniform, np.arange(200) % 3)
    with pytest.warns(UserWarning, match="create a new explainer"):
        explainer(uniform[:5], target=0)


@pytest.mark.parametrize("attribution", ["symmetric", "taylor", "gradient"])
@pytest.mark.parametrize("noise, is_reported", [(1e-5, False), (0.003, True)])
def test_random_predictions_are_reported(uniform, attribution, noise, is_reported):
    """As from a network in training mode. Rounding errors do not count."""
    random = np.random.default_rng(0)
    explainer = TExplainer(lambda X: X[:, 0] + noise * random.normal(size=len(X)), uniform, attribution=attribution)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explainer(uniform[:20])
    assert any("module.eval()" in str(warning.message) for warning in caught) == is_reported


@pytest.mark.parametrize("n_rows", [1, 4, 5, 50])
@pytest.mark.parametrize("factor", [-100, 100])
def test_rows_in_another_form_are_reported(uniform, n_rows, factor):
    data = pd.DataFrame(uniform * [1, 1, 10_000], columns=["age", "size", "price"])
    explainer = TExplainer(lambda X: X.sum(axis=1), data)
    rows = data[:n_rows]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(rows)
    with pytest.warns(UserWarning, match="Most of the explained values of 'size' are beyond") as record:
        explainer(rows.assign(size=(rows["size"] + 1) * factor))
    assert record[0].filename == __file__


def test_unusual_rows_are_not_reported_as_rows_in_another_form(uniform):
    """A single row with a rare category or a value just beyond the data, or a few among many."""
    data = np.column_stack([uniform, np.zeros(200)])
    data[:4, 1] = -999  # a code for missing values
    explainer = TExplainer(lambda X: X.sum(axis=1), data)
    rows, beyond = data[:20].copy(), np.tile([1.2, 0.5, 0.5, 1], (5, 1))
    rows[:10, 0] = 50
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(beyond[:1])
        explainer(beyond[:4])
        explainer(data[:4])
        explainer(rows)
    rows[10, 0] = 50
    for reported in (beyond, rows, beyond[:1] + [1, 0, 0, 0]):
        with pytest.warns(UserWarning, match="Most of the explained values of 'x0'"):
            explainer(reported)


@pytest.mark.parametrize("n_background, n_rows", [(1, 5), (2, 1), (20, 5)])
def test_a_few_background_rows_do_not_tell_what_is_usual(n_background, n_rows):
    data = np.random.default_rng(0).normal(size=(200, 20))
    explainer = TExplainer(lambda X: X.sum(axis=1), data[:n_background])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for start in range(100, 200, n_rows):
            explainer(data[start : start + n_rows])


def test_a_feature_range_tells_which_values_are_usual(uniform):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TExplainer(lambda X: X.sum(axis=1), uniform / 2, feature_range=(0, 1))(uniform[uniform[:, 0] > 0.6])


def test_rounding_errors_are_no_change_if_the_only_background_row_has_an_output_of_0(uniform):
    random = np.random.default_rng(0)
    explainer = TExplainer(lambda X: X[:, 0] - uniform[0, 0] + 1e-17 * random.normal(size=len(X)), uniform[:1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(uniform[:5])


def test_rows_in_another_form_with_hundreds_of_features(uniform):
    """Only some of the names are listed. A single feature can be beyond the data by chance."""
    data = np.tile(uniform, 100)
    data[:4, 0] = -999  # the distance to this code is no measure for the others
    explainer, unusual = TExplainer(lambda X: X.sum(axis=1), data, attribution="gradient"), data[10:30].copy()
    unusual[:, 7] = 50
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(unusual[:1])
    with pytest.warns(UserWarning, match="of 'x7' are beyond"):
        explainer(unusual)
    with pytest.warns(UserWarning, match="of 'x0', 'x1', 'x2', 'x3', 'x4' and 295 others are beyond"):
        explainer(data[10:11] + 100)


def test_only_single_columns_with_one_binary_value_are_no_categories():
    data = np.column_stack([np.ones(50), np.zeros(50), np.full(50, 7), np.zeros(50), np.resize([0, 1], 50)])
    space = FeatureSpace(data, [[0, 1], [2], [3], [4]])
    assert [columns.tolist() for columns, _ in space.groups] == [[0, 1], [4]] and space.codes == [2]


def test_probabilities_of_several_labels_are_not_reported_as_quantities(uniform):
    class Model:
        classes_ = np.arange(3)

        def predict_proba(self, X):
            return X  # they do not add up to 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TExplainer(Model(), uniform, log_odds=False)(uniform[:5])
        TExplainer(lambda X: np.round(X / X.sum(axis=1, keepdims=True), 3), uniform)(uniform[:50])


def test_several_outputs_without_a_target_are_reported(split, mlp):
    X_train, X_test, _ = split
    explainer = TExplainer(lambda X: np.column_stack([X["core_1"], X["core_2"] * 100]), X_train)
    with pytest.warns(UserWarning, match=r"returns 2 numbers .* e\.g\. target=0") as record:
        explainer(X_test)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(X_test, target=1)
        TExplainer(mlp.predict_proba, X_train)(X_test)
        TExplainer(mlp.predict_proba, X_train, log_odds=True)(X_test)
