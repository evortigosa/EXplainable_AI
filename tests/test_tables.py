"""Tables with text, categories, booleans, dates and missing values are explained as they are."""

import copy
import datetime
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from math import comb
from time import sleep

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.fixes import parse_version

from texplainer import TExplainer, plots
from xai_evaluation import baselines, metrics
from xai_evaluation._data import _Categories


def shapley_values(model, data, rows):
    """SHAP values from all combinations of features, whose values are those of the instance or of each row of data."""
    n, values = data.shape[1], np.zeros(rows.shape)
    for r in range(len(rows)):
        instance, average = rows.iloc[[r] * len(data)].set_axis(data.index), {}
        for subset in product([False, True], repeat=n):
            columns = [(instance if use else data).iloc[:, i] for i, use in enumerate(subset)]
            average[subset] = np.mean(model(pd.concat(columns, axis=1)))
        for subset, before in average.items():
            for i in np.flatnonzero(~np.array(subset)):
                after = average[subset[:i] + (True,) + subset[i + 1 :]]
                values[r, i] += (after - before) / (n * comb(n - 1, sum(subset)))
    return values


def key(value):
    """Tells values apart that are equal for Python, such as 1, 1.0 and True, and also None from NaN."""
    return type(value).__name__, str(value)


class PairsOfFeatures:
    """A model with random effects of features and of pairs of them. It only knows the values in the given tables."""

    def __init__(self, random, *tables):
        self.places = {c: {} for c in tables[0]}
        for table, c in product(tables, self.places):
            for value in table[c].astype(object):
                self.places[c].setdefault(key(value), len(self.places[c]))
        sizes = [len(places) for places in self.places.values()]
        self.single = [random.normal(size=size) for size in sizes]
        self.pairs = {(i, j): random.normal(size=(sizes[i], sizes[j])) for i in range(len(sizes)) for j in range(i)}

    def __call__(self, X):
        rows = [[self.places[c][key(value)] for value in X[c].astype(object)] for c in self.places]
        singles = sum(effects[row] for effects, row in zip(self.single, rows, strict=True))
        return singles + sum(effects[rows[i], rows[j]] for (i, j), effects in self.pairs.items())


def exact(dtype):
    return (list(dtype.categories), dtype.ordered) if isinstance(dtype, pd.CategoricalDtype) else dtype


def objects(*values):
    return pd.Series(np.fromiter(values, dtype=object, count=len(values)), dtype=object)


DAYS = pd.Series(pd.to_datetime(["2024-01-31", "2023-05-07", "2024-02-29", "1999-12-31"]))
COLUMNS = {
    "text": objects("b", "a", "c"),
    "text with None": objects("b", None, "a", "c"),
    "text with NaN": objects("b", np.nan, "a"),
    "text with all marks for gaps": objects("b", None, np.nan, pd.NA, "a", pd.NaT),
    "text, numbers and booleans": objects("1", 1, 1.0, True, "True", None),
    "default type of text": pd.Series(["b", None, "a"]),
    "string": pd.Series(["b", "a"], dtype="string"),
    "string with gaps": pd.Series(["b", None, "a"], dtype="string"),
    "category": pd.Series(["b", "a", "c"], dtype="category"),
    "category with gaps": pd.Series(["b", None, "a"], dtype="category"),
    "category with an order and unused ones": pd.Series(pd.Categorical(["b", None, "a"], list("dbca"), ordered=True)),
    "category of numbers": pd.Series([3, 1, None, 2], dtype=pd.CategoricalDtype([4, 3, 2, 1])),
    "category of booleans": pd.Series([True, False], dtype="category"),
    "category of intervals": pd.Series(pd.cut([1, 5, 9, np.nan], 3)),
    "intervals": pd.Series(pd.arrays.IntervalArray.from_breaks([0, 20, 40, 65])),
    "booleans": pd.Series([True, False]),
    "booleans with gaps": pd.Series([True, None, False], dtype="boolean"),
    "objects: booleans with None": objects(True, None, False),
    "objects: whole numbers with None": objects(3, None, 1, 7),
    "objects: whole numbers with NaN": objects(3, np.nan, 1, 7),
    "objects: numbers with None": objects(3.5, None, 1.0, 7.25),
    "objects: numbers with None and NaN": objects(3.5, None, 1.0, np.nan),
    "objects: numbers with NA": objects(3.5, pd.NA, 1.0),
    "whole numbers": pd.Series([3, 1, 7]),
    "small whole numbers": pd.Series([3, 1, 7], dtype="uint8"),
    "whole numbers with gaps": pd.Series([3, None, 1, 7], dtype="Int64"),
    "identifiers with many digits": pd.Series([-(2**60) - 1, -(2**60) - 2, 5]),
    "identifiers without a sign": pd.Series([2**63 + 1, 2**63 + 2], dtype="uint64"),
    "identifiers with gaps": pd.Series([2**60 + 1, None, 2**60 + 2], dtype="Int64"),
    "objects: identifiers with None": objects(2**70 + 1, None, 2**70 + 2),
    "numbers with gaps": pd.Series([3.5, None, 1.0, 7.25]),
    "nullable numbers with gaps": pd.Series([3.5, None, 1.0, 7.25], dtype="Float64"),
    "dates": DAYS,
    "dates with gaps": DAYS.where(DAYS != DAYS[1]),
    "dates with a time zone": (DAYS + pd.Timedelta("1:23:45.678901")).dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo"),
    "dates in seconds": DAYS.astype("datetime64[s]"),
    "dates with nanoseconds": DAYS[0] + pd.Series(pd.to_timedelta([0, 86_400_123_456_789], unit="ns")),
    "dates that are far apart": pd.Series(np.array(["0001-01-01", "2024-01-31T08:30:00.5", "9999-12-31"], "M8[us]")),
    "nanoseconds that are far apart": pd.Series(np.array(["1700-01-01", "2024-01-31T08:30", "2262-01-01"], "M8[ns]")),
    "durations with gaps": pd.Series(pd.to_timedelta([5, None, 1, 90], unit="min")),
    "objects: dates": objects(datetime.date(2024, 1, 31), None, datetime.date(2023, 5, 7)),
    "periods": pd.Series(pd.PeriodIndex(["2024-01", "2023-05", "2024-02"], freq="M")),
    "no value": pd.Series([np.nan, np.nan]),
    "no whole number": pd.Series([None, None], dtype="Int64"),
    "no object": objects(None, None),
    "no date": pd.Series([pd.NaT, pd.NaT]),
}


@pytest.mark.parametrize("name", COLUMNS)
def test_models_get_the_values_and_types_that_they_know(name):
    """Also if two values are equal for Python. Then the effects are exact."""
    random = np.random.default_rng(0)
    column = COLUMNS[name].iloc[random.integers(len(COLUMNS[name]), size=60)].reset_index(drop=True)
    data = pd.DataFrame({"x": column, "size": random.integers(0, 4, 60)})
    model, types = PairsOfFeatures(random, data), []

    def checked(X):
        types.append([exact(dtype) for dtype in X.dtypes])
        return model(X)

    explanation = TExplainer(checked, data)(data[:20])
    assert all(each == [exact(dtype) for dtype in data.dtypes] for each in types)
    np.testing.assert_array_equal(explanation.predictions, model(data[:20]))
    np.testing.assert_allclose(explanation.values, shapley_values(model, data, data[:20]), atol=1e-12)
    np.testing.assert_allclose(explanation.remainder, 0, atol=1e-12)


def customers(n=300):
    """A table as from a file, with gaps, and a quantity that depends on pairs of its columns."""
    random = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "job": random.choice(np.array(["clerk", "cook", "nurse"], dtype=object), n, p=[0.5, 0.3, 0.2]),
            "age": random.integers(18, 80, n).astype(float),
            "income": random.lognormal(3, 1, n),
            "visits": random.poisson(2, n),
            "member": random.random(n) < 0.4,
        }
    )
    y = X["age"] / 20 * (X["job"] == "cook") + np.log(X["income"]) * X["member"] - X["visits"] / 2
    return X.mask(random.random(X.shape) < [0.2, 0.2, 0.1, 0, 0]).astype({"visits": int, "member": bool}), y


def trained(library, X, y):
    """A model that was trained with the table in the form that the library wants, and the function for this form."""
    options = {"n_estimators": 50, "n_jobs": 1, "random_state": 0}
    as_category = pd.CategoricalDtype(["cook", "clerk", "nurse"])
    if library == "lightgbm":
        model = pytest.importorskip("lightgbm").LGBMRegressor(**options, verbose=-1)
    elif library == "xgboost":
        model = pytest.importorskip("xgboost").XGBRegressor(**options, enable_categorical=True, tree_method="hist")
    elif library == "catboost":
        options = {"verbose": 0, "cat_features": ["job"], "thread_count": 1, "allow_writing_files": False}
        model = pytest.importorskip("catboost").CatBoostRegressor(50, **options)
    elif library == "scikit-learn":
        if parse_version(sklearn.__version__) < parse_version("1.4"):
            pytest.skip("scikit-learn does not accept a category type yet")
        model = HistGradientBoostingRegressor(categorical_features="from_dtype", max_iter=30, random_state=0)
    else:
        encoder = make_column_transformer(
            (make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), ["age", "income", "visits"]),
            (OneHotEncoder(handle_unknown="ignore"), ["job"]),
            remainder="passthrough",
        )
        model = make_pipeline(encoder, MLPRegressor(hidden_layer_sizes=(16,), max_iter=1000, random_state=0))

    def prepared(X):
        if library == "pipeline":
            return X
        if library == "catboost":
            return X.assign(job=X["job"].where(X["job"].notna(), "unknown"))
        new = [job for job in X["job"].dropna().unique() if job not in as_category.categories]
        return X.astype({"job": pd.CategoricalDtype([*as_category.categories, *new])})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the network has not converged
        return model.fit(prepared(X), y), prepared


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("library", ["lightgbm", "xgboost", "catboost", "scikit-learn", "pipeline"])
def test_tables_are_explained_as_they_are(library):
    """Also a category and a gap that the background data do not have."""
    X, y = customers()
    model, prepared = trained(library, X[:200], y[:200])
    rows = X[200:210].reset_index(drop=True).astype({"visits": float})
    rows.loc[0, "job"], rows.loc[1, "visits"] = "pilot", np.nan
    data, rows = prepared(X[:200]), prepared(rows)
    explanation = TExplainer(model, data)(rows)
    np.testing.assert_allclose(explanation.predictions, model.predict(rows), rtol=1e-6)
    np.testing.assert_allclose(explanation.base_values, model.predict(data).mean(), rtol=1e-6)
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    assert explanation.data[0, 0] == "pilot" and np.isnan(explanation.data[1, 3])
    exact = shapley_values(model.predict, data, rows)
    distance = np.abs(explanation.values - exact).sum(axis=1) / np.abs(exact).sum(axis=1)
    assert np.median(distance) < 0.15


@pytest.mark.parametrize(
    "classifier, output",
    [
        (RandomForestClassifier(20, min_samples_leaf=20, random_state=0), "probability"),
        (GradientBoostingClassifier(n_estimators=10, random_state=0), "log-odds"),
    ],
)
def test_classifiers_of_tables(classifier, output):
    """The last step of a pipeline determines the unit. The order of the classes, which are texts, does not matter."""
    X, y = customers()
    y = np.array(["low", "middle", "top"], dtype=object)[np.digitize(y, np.quantile(y, [0.3, 0.6]))]
    numbers = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), ["age", "income", "visits", "member"]
    encoder = make_column_transformer(numbers, (OneHotEncoder(handle_unknown="ignore"), ["job"]))
    model = make_pipeline(encoder, classifier).fit(X[:200], y[:200])
    assert (model.predict_proba(X) > 0).all()  # they do not tell that a forest counts votes
    explainer, rows = TExplainer(model, X[:200], background_rows=20), X[200:205].reset_index(drop=True)
    rows.loc[0, "job"] = "pilot"
    expected = {target: explainer(rows, target) for target in (None, "low", "middle", "top")}
    assert expected[None].output == output
    np.testing.assert_array_equal(expected[None].targets, model.predict(rows))

    class Renumbered:
        def __init__(self, order):
            self.order, self.classes_ = list(order), model.classes_[list(order)]

        def predict_proba(self, X):
            return model.predict_proba(X)[:, self.order]

    for order in permutations(range(3)):
        other = TExplainer(Renumbered(order), X[:200], background_rows=20, log_odds=output == "log-odds")
        for target, explanation in expected.items():
            np.testing.assert_allclose(other(rows, target).values, explanation.values, atol=1e-9)


def test_none_and_nan_are_not_confused():
    """Encoders take them for two categories. The columns of a logistic regression do not interact, so all is exact."""
    random = np.random.default_rng(0)
    jobs = np.array(["clerk", "cook", None, np.nan], dtype=object)
    data = pd.DataFrame({"job": pd.Series(jobs[random.integers(4, size=200)], dtype=object), "age": random.random(200)})
    encoder = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["job"]), remainder="passthrough")
    model = make_pipeline(encoder, LogisticRegression())
    model.fit(data, [job is None or age > 0.8 for job, age in zip(data["job"], data["age"], strict=True)])
    explanation = TExplainer(model, data)(data, target=True)
    np.testing.assert_allclose(explanation.predictions, model.decision_function(data))
    effects = [model.decision_function(data.assign(job=pd.Series([job] * 200, dtype=object))).mean() for job in jobs]
    assert abs(effects[2] - effects[3]) > 1
    kinds = [jobs.tolist().index(job) if isinstance(job, str) else 2 + (job is not None) for job in data["job"]]
    expected = np.take(effects, kinds)
    np.testing.assert_allclose(explanation.to_frame()["job"], expected - expected.mean(), atol=1e-9)


@pytest.mark.parametrize("dtype", [object, "category"])
def test_new_categories_are_not_confused_with_missing_ones(dtype):
    """An encoder can know what a missing category means, and ignore a new one."""
    data = pd.DataFrame({"job": pd.Series(["clerk", "cook", None] * 40, dtype=dtype), "age": np.arange(120.0)})
    encoder = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["job"]), remainder="passthrough")
    model = make_pipeline(encoder, LinearRegression()).fit(data, data["age"] + 50 * data["job"].isna())
    rows = pd.DataFrame({"job": pd.Series(["pilot", None, "cook"], dtype=dtype), "age": 50.0})
    explanation = TExplainer(model, data)(rows)
    np.testing.assert_allclose(explanation.predictions, model.predict(rows))
    np.testing.assert_allclose(explanation.values, shapley_values(model.predict, data, rows), atol=1e-9)
    assert explanation.values[0, 0] < explanation.values[1, 0] - 20


def test_new_categories_only_change_the_type_where_they_occur():
    """Some models refuse a type with a category that they do not know, even if no row has it."""
    data, seen = pd.DataFrame({"job": pd.Categorical(["clerk", "cook"] * 20), "age": np.arange(40.0)}), []
    explainer = TExplainer(lambda X: seen.append(X["job"]) or X["job"].cat.codes * X["age"], data)
    explainer(pd.DataFrame({"job": ["pilot", "cook"], "age": 1.0}))
    assert {tuple(jobs.cat.categories) for jobs in seen if "pilot" not in set(jobs)} == {("clerk", "cook")}
    assert {tuple(jobs.cat.categories) for jobs in seen if "pilot" in set(jobs)} == {("clerk", "cook", "pilot")}
    seen.clear()
    explainer(data)
    assert all(jobs.dtype == data["job"].dtype for jobs in seen)


@pytest.mark.parametrize("smallest", [18.0, 19.0, 19.99])
def test_values_next_to_missing_ones_are_not_mixed_with_them(smallest):
    """No line leads from the values in the data to a missing one, not even below the smallest value."""

    def model(X):
        age = np.where(X["age"].isna(), 10, X["age"] / 20)
        return age * (1 + X["member"]) + X["visits"] * age / 5

    random = np.random.default_rng(0)
    ages = np.append(np.arange(20.0, 60), [np.nan] * 10)[random.integers(50, size=100)]
    data = pd.DataFrame({"age": ages, "member": random.random(100) < 0.5, "visits": random.integers(0, 4, 100)})
    rows = pd.DataFrame({"age": [smallest, np.nan], "member": True, "visits": 3})
    seen = []
    explanation = TExplainer(lambda X: seen.append(X["age"]) or model(X), data)(rows)
    np.testing.assert_allclose(explanation.values, shapley_values(model, data, rows), rtol=0.03)
    n_rows, seen = [len(ages) for ages in seen], pd.concat(seen)
    assert seen[seen < 20].isin(rows["age"]).all()
    # Only the average effect of the value below the others is measured now, and not that of a missing one.
    assert sum(n_rows[-3:]) == (2 + 5) + 2 * (2 * 3 + (4 + 1) + 4) + 100


@pytest.mark.filterwarnings("error")
def test_whole_numbers_stay_whole_if_another_row_has_a_gap():
    """Their column cannot have both. A model that turns 3 into the category "3" would not know "3.0"."""
    random = np.random.default_rng(0)
    data = pd.DataFrame({"rooms": random.integers(1, 4, 90), "floor": random.integers(0, 3, 90)})
    rooms, floors = {"1": 1.0, "2": 5.0, "3": 2.0, "nan": 9.0}, {"0": 1.0, "1": 2.0, "2": 0.0, "nan": 7.0}

    def model(X):
        return [rooms[str(room)] * 0.5 + floors[str(floor)] for room, floor in zip(X["rooms"], X["floor"], strict=True)]

    rows = pd.DataFrame({"rooms": [3, np.nan, 1, np.nan], "floor": [2, 1, np.nan, np.nan]})
    explanation = TExplainer(model, data)(rows)
    np.testing.assert_array_equal(explanation.predictions, [2 * 0.5 + 0, 9 * 0.5 + 2, 1 * 0.5 + 7, 9 * 0.5 + 7])
    np.testing.assert_allclose(explanation.remainder, 0, atol=1e-9)
    np.testing.assert_allclose(explanation.values[0], TExplainer(model, data)(rows[:1]).values[0], atol=1e-12)


def test_scattered_gaps_do_not_take_a_call_each():
    """If there are many combinations, all rows with gaps are predicted together. Columns without gaps stay whole."""
    random, seen = np.random.default_rng(0), []
    data = pd.DataFrame(random.integers(0, 5, (200, 9)), columns=list("abcdefghi"))

    def model(X):
        seen.append(X)
        return X.fillna(7) @ np.arange(9.0)

    rows = data[:90].mask(random.random((90, 9)) < [0.2] * 8 + [0])
    explainer = TExplainer(model, data)
    seen.clear()
    explanation = explainer(rows)
    assert len(seen) < 25 and {str(X["i"].dtype) for X in seen} == {"int64"}
    assert {str(dtype) for X in seen if X.notna().all(axis=None) for dtype in X.dtypes} == {"int64"}
    np.testing.assert_allclose(explanation.values, (rows.fillna(7) - data.mean()) * np.arange(9), atol=1e-9)


@pytest.mark.parametrize("dtype, whole", [("int32", "int32"), ("Int64", "Int64"), (object, "int64")])
def test_only_whole_numbers_that_hardly_repeat_become_floats(dtype, whole):
    """Their windows can end between two of them. A column of objects without gaps gets the type of its values."""
    data, seen = pd.DataFrame({"income": np.arange(0, 300, 3), "rooms": np.arange(100) % 4}).astype(dtype), []

    def model(X):
        seen.append(X)
        return 2 * X["income"].astype(float) + X["rooms"].astype(float)

    explanation = TExplainer(model, data)(data[60:65])
    expected = 2.0 * np.arange(180, 195, 3) - 297, np.array([0, 1, 2, 3, 0]) - 1.5
    np.testing.assert_allclose(explanation.values, np.column_stack(expected), atol=1e-9)
    assert {str(X["rooms"].dtype) for X in seen} == {whole}
    assert {str(X["income"].dtype) for X in seen} == {whole, "float64"}


@pytest.mark.parametrize("n_rows", [60, 1])
def test_identifiers_with_many_digits_are_not_rounded(n_rows):
    """
    A model that looks them up would not find them. Even if the background data only have one that floats can represent,
    others can be rounded. Times in nanoseconds are as large, but stay quantities, also next to a code such as -1.
    """
    data, seen = pd.DataFrame({"id": 2**60 + np.arange(60) % 6, "time": 10**18 * (np.arange(60) % 7)}), []
    data["time"] = data["time"].replace(0, -1)
    data, bonus = data[:n_rows], pd.Series([0.0, 3, 1, 2, 5, 9], index=data["id"][:6])

    def model(X):
        seen.append(X)
        return bonus.reindex(X["id"]).fillna(-4).to_numpy() * (1 + X["time"] / 10**18)

    rows = pd.DataFrame({"id": [2**60 + 5, 2**60 + 6, 2**60], "time": [-1, 10**18, 2 * 10**18]})  # the second is new
    explanation = TExplainer(model, data)(rows)
    np.testing.assert_array_equal(explanation.predictions, model(rows))
    np.testing.assert_allclose(explanation.values, shapley_values(model, data, rows), atol=1e-9)
    assert explanation.data[:, 0].tolist() == rows["id"].tolist() and {str(X["id"].dtype) for X in seen} == {"int64"}
    np.testing.assert_array_equal(np.isnan(explanation.gradients), [[True, False]] * 3)


@pytest.mark.parametrize("value", ["ill", 7.0])
def test_a_column_without_any_value_can_get_one_later(value):
    data = pd.DataFrame({"note": np.nan, "visits": np.arange(40) % 4})

    def model(X):
        return X["visits"] * (1.0 + X["note"].notna())

    rows = pd.DataFrame({"note": [value, np.nan], "visits": 3})
    values = TExplainer(model, data)(rows).values
    np.testing.assert_allclose(values, shapley_values(model, data, rows), atol=1e-9)


def test_the_order_of_a_table_does_not_matter():
    """Neither that of the rows and columns, nor that of the categories in their type."""
    X, _ = customers()
    X["job"] = X["job"].astype("category")
    effects = {"clerk": 1.0, "cook": 0.0, "nurse": 5.0}

    def model(X):  # many predictions are the same
        return X["job"].astype(object).map(effects).fillna(9) * X["member"] + (X["age"].isna() | (X["age"] > 40))

    expected = TExplainer(model, X)(X[:30]).to_frame()
    other = X.sample(frac=1, random_state=0)[X.columns[::-1]]
    other["job"] = other["job"].cat.reorder_categories(["nurse", "clerk", "cook"])
    np.testing.assert_allclose(TExplainer(model, other)(X[:30]).to_frame()[X.columns], expected, atol=1e-12)


def test_dates_are_quantities_that_occur():
    """A model never gets a day or a time of the day that the data do not have. The slope is per day."""
    random, seen = np.random.default_rng(0), []
    days = pd.Series(pd.bdate_range("2020-01-01", periods=1000)).sample(200, random_state=0, ignore_index=True)
    data = pd.DataFrame({"day": days, "size": random.random(200)})

    def model(X):
        seen.append(X["day"])
        return (X["day"] - pd.Timestamp("2020-01-01")).dt.days * 0.01 + X["size"]

    expected = 0.01 * (days - days.mean()).dt.total_seconds()[:50] / 86_400
    for attribution in ("symmetric", "taylor"):
        explanation = TExplainer(model, data, attribution=attribution)(data[:50])
        np.testing.assert_allclose(explanation.gradients, np.tile([0.01, 1], (50, 1)))
        np.testing.assert_allclose(explanation.values[:, 0], expected, atol=1e-9)
    assert pd.concat(seen).isin(days).all() and explanation.data[:, 0].tolist() == days[:50].tolist()


@pytest.mark.parametrize(
    "mark, unit",
    [
        ("9999-12-31T23:59:59.999999", "us"),
        ("0001-01-01", "us"),
        (str(pd.Timestamp.max.to_datetime64()), "ns"),
        (str(pd.Timestamp.min.to_datetime64()), "ns"),
    ],
)
def test_dates_that_would_be_rounded_are_reported(mark, unit):
    """Floats only tell all microseconds apart within 285 years. Marks for a missing date are often farther away."""
    days = pd.Series(np.array(["2024-05-17T08:30:00.123457", mark] * 20, dtype=f"datetime64[{unit}]"))
    data = pd.DataFrame({"end": days, "size": np.arange(40) % 4})

    def model(X):
        return (X["end"].dt.year == 2024) * (1.0 + X["size"])

    message = r"dates in \['end'\] are too far apart to be exact: round them to whole seconds, or replace a mark"
    with pytest.raises(ValueError, match=message):
        TExplainer(model, data)
    explainer = TExplainer(model, data[::2])
    with pytest.raises(ValueError, match=message):
        explainer(data)
    remedies = [days.where(days.dt.year == 2024)] + ([days.dt.floor("s")] if mark < "1677" or mark > "2024" else [])
    for exact in remedies:
        rows = data.assign(end=exact)
        np.testing.assert_allclose(TExplainer(model, rows)(rows).predictions, model(data))


def test_fewer_typical_values_do_not_concern_categories():
    """All of them are measured. Dates still only get others that occur."""
    jobs, seen = [f"job {k % 60}" for k in range(200)], []
    data = pd.DataFrame({"job": jobs, "day": pd.bdate_range("2024-01-01", periods=200)})

    def model(X):
        seen.append(X)
        return X["job"].str[4:].astype(int) ** 2 / 100 + X["day"].dt.day_of_year / 9

    explainer = TExplainer(model, data, typical_values=4, background_rows=10)
    values, counts = explainer(data).values, [len(X) for X in seen]
    assert sum(counts[:2]) <= 200 + 10 * (60 + 8) and seen[1]["job"].nunique() == 60
    assert pd.concat(seen)["day"].isin(data["day"]).all()
    effects = model(data.assign(day=data["day"][0])), model(data.assign(job="job 0"))
    np.testing.assert_allclose(values, np.column_stack([e - e.mean() for e in effects]), atol=1e-9)


def test_models_that_were_trained_with_arrays_get_arrays():
    X, y = customers()
    X = X[["job", "age", "member"]]
    encoder = make_column_transformer((OneHotEncoder(), [0]), (SimpleImputer(), [1, 2]))
    model = make_pipeline(encoder, LinearRegression()).fit(X.to_numpy(), y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # as scikit-learn warns about unexpected names
        explanation = TExplainer(model, X)(X[:20])
    np.testing.assert_allclose(explanation.predictions, model.predict(X[:20].to_numpy()))


@pytest.mark.filterwarnings("error")
def test_tables_whose_names_are_numbers_stay_tables():
    """As from a file without a header. Estimators do not remember such names, as if they were fitted with arrays."""
    data = pd.DataFrame({0: pd.date_range("2024-01-01", periods=60), 1: np.arange(60) % 4, 2: ["a", "b", "c"] * 20})
    day = FunctionTransformer(lambda X: X.apply(lambda column: column.dt.day_of_year))
    encoder = make_column_transformer((day, [0]), (OneHotEncoder(), [2]), remainder="passthrough")
    model = make_pipeline(encoder, LinearRegression()).fit(data, np.arange(60) + (data[2] == "a"))
    np.testing.assert_allclose(TExplainer(model, data)(data[:5]).predictions, model.predict(data[:5]))


@pytest.mark.parametrize("fitted", ["with a table", "with an array", "in a search"])
def test_catboost_gets_whole_numbers_of_categories(fitted):
    """It refuses floats for them, and has its names in another attribute than other libraries."""
    catboost = pytest.importorskip("catboost")
    data = pd.DataFrame({"store": np.arange(200) % 9, "size": np.random.default_rng(0).random(200)})
    model = catboost.CatBoostRegressor(20, verbose=0, thread_count=1, allow_writing_files=False)
    if fitted == "in a search":
        model = GridSearchCV(model, {"depth": [4]}, cv=2)
    rows = data.astype(object).to_numpy() if fitted == "with an array" else data
    model.fit(rows, (data["store"] == 4) * (1 + data["size"]), cat_features=[0])
    explanation = TExplainer(model, data, categorical_features=[["store"]])(data[:20])
    np.testing.assert_allclose(explanation.predictions, model.predict(data[:20]))
    exact = shapley_values(model.predict, data, data[:20])
    np.testing.assert_allclose(explanation.values, exact, atol=0.02 * np.abs(exact).max())


@pytest.mark.parametrize("name", ["dates", "objects: numbers with None"])
def test_arrays_have_the_original_values_without_text(name):
    data = pd.DataFrame({"x": COLUMNS[name].iloc[[0, 1, 2] * 20].array, "size": np.arange(60) % 4})
    known = {key(value) for value in data.to_numpy()[:, 0]}

    class Model:
        n_features_in_ = 2  # but no names, as after training with an array

        def predict(self, X):
            assert {key(value) for value in X[:, 0]} <= known
            return X[:, 1].astype(float)

    np.testing.assert_allclose(TExplainer(Model(), data)(data[:3]).values[:, 0], 0, atol=1e-12)


def test_only_data_frames_have_a_type_for_categories():
    """Older versions of LightGBM do not tell that they know the names of the features."""

    class Model:
        n_features_in_ = 2

        def predict(self, X):
            return X["job"].cat.codes * 2.0 + X["age"]

    X = customers()[0][["job", "age"]].astype({"job": "category"}).fillna({"age": 0})
    np.testing.assert_array_equal(TExplainer(Model(), X)(X).predictions, Model().predict(X))


@pytest.mark.parametrize("convert", [np.asarray, pd.DataFrame])
def test_matrices_can_have_gaps_and_columns_without_any_value(convert):
    random = np.random.default_rng(0)
    data = random.integers(0, 4, (100, 3)).astype(float)
    data[random.random(100) < 0.3, 0], data[:, 1] = np.nan, np.nan

    def model(X):
        assert isinstance(X, type(convert(data))) and np.asarray(X).dtype == float
        a, b, c = np.asarray(X).T
        return np.where(np.isnan(a), 3, a**2) * c + np.where(np.isnan(b), -5, b)

    rows = np.array([[np.nan, np.nan, 2], [1, 7, 3], [2, 0, 0], [3, np.nan, np.nan]])
    rows[3, 2] = 1
    explanation = TExplainer(model, convert(data))(convert(rows))
    exact = shapley_values(lambda X: model(convert(X)), pd.DataFrame(data), pd.DataFrame(rows))
    np.testing.assert_allclose(explanation.values, exact, atol=1e-9)


@pytest.fixture(scope="module")
def explained():
    """A table with values of every kind, the function that is explained, and the explanation."""
    data = pd.DataFrame(
        {
            "job": objects("clerk", None, "cook", "nurse"),
            "age": [31.5, 40, np.nan, 52],
            "since": pd.to_datetime(["2020-03-01", None, "2021-05-31", "2023-07-15"]),
            "size": pd.Categorical(["S", "L", None, "M"], ["S", "M", "L"], ordered=True),
            "member": [True, False, True, True],
        }
    )
    data = pd.concat([data] * 20, ignore_index=True)

    def model(X):
        days = (X["since"] - pd.Timestamp("2020-01-01")).dt.days.fillna(400) / 300
        return X["job"].map({"clerk": 1.0, "cook": 7.0}).fillna(3) * X["member"] + X["age"].fillna(0) / 9 + days

    return data, model, TExplainer(model, data)(data[:4])


def test_explanations_show_the_original_values(explained):
    data, _, explanation = explained
    assert explanation.data.dtype == object
    assert explanation.data[0].tolist() == ["clerk", 31.5, pd.Timestamp("2020-03-01"), "S", 1]
    assert explanation.data[1, 0] is None and explanation.data[1, 2] is pd.NaT
    assert np.isnan(explanation.data[2, 1]) and np.isnan(explanation.data[2, 3])
    slopes = pd.DataFrame(explanation.gradients, columns=data.columns)
    assert slopes[["job", "size"]].isna().all(axis=None)
    quantities = ["age", "since", "member"]
    np.testing.assert_array_equal(slopes[quantities].isna(), data[quantities][:4].isna())

    merged = explanation.merge({"person": ["job", "age", "since", "size"]})
    assert merged.data[:, 0].tolist() == [
        "clerk, 31.5, 2020-03-01 00:00:00, S",
        "missing, 40, missing, L",
        "cook, missing, 2021-05-31 00:00:00, missing",
        "nurse, 52, 2023-07-15 00:00:00, M",
    ]


def test_plots_show_the_original_values(explained):
    pytest.importorskip("shap")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    pyplot.close("all")
    _, _, explanation = explained
    labels = [[text.get_text() for text in plots.waterfall(explanation, row).get_yticklabels()] for row in range(3)]
    assert {"clerk = job", "31.5 = age", "S = size", "2020-03-01 00:00:00 = since"} <= set(labels[0])
    assert {"missing = job", "missing = since", "L = size"} <= set(labels[1])
    assert {"cook = job", "missing = age", "missing = size"} <= set(labels[2])
    assert {"job", "age", "since"} <= {text.get_text() for text in plots.beeswarm(explanation).get_yticklabels()}
    pyplot.close("all")
    converted = explanation.to_shap().data
    assert converted[0].tolist() == ["clerk", 31.5, "2020-03-01 00:00:00", "S", 1]
    assert converted[1, 0] == converted[1, 2] == "missing" and np.isnan(converted[2, 1])
    assert explanation.data[0, 2] == pd.Timestamp("2020-03-01")  # only the copy for SHAP has text instead


def test_rows_can_have_another_form(explained):
    """A single row, for example, has only one type for all columns."""
    data, model, explanation = explained
    explainer = TExplainer(model, data)
    more = data[:4].assign(number=range(4))[["number", *data.columns[::-1]]].set_axis(list("abcd"))
    other = more.astype({"size": object}).astype({"size": "category"})  # with other numbers for the same categories
    for rows in (more, other, data[:4].astype(object), data[:4].to_numpy(), data[:4].to_numpy().tolist()):
        np.testing.assert_array_equal(explainer(rows).values, explanation.values)
    for i in range(4):
        for row in (data.iloc[i], data.iloc[i][::-1], data.iloc[i].tolist()):
            np.testing.assert_allclose(explainer(row).values, explanation.values[[i]], atol=1e-12)
    for rows, message in (
        (data.assign(age="31"), r"numbers in \['age'\], but these rows have not"),
        (data.assign(age=data["since"], since=5), r"numbers in \['age'\] and dates in \['since'\], but these rows"),
        (data.assign(since=data["since"].dt.tz_localize("UTC")), r"dates in \['since'\], but these rows have not"),
        (data.assign(age=np.inf), "infinite values in age: replace them first"),
        (data.assign(job=[["clerk"]] * 80), r"values of 'job' cannot be told apart: .*unhashable type: 'list'"),
    ):
        with pytest.raises(ValueError, match=message):
            explainer(rows)
    with pytest.raises(ValueError, match="an array must hold numbers: pass a data frame if there is text or a date"):
        TExplainer(model, data.to_numpy())
    with pytest.raises(ValueError, match="the data has no rows"):
        TExplainer(model, data[:0])
    with pytest.raises(ValueError, match="data must have two dimensions, got 1"):
        TExplainer(model, data["age"])


def test_lists_can_hold_text_and_numbers():
    """numpy alone would turn the numbers into text."""
    data = pd.DataFrame({"job": ["clerk", "cook"] * 30, "age": np.arange(60.0)})
    explainer = TExplainer(lambda X: X["age"] * (X["job"] == "cook"), data)
    expected = explainer(pd.DataFrame({"job": ["cook"], "age": 3.5}))
    np.testing.assert_array_equal(explainer([["cook", 3.5]]).values, expected.values)


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda explainer: pickle.loads(pickle.dumps(explainer))])
def test_explainers_of_tables_can_be_saved_and_copied(duplicate):
    """Before and after they have seen a new category."""
    X, y = customers()
    explainer, rows = TExplainer(trained("pipeline", X, y)[0], X), X[:4].assign(job="pilot")
    before = duplicate(explainer)
    expected = explainer(rows).values
    for same in (before, duplicate(explainer)):
        np.testing.assert_array_equal(same(rows).values, expected)


def test_new_categories_in_several_threads(monkeypatch):
    """While one of them gives a number to a new category, the other one has to wait. Both would use the same number."""
    data = pd.DataFrame({"job": ["clerk", "cook"] * 30, "age": np.arange(60.0)})
    explainer, pauses, as_column = TExplainer(lambda X: X["age"], data), iter([0.3, 0]), _Categories._as_column

    def slow_at_first(self, values):
        sleep(next(pauses))
        return as_column(self, values)

    monkeypatch.setattr(_Categories, "_as_column", slow_at_first)
    with ThreadPoolExecutor(2) as threads:
        shown = threads.map(lambda job: explainer(data[:1].assign(job=job)).data[0, 0], ["pilot", "nurse"])
        assert list(shown) == ["pilot", "nurse"]


def test_models_that_do_not_accept_gaps_are_reported():
    data = pd.DataFrame({"age": [1.0, np.nan] * 20})
    with pytest.raises(ValueError, match="non-finite predictions. If it does not accept missing values, fill them in"):
        TExplainer(lambda X: 2 * X["age"], data)
    with pytest.raises(ValueError, match="Input X contains NaN"):
        TExplainer(LinearRegression().fit(data.fillna(3), range(40)), data)


def test_limits_do_not_concern_categories_and_dates():
    """They have no meaning for them, so that anything can be given."""
    data = pd.DataFrame({"job": ["clerk", "cook"] * 20, "since": DAYS[[0, 1, 2, 3] * 10].array, "age": np.arange(40.0)})

    def model(X):
        return (X["job"] == "cook") * (X["since"] - pd.Timestamp("2020-01-01")).dt.days / 100 + X["age"].clip(0, 30)

    limited = TExplainer(model, data, feature_range=([np.nan, np.nan, 0], [None, None, 30]))(data)
    expected = TExplainer(model, data.assign(age=data["age"].clip(0, 30)))(data)
    np.testing.assert_allclose(limited.values[:, :2], expected.values[:, :2], atol=1e-9)


def test_the_columns_of_a_group_must_be_one_feature():
    """The message depends on what they are instead."""
    data = pd.DataFrame({"job": ["clerk", "cook"] * 20, "city": ["Rome", "Bonn", "Oslo", "Rome"] * 10})
    data = data.assign(store=data.index % 5, region=data.index % 3, small=data.index % 2, large=1 - data.index % 2)

    def explainer(*columns):
        return TExplainer(lambda X: X["store"] / 2, data, categorical_features=[columns])

    with pytest.raises(ValueError, match=r"a feature of its own: leave \['job', 'city'\] out of categorical_features"):
        explainer("job", "city", "store")
    with pytest.raises(ValueError, match="must be 0 and 1. .* number for each category needs a group of its own"):
        explainer("store", "region")
    with pytest.raises(ValueError, match="^3 of 3 rows .* If their category is new or missing, explain the model"):
        explainer("small", "large")(data[:3].assign(small=np.nan, large=np.nan))


@pytest.mark.parametrize("attribution", ["taylor", "gradient"])
def test_slopes_need_quantities(attribution):
    """Only the terms of a Taylor expansion can do without them for categories, whose effects are measured."""
    data = pd.DataFrame({"job": pd.Series(["clerk", "cook", None] * 20, dtype=object), "age": np.arange(60.0)})

    def model(X):
        return X["job"].map({"clerk": 1.0, "cook": 7.0}).fillna(3) + X["age"]

    if attribution == "taylor":
        explanation = TExplainer(model, data, attribution=attribution)(data[:3].assign(job=["cook", None, "pilot"]))
        np.testing.assert_allclose(explanation.values[:, 0], np.array([7, 3, 3]) - 11 / 3)
    else:
        with pytest.raises(ValueError, match=rf"no slope, which '{attribution}' .* or one-hot encode \['job'\]"):
            TExplainer(model, data, attribution=attribution)
    gaps, message = data[["age"]].where(data["age"] > 5), r"missing values have no slope, .* fill the gaps in \['age'\]"
    with pytest.raises(ValueError, match=message):
        TExplainer(lambda X: X["age"].fillna(0), gaps, attribution=attribution)
    with pytest.raises(ValueError, match=message):
        TExplainer(lambda X: X["age"].fillna(0), data[["age"]], attribution=attribution)(gaps)


def test_tables_with_other_words_are_reported():
    """If most categories are new. That is normal for names, though, and for single rows."""
    random = np.random.default_rng(0)
    data = pd.DataFrame({"sex": random.choice(["male", "female"], 200), "name": [f"name {k}" for k in range(200)]})
    explainer = TExplainer(lambda X: 0.1 * X["sex"].str.len() + X["name"].str.len(), data)
    rows = data[:9].assign(name="nobody", sex=["m", "f", "m", "f", "male", "female", "male", "male", "female"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explainer(rows)
        explainer(rows[:4])
        explainer(rows[:1])
    with pytest.warns(UserWarning, match="Most of the explained values of 'sex' are beyond those in the background"):
        explainer(rows[:7])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "known, same",
    [
        (pd.Series([3, 1] * 30, dtype="category"), [3.0, 1.0]),  # whole numbers next to a gap become floats
        (objects(*["clerk", "cook"] * 30), np.array(["clerk", "cook"])),  # numpy has a type of its own for text
        (objects(*[3, "cook"] * 30), [np.int64(3), "cook"]),
    ],
)
def test_the_same_categories_in_another_type_are_not_new(known, same):
    data, calls = pd.DataFrame({"kind": known, "size": np.arange(60) % 7}), []

    def model(X):
        calls.append(len(X))
        return (X["kind"].astype(object) == known[0]) * (1.5 + X["size"])

    explainer = TExplainer(model, data)
    expected, n_calls = explainer(data[:10]), len(calls)
    explanation = explainer(data[:10].assign(kind=objects(*[*same] * 5)))
    assert calls[n_calls:] == calls[n_calls - 2 : n_calls]  # new ones would take 100 more predictions each
    np.testing.assert_array_equal(explanation.values, expected.values)
    assert [key(value) for value in explanation.data.flat] == [key(value) for value in expected.data.flat]


@pytest.mark.filterwarnings("error")
def test_new_data_are_usually_later():
    data = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=100), "size": np.arange(100.0) % 7})
    explainer = TExplainer(lambda X: X["day"].dt.day_of_week * X["size"], data[:80])
    np.testing.assert_allclose(explainer(data[80:]).predictions, data["day"].dt.day_of_week[80:] * data["size"][80:])


@pytest.mark.parametrize("dtype, n_categories", [(int, 1500), (str, 1200)])
def test_all_other_categories_are_tried(dtype, n_categories):
    """Those that repeat, and all numbers that a user declares, however many there are."""
    place = np.resize(np.random.default_rng(0).permutation(n_categories), n_categories if dtype is int else 2400)
    data = pd.DataFrame({"place": pd.Series(place).astype(dtype), "size": np.arange(len(place)) % 7, "kind": "shop"})
    seen = []

    def model(X):
        seen.append(X["place"])
        return np.sin(X["place"].astype(int)) * X["size"]

    explainer = TExplainer(model, data, categorical_features=[["place"]], background_rows=2)
    seen.clear()
    explainer(data[:3])
    assert pd.concat(seen).nunique() == n_categories


def test_names_do_not_take_a_prediction_each():
    """The names in 100 rows stand for all others, whether the model ignores them or not."""
    random, calls = np.random.default_rng(0), []
    names = ["x" * length + str(k) for k, length in enumerate(random.integers(1, 9, 3000))]
    data = pd.DataFrame({"name": names, "ignored": names, "size": random.random(3000).round(1)})

    def model(X):
        calls.append(len(X))
        return X["name"].str.count("x") * (1 + X["size"])

    explainer = TExplainer(model, data[:2500])
    assert sum(calls) < 2500 + 100 * (100 + 100 + 11) + 1
    calls.clear()
    explanation = explainer(data[2500:2600])
    assert sum(calls) < 5 + 100 * (1 + 3 * 6 + 4 * 100)
    exact = shapley_values(model, data[:2500], data[2500:2520])
    np.testing.assert_allclose(explanation.values[:20], exact, atol=0.1 * np.abs(exact).max())
    np.testing.assert_allclose(explanation.values[:, 1], 0, atol=1e-12)


@pytest.fixture(scope="module")
def mixed():
    """A table with few values in each column, and a model that only knows these values."""
    random = np.random.default_rng(0)
    columns = {"job": "text with None", "size": "category with an order and unused ones", "since": "dates with gaps"}
    columns |= {"age": "numbers with gaps", "visits": "whole numbers", "member": "booleans"}
    data = {name: COLUMNS[kind].iloc[random.integers(len(COLUMNS[kind]), size=40)] for name, kind in columns.items()}
    data = pd.DataFrame({name: column.reset_index(drop=True) for name, column in data.items()})
    return data, PairsOfFeatures(random, data)


def test_shap_explains_the_same_tables(mixed):
    pytest.importorskip("shap")
    data, model = mixed
    explanation, ours = baselines.shap_explainer(model, data)(data[:2]), TExplainer(model, data)(data[:2])
    np.testing.assert_allclose(explanation.values, shapley_values(model, data, data[:2]), atol=1e-9)
    np.testing.assert_allclose(ours.values, explanation.values, atol=1e-9)
    assert [key(value) for value in explanation.data.flat] == [key(value) for value in ours.data.flat]


def test_the_numbers_of_categories_are_no_outliers_for_the_output():
    """All judge from the same rows whether the model rules out a class, here only for the last of many categories."""
    pytest.importorskip("shap")
    jobs = ["clerk"] * 300 + ["cook"] * 100 + [f"job {k:02d}" for k in range(15)]
    data = pd.DataFrame({"job": jobs, "age": np.arange(415) % 7})

    class Model:
        def predict_proba(self, X):
            p = np.where(X["job"] == "job 14", 0, 0.3 + X["age"] / 20)
            return np.column_stack([p, 1 - p])

    explainers = {"T-Explainer": TExplainer(Model(), data), "SHAP": baselines.shap_explainer(Model(), data)}
    assert {explain(data[:3]).output for explain in explainers.values()} == {"probability"}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(compared|evaluated)")
        assert np.isfinite(metrics.stability(Model(), explainers, data[:9], data, noise=0.2)["ros"]).all()


def test_treeshap_accepts_gaps_but_no_categories():
    pytest.importorskip("shap")
    X, y = customers()
    X["empty"] = np.nan
    numbers = X.drop(columns="job")
    model = HistGradientBoostingRegressor(max_iter=30, max_depth=3, random_state=0).fit(numbers, y)
    explain = baselines.shap_explainer(model, numbers[:100], tree=True)
    explanation = explain(numbers[:20])
    np.testing.assert_allclose(explanation.reconstruction, explanation.predictions)
    exact = shapley_values(model.predict, numbers[:100], numbers[:5])
    np.testing.assert_allclose(explanation.values[:5], exact, atol=1e-6)
    lightgbm = pytest.importorskip("lightgbm")
    X = X.astype({"job": "category"})
    model = lightgbm.LGBMRegressor(n_estimators=5, n_jobs=1, verbose=-1).fit(X, y)
    with pytest.raises(ValueError, match=r"TreeSHAP cannot compare text, categories or dates, .* use tree=False"):
        baselines.shap_explainer(model, X, tree=True)


def test_lime_accepts_categories_but_no_gaps(mixed):
    pytest.importorskip("lime")
    data, model = mixed
    complete = data[["job", "size", "visits", "member"]]
    effects = {None: 0.0, "a": 5.0, "b": -3.0, "c": 1.0}

    def additive(X):
        return np.array([effects[job] for job in X["job"]]) + X["visits"] / 10

    explanation = baselines.lime_explainer(additive, complete, discretize_continuous=False)(complete[:4])
    expected = additive(complete.assign(visits=0))
    np.testing.assert_allclose(explanation.values[:, 0], (expected - expected.mean())[:4], atol=0.3)
    assert explanation.data[0].tolist() == TExplainer(additive, complete)(complete[:1]).data[0].tolist()
    message = r"LIME does not accept missing numbers: fill the gaps in \['since', 'age'\]"
    with pytest.raises(ValueError, match=message):
        baselines.lime_explainer(model, data)
    with pytest.raises(ValueError, match=message.replace("'since', ", "")):
        baselines.lime_explainer(lambda X: X["age"].fillna(0), data[["age"]].fillna(1))(data[["age"]])


def test_methods_of_your_own_get_numbers(mixed):
    """Those of the categories only stand for these. A method that calculates with them is told so."""
    data, model = mixed

    def compare(baseline):
        return baselines.custom_explainer(model, data, lambda predict, data, x: (0 * x, predict(baseline(data))))

    np.testing.assert_array_equal(compare(lambda data: data[3:4])(data).base_values, model(data[3:4])[0])
    with pytest.raises(ValueError, match=r"numbers of the categories in 'job' are no quantities: .* not by [2-5]\.\d"):
        compare(lambda data: np.nanmean(data, axis=0, keepdims=True))(data)


def test_captum_needs_numbers(split, mlp):
    pytest.importorskip("captum")
    data = split[0].assign(core_1="a")
    with pytest.raises(ValueError, match="a network needs numbers. If it is the last step of a pipeline"):
        baselines.captum_explainer(mlp, data)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "metric", [metrics.prediction_gap, metrics.faithfulness_correlation, metrics.local_accuracy, metrics.consistency]
)
def test_metrics_evaluate_explanations_of_tables(mixed, metric):
    """The model only knows the values that occur."""
    data, model = mixed
    result = metric(model, {"t": TExplainer(model, data)}, data[:20]).loc["t"]
    assert np.isfinite(result).all()
    if metric is metrics.faithfulness_correlation:
        assert result["correlation"] > 0.7  # it would be 0 for random numbers, and 1 without interactions


def test_explanations_of_tables_agree(mixed):
    pytest.importorskip("shap")
    data, model = mixed
    explainers = {"t": TExplainer(model, data), "zeros": lambda X, target: np.zeros(X.shape)}
    result = metrics.agreement(model, explainers, data[:10], baselines.shap_explainer(model, data))
    np.testing.assert_allclose(result["distance"], [0, 1], atol=1e-9)


def test_noise_leaves_gaps_categories_and_dates_alone(mixed):
    data = mixed[0].assign(size=np.random.default_rng(0).random(40), flag=[0, 1, np.nan, 1] * 10)
    data["age"], seen = data["age"].astype("Float64"), []

    def model(X):
        return X["size"] + X["age"].fillna(0).astype(float) + X["job"].isna() + X["flag"].fillna(3)

    def explain(X, target):
        seen.append(X)
        return explainer(X, target)

    explainer = TExplainer(model, data)
    assert np.isfinite(metrics.stability(model, {"t": explain}, data).loc["t"]).all()
    original, changed = data.loc[np.repeat(data.index, 10)].reset_index(drop=True), seen[-1]
    pd.testing.assert_series_equal(changed.dtypes, data.dtypes)
    unchanged = ["job", "since", "member", "flag"]
    pd.testing.assert_frame_equal(changed[unchanged], original[unchanged])
    assert (changed["size"] != original["size"]).all()
    np.testing.assert_array_equal(changed["age"].ne(original["age"]).fillna(False), original["age"].notna())
    # Copies of a row whose only number is missing are not changed at all.
    ages = pd.DataFrame({"age": [np.nan, *np.linspace(1, 2, 40)]})
    with pytest.warns(UserWarning, match="left out 1 of 41 instances"):
        explain = {"t": TExplainer(lambda X: X["age"].fillna(0), ages)}
        metrics.stability(lambda X: X["age"].fillna(0), explain, ages)
    # A gap is as different from all numbers as another category would be.
    few = pd.DataFrame({"age": [1.0, np.nan, 1.1, np.nan, 5.0], "size": 1.0})
    neighbors = {"t": lambda X, target: np.array([[1.0, 0]] * 5) * [[1], [-1], [1], [-1], [1]]}
    result = metrics.consistency(lambda X: X["age"].fillna(3) / 2, neighbors, few, n_neighbors=1, per_instance=True)
    np.testing.assert_array_equal(result["t", "cai"], 1)


def test_metrics_do_not_need_values_in_the_data(split, mlp):
    """A column can be empty in the background data, but not in the instances, or the other way round."""
    rows = split[1][:30].assign(extra=np.arange(30) % 7)
    empty = split[0].assign(extra=np.nan)

    def model(X):
        return mlp.predict_proba(X[split[0].columns])

    for X, data in ((rows, empty), (empty[:30], rows)):
        explainers = {"t": TExplainer(model, data)}
        assert np.isfinite(metrics.stability(model, explainers, X, data, noise=0.001).loc["t"]).all()
        assert np.isfinite(metrics.prediction_gap(model, explainers, X, data).loc["t"]).all()
