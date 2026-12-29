from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from texplainer import Explanation, TExplainer, plots
from xai_evaluation.datasets import make_categorical


@pytest.fixture(scope="module")
def explanation(split, mlp):
    X_train, X_test, _ = split
    return TExplainer(mlp, X_train)(X_test, target=1)


def test_selecting_rows(explanation):
    assert len(explanation[3]) == 1
    assert len(explanation[-5:]) == 5
    positive = explanation[explanation.predictions > 0]
    assert (positive.predictions > 0).all()
    assert positive.output == explanation.output
    np.testing.assert_array_equal(explanation[3].values[0], explanation.values[3])
    assert explanation[3].index[0] == explanation.index[3]
    assert explanation[3].remainder == explanation.remainder[3]


def test_tables(explanation):
    frame = explanation.to_frame()
    assert list(frame.columns) == ["core_1", "core_2", "noise_1", "noise_2"]
    np.testing.assert_array_equal(frame.index, explanation.index)
    ranking = explanation.ranking(2)
    assert (np.diff(ranking.abs()) <= 0).all()
    assert ranking.to_dict() == frame.iloc[2].to_dict()
    assert ranking.name == explanation.index[2]


def test_repr_is_short(explanation):
    assert repr(explanation) == "<Explanation of 80 predictions, 4 features, effects on the log-odds>"


def test_plots(explanation):
    pytest.importorskip("shap")
    converted = explanation.to_shap()
    for part in ("values", "base_values", "data"):
        np.testing.assert_array_equal(getattr(converted, part), getattr(explanation, part))
    assert list(converted.feature_names) == list(explanation.feature_names)
    waterfall = plots.waterfall(explanation, 1)
    assert waterfall.has_data()
    assert waterfall.get_xlabel() == "Effects on the log-odds of target 1"
    does_not_add_up = plots.waterfall(replace(explanation, values=explanation.values * 2), 1)
    prediction = f"{explanation.predictions[1]:.3f}".replace("-", "\N{MINUS SIGN}")
    assert does_not_add_up.get_xlabel() == f"Effects on the log-odds of target 1. The prediction is {prediction}"
    assert plots.beeswarm(explanation).get_xlabel() == "Effect on the log-odds of target 1"
    assert plots.beeswarm(explanation, label="Effect").get_xlabel() == "Effect"


@pytest.mark.parametrize("name", ["x", "a name that is too long for the margin of a figure"])
def test_plots_show_all_texts(explanation, name):
    pytest.importorskip("shap")
    renamed = replace(explanation, feature_names=[f"{name} {i}" for i in range(4)])
    for axes in (plots.waterfall(renamed, 1), plots.beeswarm(renamed)):
        figure = axes.figure
        assert figure.get_size_inches()[0] >= 8  # as large as SHAP makes it
        assert len({other.get_position().y0 for other in figure.axes}) == 1  # also the legend of the colors
        for _ in range(2):
            texts = figure.get_tightbbox()
            assert (texts.min >= 0).all()
            assert (texts.max <= figure.get_size_inches()).all()
            figure.tight_layout()  # as many scripts do


def test_merged_columns_are_one_feature():
    X, y = make_categorical(60, n_categories=3, random_state=0)
    colors = list(X.columns[:3])
    model = LogisticRegression().fit(X, y)
    explanation = TExplainer(model, X, categorical_features=[colors])(X, target=1)
    merged = explanation.merge({"color": colors, "both": ["core_2", "noise_1"], "last": ["noise_2"]})
    frame, parts = merged.to_frame(), explanation.to_frame()
    others = [name for name in X.columns if name not in [*colors, "core_2", "noise_1", "noise_2"]]
    assert list(frame.columns) == ["color", *others, "both", "last"]
    np.testing.assert_array_equal(frame["color"], parts[colors].sum(axis=1))
    np.testing.assert_array_equal(frame["both"], parts["core_2"] + parts["noise_1"])
    np.testing.assert_array_equal(frame[[*others, "last"]], parts[[*others, "noise_2"]])
    np.testing.assert_allclose(merged.reconstruction, merged.predictions)
    assert merged.ranking(3).abs().iloc[0] == frame.iloc[3].abs().max()

    data = pd.DataFrame(merged.data, columns=frame.columns)
    assert list(data["color"]) == list(X[colors].idxmax(axis=1))
    assert data["both"][0] == f"{X['core_2'].iloc[0]:g}, {X['noise_1'].iloc[0]:g}"
    np.testing.assert_array_equal(data["last"].astype(float), X["noise_2"])
    slopes = pd.DataFrame(merged.gradients, columns=frame.columns)
    assert slopes[["color", "both"]].isna().all(axis=None)
    np.testing.assert_array_equal(slopes["last"], pd.DataFrame(explanation.gradients, columns=X.columns)["noise_2"])

    in_other_order = explanation.merge({"color": [colors[2], colors[0], colors[1]]})
    assert list(in_other_order.data[:, 0]) == list(data["color"])

    without_first = TExplainer(model.predict_proba, X, log_odds=True)(X).merge({"color": colors[1:]})
    is_first = X[colors[0]].to_numpy() == 1
    assert set(without_first.data[is_first, 1]) == {"other"}
    assert "other" not in without_first.data[~is_first, 1]


def test_columns_to_merge_are_validated(explanation):
    first, second = explanation.feature_names[:2]
    for groups, message in (
        ({"a": [first, "x"]}, r"unknown columns of 'a': \['x'\]"),
        ({"a": []}, "'a' has no columns"),
        ({"a": [first], "b": [second, first]}, "only one feature"),
        ({second: [first]}, f"a column {second!r} already"),
    ):
        with pytest.raises(ValueError, match=message):
            explanation.merge(groups)
    renamed = explanation.merge({first: [first, second]})
    assert list(renamed.feature_names) == [first, *explanation.feature_names[2:]]
    assert explanation.merge({"in another order": [second, first]}).feature_names[0] == "in another order"
    again = renamed.merge({"three": [first, explanation.feature_names[2]]})
    assert again.data[0, 0] == ", ".join(f"{value:g}" for value in explanation.data[0, :3])
    np.testing.assert_allclose(again.values[:, 0], explanation.values[:, :3].sum(axis=1))


def test_plots_of_merged_columns(explanation):
    pytest.importorskip("shap")
    first, second = explanation.feature_names[:2]
    merged = explanation.merge({"both": [first, second]})
    labels = [label.get_text() for label in plots.waterfall(merged, 2).get_yticklabels()]
    assert any(label.startswith(f"{merged.data[2, 0]} = both") for label in labels)
    assert "both" in [label.get_text() for label in plots.beeswarm(merged).get_yticklabels()]


def test_plots_of_several_classes_are_reported(split, mlp):
    pytest.importorskip("shap")
    explanation = TExplainer(mlp, split[0])(split[1])
    assert set(explanation.targets) == {0, 1}
    with pytest.warns(UserWarning, match="mixes the effects on different targets"):
        assert plots.beeswarm(explanation).get_xlabel() == "Effect on the log-odds"
    regression = TExplainer(lambda X: X.sum(axis=1), split[0])(split[1])
    assert plots.beeswarm(regression).get_xlabel() == "Effect on the prediction"


def test_plots_of_a_single_probability_name_no_class(split, mlp):
    """The only output is number 0, but usually the probability of class 1."""
    pytest.importorskip("shap")
    X_train, X_test, _ = split
    single = TExplainer(lambda X: mlp.predict_proba(X)[:, 1], X_train, log_odds=True)(X_test)
    assert single.n_outputs == single[:3].n_outputs == 1
    assert plots.waterfall(single).get_xlabel() == "Effects on the log-odds"
    assert plots.beeswarm(single).get_xlabel() == "Effect on the log-odds"
    both = TExplainer(mlp.predict_proba, X_train, log_odds=True)(X_test, 0)
    assert both.n_outputs == 2
    assert plots.waterfall(both).get_xlabel() == "Effects on the log-odds of target 0"
    assert plots.waterfall(replace(both, n_outputs=None)).get_xlabel() == "Effects on the log-odds of target 0"
    quantities = TExplainer(lambda X: X.to_numpy()[:, :2], X_train)(X_test, 1)
    assert plots.waterfall(quantities).get_xlabel() == "Effects on the prediction of target 1"


@pytest.mark.filterwarnings("ignore:This plot mixes the effects")
@pytest.mark.parametrize("attribution", ["gradient", "gradient_x_input"])
def test_slopes_have_no_waterfall(split, mlp, attribution):
    pytest.importorskip("shap")
    slopes = TExplainer(mlp, split[0], attribution=attribution)(split[1])
    assert np.isnan(slopes.base_values).all()
    with pytest.raises(ValueError, match="do not add up"):
        plots.waterfall(slopes)
    assert plots.beeswarm(slopes).has_data()


def test_names_can_be_an_array():
    ones, names = np.ones(2), np.array(["a", "b", "c"])
    explanation = Explanation(np.ones((2, 3)), ones, np.ones((2, 3)), ones, ones, np.arange(2), names)
    assert list(explanation[1].to_frame().columns) == ["a", "b", "c"]


def test_gradients_are_optional():
    one = np.ones(2)
    explanation = Explanation(np.eye(2), one, np.eye(2), one, one, np.arange(2), ["a", "b"])
    assert explanation[0].gradients is None
    np.testing.assert_array_equal(explanation.reconstruction, [2, 2])
