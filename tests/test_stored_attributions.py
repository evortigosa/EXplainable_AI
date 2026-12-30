"""
Stored attributions, to notice if a change of the code alters them unintentionally.
The models and their data are formulas, and so the same on every computer and with every version of the libraries. After
an intended change, ``python tests/test_stored_attributions.py`` prints the new numbers.
"""

import numpy as np
import pandas as pd
import pytest

from texplainer import TExplainer


def table(first, last):
    """Rows of features: a bell curve, a long tail with codes for gaps, counts, many zeros, 0 or 1, three codes."""
    a, b, c, d, e, f = (np.arange(first, last)[:, None] * np.sqrt([2, 3, 5, 7, 11, 13]) % 1).T
    bell, tail = np.log(a / (1 - a)), np.where(c + d < 1.8, 1 / (1.001 - b), -999)
    return np.column_stack([bell, tail, np.floor(9 * c), np.where(d < 0.4, 0, d), e < 0.3, np.floor(4 * f) % 3])


def as_frame(X):
    """The same rows with a gap in every fifth of them, dates instead of the counts, and text instead of the codes."""
    X = pd.DataFrame(X, columns=list("abcdef"))
    tail, dates = X["b"].where((X["b"] > 0) & (X["a"] < 1.5)), pd.to_timedelta(7 * X["c"], unit="D")
    return X.assign(b=tail, c=pd.Timestamp("2026-01-05") + dates, f=X["f"].map({0: "red", 1: "green", 2: "blue"}))


def as_matrix(X):
    counts = (X["c"] - pd.Timestamp("2026-01-05")).dt.days / 7
    return X.assign(b=X["b"].fillna(-999), c=counts, f=X["f"].map({"red": 0, "green": 1, "blue": 2})).to_numpy(float)


def network(X):
    """Probabilities of three classes."""
    tail = np.where(X[:, 1] < 0, 0.4, 1 - 1 / np.maximum(X[:, 1], 1))
    inputs = np.column_stack([X[:, 0] / 5, tail, X[:, 2] / 8, X[:, 3], X[:, 4], X[:, 5] == 1]) - 0.5
    weights = 3 * np.sin(np.arange(1, 46))
    scores = np.exp(np.tanh(inputs @ weights[:30].reshape(6, 5)) @ weights[30:].reshape(5, 3))
    return scores / scores.sum(axis=1, keepdims=True)


def trees(X):
    """The sum of three decision trees."""
    a, b, c, d, e, f = X.T
    first = np.where(a < -0.6, np.where(c < 2.5, 1, -0.5), np.where(b < 2.2, 0.3, 2))
    second = np.where(d < 0.01, np.where(e < 0.5, -1, 0.4), np.where(a < 0.9, 0.8, 1.7))
    third = np.where(f == 1, np.where(b < 6.1, 0, 1.5), np.where(c < 5.5, 0.6, np.where(d < 0.8, -0.9, 2.2)))
    return first + second + third


CASES = {
    "network": (network, {"log_odds": True, "categorical_features": [[5]]}),
    "trees": (trees, {}),
    "taylor": (network, {"log_odds": True, "attribution": "taylor"}),
    "gradient": (network, {"log_odds": True, "attribution": "gradient"}),
    "table": (lambda X: network(as_matrix(X)), {"log_odds": True}),
}
EXPECTED = {
    "network": [
        [0.62191, 1.02489, 0.70757, 0.03998, 0.57149, 3.20400],
        [1.92684, -0.04486, 0.15238, 0.88846, 0.43649, -0.23366],
        [-0.81080, 2.73091, -1.01295, 1.44889, -2.04739, 0.24194],
    ],
    "trees": [
        [0.19039, 0.59419, 0.33712, 0.59697, -0.09807, -0.21385],
        [0.45701, -0.50471, 0.21935, -1.39520, -0.33862, 0.06892],
        [1.17155, 0.93389, 0.16750, 1.96429, 0.17991, 0.08962],
    ],
    "taylor": [
        [0.02939, -0.67253, -0.75053, -0.61366, 1.42174, 0.00000],
        [5.73264, -2.00874, -0.01690, 4.36765, 1.26536, 0.46534],
        [-2.30942, 2.44290, -1.78327, 2.29948, -4.37483, 0.00000],
    ],
    "gradient": [
        [3.95944, 47.08198, 3.02482, -6.05359, -4.73912, 0.00000],
        [27.96288, 51.65285, -9.01485, -14.67694, -4.21787, -1.23678],
        [-2.52736, -0.04372, -3.52721, 3.73545, -6.24975, 4.70455],
    ],
    "table": [
        [0.60945, 0.92865, 0.95306, 0.03433, 0.46059, 3.27717],
        [1.68116, -0.43549, 0.28520, 0.39617, 0.42397, -0.11949],
        [-1.08993, -0.07797, -1.33355, 0.10147, -1.05392, -0.48342],
    ],
}


def attributions(case):
    """For two usual rows, and for one with values beyond the data."""
    model, options = CASES[case]
    data, rows = table(1, 401), np.vstack([table(501, 503), [9, 60, 8, 0.97, 1, 2]])
    if case == "table":
        data, rows = as_frame(data), as_frame(rows)
    return TExplainer(model, data, **options)(rows, 0).values


@pytest.mark.filterwarnings("ignore:These attributions can be far off")
@pytest.mark.parametrize("case", CASES)
def test_attributions_stay_the_same(case):
    np.testing.assert_allclose(attributions(case), EXPECTED[case], rtol=0, atol=1e-5)


if __name__ == "__main__":
    for case in CASES:
        lines = [f"        [{', '.join(f'{value:.5f}' for value in row)}]," for row in attributions(case)]
        print(f'    "{case}": [', *lines, "    ],", sep="\n")
