"""
How far are the attributions from exact SHAP values, which compare every instance with all rows of the training data?

TreeSHAP can compute these for tree ensembles. For neural networks, they are averages over about 20,000 random orders of
the features for each instance, and accurate to about 1 %. "SHAP, 100 rows" is TreeSHAP for tree ensembles, and SHAP
with its default settings for networks. SHAP at equal cost does not use the structure of the trees, but makes as many
predictions as T-Explainer.

``error`` is the sum of the absolute differences to the exact values relative to the sum of their absolute values: the
median over the instances. ``same first`` is the share of instances for which the same feature has the largest
attribution. ``wrong signs`` is the share of the important attributions that have the wrong sign. An attribution is
important if its SHAP value is at least a quarter as large as the largest one for the instance. All columns of one-hot
encoded categories are separate features here, as for TreeSHAP.

Usage: python benchmarks/exact_shap.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from explainers import shap_at_equal_cost
from joblib import Parallel, delayed
from problems import available, fit, load

from texplainer import TExplainer
from xai_evaluation.baselines import custom_explainer, lime_explainer, shap_explainer


def exact_values(model, data: pd.DataFrame, X: pd.DataFrame, target, log_odds: bool) -> np.ndarray:
    """SHAP values that compare with all rows. SHAP uses at most 100, so these are averages over parts of the data."""
    parts = [data.iloc[start : start + 100] for start in range(0, len(data), 100)]
    values = [shap_explainer(model, part, tree=True, log_odds=log_odds)(X, target).values for part in parts]
    return np.average(values, axis=0, weights=[len(part) for part in parts])


def sampled_values(predict, data: np.ndarray, x: np.ndarray, n_orders: int = 20_000) -> tuple[np.ndarray, float]:
    """
    SHAP values of any model, from about ``n_orders`` random orders of the features for each instance.

    In each of them, the features of a row of ``data`` get the values of the instance one after the other, and each time
    the output changes. All rows are used equally often, and every order also in reverse, which makes the averages of
    these changes more accurate.
    """
    random, (m, n) = np.random.default_rng(0), data.shape
    values, rounds = np.zeros(x.shape), max(1, round(n_orders / (2 * m)))
    for i, instance in enumerate(x):
        for _ in range(rounds):
            forward = random.random((m, n)).argsort(axis=1)
            for place in (forward, n - 1 - forward):  # of every feature in the order
                changed = place[:, None] < np.arange(n + 1)[:, None]
                outputs = predict(np.where(changed, instance, data[:, None]).reshape(-1, n)).reshape(m, n + 1)
                values[i] += np.take_along_axis(np.diff(outputs), place, axis=1).mean(axis=0) / (2 * rounds)
    return values, predict(data).mean()


def evaluate(name: str, kind: str) -> pd.DataFrame:
    warnings.simplefilter("ignore")
    problem = load(name)
    model = fit(kind, problem)
    X, data = problem.X_test.iloc[:100], problem.X_train
    target = None if problem.regression else model.predict(X)
    log_odds = kind != "random forest" and not problem.regression  # what TreeSHAP can explain exactly
    tree = kind != "network"
    if tree:
        exact = exact_values(model, data, X, target, log_odds)
    else:
        exact = custom_explainer(model, data, sampled_values, log_odds=log_odds)(X, target).values
    explainers = {
        "T-Explainer": TExplainer(model, data, log_odds=log_odds),
        "T-Explainer, no further values": TExplainer(model, data, log_odds=log_odds, further_values=0),
        "T-Explainer, 16 further values": TExplainer(model, data, log_odds=log_odds, further_values=16),
        "T-Explainer, taylor": TExplainer(model, data, log_odds=log_odds, attribution="taylor"),
        "SHAP, 100 rows": shap_explainer(model, data.sample(100, random_state=0), tree=tree, log_odds=log_odds),
        "SHAP, equal cost": shap_at_equal_cost(model, data, X, log_odds=log_odds),
        "LIME": lime_explainer(model, data, log_odds=log_odds),
    }
    size = np.abs(exact)
    important = size >= size.max(axis=1, keepdims=True) / 4
    rows = []
    for label, explain in explainers.items():
        values = explain(X, target).values
        row = {"data": name, "model": kind, "explainer": label}
        row["error"] = np.median(np.abs(values - exact).sum(axis=1) / size.sum(axis=1))
        row["same first"] = np.mean(np.abs(values).argmax(axis=1) == size.argmax(axis=1))
        row["wrong signs"] = np.mean((np.sign(values) != np.sign(exact))[important])
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="number of processes")
    jobs = parser.parse_args().jobs
    problems = {name: load(name) for name in available()}
    tasks = [(name, "network") for name in problems]
    # TreeSHAP does not support boosted trees with more than two classes.
    tasks += [(name, "boosted trees") for name, p in problems.items() if p.regression or p.y_train.nunique() == 2]
    tasks += [(name, "random forest") for name in problems]
    results = pd.concat(Parallel(n_jobs=jobs)(delayed(evaluate)(*task) for task in tasks))
    results.to_csv(Path(__file__).parent / "results/exact_shap.csv", index=False, float_format="%.5g")
    print(results.groupby(["model", "explainer"], sort=False).median(numeric_only=True).round(3).to_string())
