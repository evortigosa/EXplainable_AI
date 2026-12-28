"""
T-Explainer against SHAP, LIME and gradient-based methods.

Usage: python benchmarks/explainers.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from problems import MODELS, PUBLIC, Problem, available, fit, load

from texplainer import TExplainer
from xai_evaluation import Explanation, metrics
from xai_evaluation.baselines import captum_explainer, lime_explainer, shap_explainer


def explainers_for(kind: str, problem: Problem) -> dict[str, Callable]:
    """
    How to build every explainer from the model.

    Explanations of different outputs cannot be compared. Here all are of log-odds or, for random forests, of
    probabilities. The methods of Captum explain logits if there are more than two classes, and are left out then.
    """
    data = problem.X_train
    classifier = not problem.regression
    multiclass = classifier and problem.y_train.nunique() > 2
    log_odds = classifier and kind != "random forest"
    tree = kind == "random forest" or (kind == "boosted trees" and not multiclass)  # where TreeSHAP is exact

    def ours(**options):
        return lambda model: TExplainer(model, data, categorical_features=problem.categories, **options)

    def captum(method, **options):
        return lambda model: captum_explainer(model, data, method, **options)

    explainers = {
        "T-Explainer": ours(log_odds=log_odds),
        "T-Explainer, no further values": ours(log_odds=log_odds, further_values=0),
        "T-Explainer, taylor": ours(log_odds=log_odds, attribution="taylor"),
        "SHAP": lambda model: shap_explainer(model, data.sample(100, random_state=0), tree=tree, log_odds=log_odds),
        "LIME": lambda model: lime_explainer(model, data, log_odds=log_odds, categorical_features=problem.categories),
    }
    if kind == "network":
        fewest = 2 * data.shape[1] + 1
        explainers["SHAP, fewest evaluations"] = lambda model: shap_explainer(
            model, data.sample(100, random_state=0), log_odds=log_odds, max_evals=fewest
        )
        explainers["SHAP, equal cost"] = lambda model: shap_at_equal_cost(
            model, data, problem.X_test.iloc[:100], log_odds=log_odds, categorical_features=problem.categories
        )
    if kind == "network" and not multiclass:
        explainers["Gradient"] = captum("Saliency", abs=False)
        explainers["Input x Gradient"] = captum("InputXGradient")
        explainers["Integrated Gradients"] = captum("IntegratedGradients", baselines=data.mean())
        # The same, but for baselines and points that are drawn at random from the data and from the ways to them.
        explainers["Expected Gradients"] = captum("GradientShap", baselines=data, n_samples=500, stdevs=0.0)
        explainers["DeepLIFT"] = captum("DeepLift", baselines=data.mean())
        explainers["DeepLIFT SHAP"] = captum("DeepLiftShap", baselines=data.sample(100, random_state=0))
    return explainers


def shap_at_equal_cost(model, data: pd.DataFrame, X: pd.DataFrame, log_odds: bool, **options) -> Callable:
    """
    SHAP with as many predictions as T-Explainer needs to explain ``X``, including those for its creation.

    SHAP makes the fewest evaluations for every instance, and compares with as many rows as the predictions allow. The
    time to create this explainer means nothing, because it includes counting the predictions of T-Explainer.
    """
    calls = []

    def counted(rows):
        calls.append(len(rows))
        return model.predict_proba(rows) if hasattr(model, "predict_proba") else model.predict(rows)

    TExplainer(counted, data, log_odds=log_odds, **options)(X)
    fewest = 2 * data.shape[1] + 1
    n_rows = max(1, round(sum(calls) / fewest / len(X)))
    return shap_explainer(model, data.sample(n_rows, random_state=0), log_odds=log_odds, max_evals=fewest)


def evaluate(name: str, kind: str, label: str) -> dict:
    """All scores of one explainer for one model."""
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)  # as for the other explainers, to compare times
    # Captum draws the samples for Expected Gradients from the global generator.
    np.random.seed(0)  # noqa: NPY002
    problem = load(name)
    model = fit(kind, problem)
    create = explainers_for(kind, problem)[label]
    create(model)  # the first call of anything can take longer, because libraries compile code and reserve memory
    start = time.process_time()  # of the processor, so that other programs do not matter
    explain = create(model)
    creation = time.process_time() - start
    X = problem.X_test.iloc[:100]
    target = np.zeros(len(X), dtype=int) if problem.regression else model.predict(X)
    explain(X.iloc[:2], target[:2])
    seconds = []
    # These also draw new numbers in every call.
    slow = label.startswith("SHAP") or label in ("LIME", "Expected Gradients")
    for _ in range(1 if slow else 10):
        start = time.process_time()
        explanation = explain(X, target)
        seconds.append(time.process_time() - start)

    once = {label: lambda X, target: explanation}
    options = {"data": problem.X_train, "categorical_features": problem.categories}
    gaps = metrics.prediction_gap(model, once, X, **options)
    result = {"data": name, "model": kind, "explainer": label, **gaps.loc[label]}
    result |= gaps.loc["random ranking"].add_prefix("random ")
    result |= metrics.faithfulness_correlation(model, once, X, **options).loc[label]
    # Integrated Gradients and DeepLIFT explain the difference to the average instance.
    options |= {"data": problem.X_train.mean().to_frame().T, "n_rows": 1}
    result["correlation to average"] = metrics.faithfulness_correlation(model, once, X, **options)["correlation"][label]
    result |= metrics.stability(model, {label: explain}, X, problem.X_train, n_samples=3).loc[label]
    result |= {"ms": 1000 * np.median(seconds) / len(X), "ms to create": 1000 * creation}
    result["output"] = getattr(explanation, "output", "probability")
    if hasattr(explanation, "base_values"):
        result["error"] = metrics.local_accuracy(model, once, X).loc[label, "error"]
    if getattr(explanation, "remainder", None) is not None:
        result["remainder"] = remainder(model, explanation, X)
    return result


def remainder(model, explanation: Explanation, X: pd.DataFrame) -> float:
    """How much of the predictions T-Explainer had to divide: the error of the sum if it had not done so."""
    before = replace(explanation, base_values=explanation.base_values - explanation.remainder)
    return metrics.local_accuracy(model, {"before": lambda X, target: before}, X).loc["before", "error"]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """
    Medians over the data sets.

    PGI and PGU are on a scale from 0 for a random ranking of the features to 1 for SHAP values. Sensitivity is relative
    to SHAP values.
    """
    problem = ["data", "model"]
    shap = results[results["explainer"] == "SHAP"].set_index(problem)[["pgi", "pgu", "sensitivity"]]
    shap = results[problem].join(shap, on=problem)
    columns = ["correlation", "correlation to average", "error", "res", "ms", "ms to create"]
    table = results[["explainer", "model", *columns]].assign(
        pgi=(results["pgi"] - results["random pgi"]) / (shap["pgi"] - results["random pgi"]),
        pgu=(results["pgu"] - results["random pgu"]) / (shap["pgu"] - results["random pgu"]),
        sensitivity=results["sensitivity"] / shap["sensitivity"],
    )
    columns = ["pgi", "pgu", *columns[:3], "sensitivity", *columns[3:]]
    return table.groupby(["model", "explainer"], sort=False)[columns].median()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="number of processes")
    jobs = parser.parse_args().jobs
    problems = {name: load(name) for name in available()}
    tasks = [
        (name, kind, label) for kind in MODELS for name, p in problems.items() for label in explainers_for(kind, p)
    ]
    slowest_first = sorted(tasks, key=lambda task: "SHAP" not in task[2])
    rows = Parallel(n_jobs=jobs)(delayed(evaluate)(*task) for task in slowest_first)
    order = {task: i for i, task in enumerate(tasks)}
    rows.sort(key=lambda row: order[row["data"], row["model"], row["explainer"]])
    results = pd.DataFrame(rows)
    results.to_csv(Path(__file__).parent / "results/explainers.csv", index=False, float_format="%.5g")
    public = results["data"].isin(PUBLIC)
    print("Public data sets:", summarize(results[public]).round(2).to_string(), sep="\n")
    print("\nSynthetic data sets:", summarize(results[~public]).round(2).to_string(), sep="\n")
