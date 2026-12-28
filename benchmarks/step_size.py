"""
How the step and the attribution of T-Explainer trade accuracy, faithfulness and stability. Justifies their defaults.

The results contain PGI and PGU as improvements over a random ranking of the features: higher is better for both. The
accuracy is that of the slopes of ``"gradient"``, for synthetic data whose true slopes are known.

Usage: python benchmarks/step_size.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from problems import MODELS, available, fit, load

from texplainer import TExplainer
from xai_evaluation import metrics

STEPS = (0.01, 0.03, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0)


def evaluate(name: str, kind: str) -> pd.DataFrame:
    warnings.simplefilter("ignore")
    problem = load(name)
    model = fit(kind, problem)
    X, data = problem.X_test.iloc[:100], problem.X_train
    explainers = {
        (attribution, step): TExplainer(
            model, data, attribution=attribution, step=step, categorical_features=problem.categories
        )
        for attribution in ("symmetric", "taylor")
        for step in STEPS
    }
    options = {"data": data, "categorical_features": problem.categories}
    gaps = metrics.prediction_gap(model, explainers, X, **options)
    results = gaps.drop(index="random ranking")
    results["pgi"] -= gaps.loc["random ranking", "pgi"]
    results["pgu"] = gaps.loc["random ranking", "pgu"] - results["pgu"]
    results["correlation"] = metrics.faithfulness_correlation(model, explainers, X, **options)
    results["error"] = metrics.local_accuracy(model, explainers, X)["error"]
    results["sensitivity"] = metrics.stability(model, explainers, X, data, n_samples=5)["sensitivity"]
    if problem.slopes is not None:
        truth = problem.slopes[: len(X)]
        accuracy = {}
        for step in STEPS:
            explain = TExplainer(model, data, attribution="gradient", step=step)
            slopes = explain(X, None if problem.regression else 1).gradients
            lengths = np.linalg.norm(slopes, axis=1) * np.linalg.norm(truth, axis=1)
            cosine = np.einsum("ij,ij->i", slopes, truth) / np.where(lengths > 0, lengths, 1)
            accuracy["gradient", step] = np.median(cosine)
        results = pd.concat([results, pd.Series(accuracy).to_frame("accuracy")])
    results.index = pd.MultiIndex.from_tuples(results.index, names=["attribution", "step"])
    return results.reset_index().assign(data=name, model=kind)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Medians over all models of what each combination of attribution and step loses compared with the best one."""
    groups = results.groupby(["data", "model"])
    loss = results[["attribution", "step"]].assign(
        **{
            "accuracy lost": groups["accuracy"].transform("max") - results["accuracy"],
            "pgi lost": 1 - results["pgi"] / groups["pgi"].transform("max"),
            "pgu lost": 1 - results["pgu"] / groups["pgu"].transform("max"),
            "correlation lost": groups["correlation"].transform("max") - results["correlation"],
            "error": results["error"],
            "times least sensitivity": results["sensitivity"] / groups["sensitivity"].transform("min"),
        }
    )
    return loss.groupby(["attribution", "step"], sort=False).median()


def compare(results: pd.DataFrame) -> pd.Series:
    """Share of the models for which the default attribution is better than ``"taylor"``, with the default step."""
    default = results[results["step"] == 0.3].set_index(["data", "model", "attribution"]).unstack("attribution")
    signs = {"error": -1, "correlation": 1, "sensitivity": -1, "pgi": 1, "pgu": 1}
    return pd.Series(
        {m: (sign * (default[m, "symmetric"] - default[m, "taylor"]) > 0).mean() for m, sign in signs.items()}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="number of processes")
    jobs = parser.parse_args().jobs
    problems = [(name, kind) for name in available() for kind in MODELS]
    table = pd.concat(Parallel(n_jobs=jobs)(delayed(evaluate)(*problem) for problem in problems))
    columns = ["data", "model", "attribution", "step", "accuracy", "pgi", "pgu", "correlation", "error", "sensitivity"]
    table.reindex(columns=columns).to_csv(
        Path(__file__).parent / "results/step_size.csv", index=False, float_format="%.5g"
    )
    print(f"{len(problems)} models")
    print(summarize(table).round(3).to_string())
    print("\nShare of the models for which the default attribution is better than 'taylor':")
    print(compare(table).round(3).to_string())
