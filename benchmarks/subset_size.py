"""
Does the comparison of explainers depend on how many features ``metrics.faithfulness_correlation`` replaces at once?

By default, it replaces half of them. This suits explainers that divide the effect of an interaction equally, as SHAP
and T-Explainer do. Here it also replaces a quarter and three quarters of the features.

Usage: python benchmarks/subset_size.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from explainers import explainers_for
from joblib import Parallel, delayed
from problems import MODELS, PUBLIC, available, fit, load

from xai_evaluation import metrics

SHARES = {"quarter": 0.25, "half": 0.5, "three quarters": 0.75}


def evaluate(name: str, kind: str, label: str) -> dict:
    """The correlation for each share of the features, always for the same explanations."""
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    np.random.seed(0)  # noqa: NPY002
    problem = load(name)
    model = fit(kind, problem)
    X = problem.X_test.iloc[:100]
    target = None if problem.regression else model.predict(X)
    explanation = explainers_for(kind, problem)[label](model)(X, target)
    explain = {label: lambda X, target: explanation}
    options = {"data": problem.X_train, "categorical_features": problem.categories}
    n_features = X.shape[1] - sum(len(columns) - 1 for columns in problem.categories)
    result = {"data": name, "model": kind, "explainer": label}
    for share, size in SHARES.items():
        subset_size = min(max(round(size * n_features), 1), n_features - 1)
        correlation = metrics.faithfulness_correlation(model, explain, X, subset_size=subset_size, **options)
        result[share] = correlation.loc[label, "correlation"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="number of processes")
    jobs = parser.parse_args().jobs
    problems = {name: load(name) for name in available()}
    tasks = [
        (name, kind, label) for kind in MODELS for name, p in problems.items() for label in explainers_for(kind, p)
    ]
    results = pd.DataFrame(Parallel(n_jobs=jobs)(delayed(evaluate)(*task) for task in tasks))
    results.to_csv(Path(__file__).parent / "results/subset_size.csv", index=False, float_format="%.5g")
    public = results[results["data"].isin(PUBLIC)]
    print(public.groupby(["model", "explainer"], sort=False).median(numeric_only=True).round(3).to_string())
