"""
Log-odds or probabilities? Justifies the default of ``log_odds``.

Every explanation is judged by the output that it explains (``correlation``, ``sensitivity``). ``remainder`` is the part
of the predictions that the effects of single features missed and that had to be divided, relative to their spread. PGI
and PGU measure changes of the probability for both, as improvements over a random ranking of the features: higher is
better.

Usage: python benchmarks/log_odds.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd
from explainers import remainder
from joblib import Parallel, delayed
from problems import MODELS, available, fit, load

from texplainer import TExplainer
from xai_evaluation import metrics

BETTER = {"correlation": 1, "remainder": -1, "sensitivity": -1, "pgi": 1, "pgu": 1}  # 1 if higher is better


def evaluate(name: str, kind: str) -> pd.DataFrame:
    warnings.simplefilter("ignore")
    problem = load(name)
    model = fit(kind, problem)
    X, data = problem.X_test.iloc[:100], problem.X_train
    options = {"data": data, "categorical_features": problem.categories}
    default = TExplainer(model, data)(X.iloc[:1]).output
    parts = []
    for output in ("probability", "log-odds"):
        log_odds = output == "log-odds"
        explain = {output: TExplainer(model, data, log_odds=log_odds, categorical_features=problem.categories)}
        gaps = metrics.prediction_gap(model, explain, X, **options)
        part = gaps.loc[[output]].assign(default=output == default)
        part["pgi"] -= gaps.loc["random ranking", "pgi"]
        part["pgu"] = gaps.loc["random ranking", "pgu"] - part["pgu"]
        part["correlation"] = metrics.faithfulness_correlation(model, explain, X, **options)
        part["remainder"] = remainder(model, explain[output](X), X)
        part["sensitivity"] = metrics.stability(model, explain, X, data, n_samples=3)["sensitivity"]
        parts.append(part)
    return pd.concat(parts).rename_axis("output").reset_index().assign(data=name, model=kind)


def compare(results: pd.DataFrame) -> pd.DataFrame:
    """Medians for both outputs, and the number of models for which log-odds are better."""
    table = results.set_index(["model", "data", "output"])[list(BETTER)].unstack("output")
    rows = {}
    for kind, part in table.groupby(level="model", sort=False):
        for metric, sign in BETTER.items():
            log_odds, probability = part[metric]["log-odds"], part[metric]["probability"]
            wins = (sign * (log_odds - probability) > 0).sum()
            rows[kind, metric] = {
                "log-odds": log_odds.median(),
                "probability": probability.median(),
                "log-odds better": f"{wins} of {len(part)}",
            }
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--jobs", type=int, default=4, help="number of processes")
    jobs = parser.parse_args().jobs
    problems = [(name, kind) for name in available() if not load(name).regression for kind in MODELS]
    table = pd.concat(Parallel(n_jobs=jobs)(delayed(evaluate)(*problem) for problem in problems))
    results = table[["data", "model", "output", "default", *BETTER]]
    results.to_csv(Path(__file__).parent / "results/log_odds.csv", index=False, float_format="%.5g")
    print(compare(results).to_string(float_format="{:.3f}".format))
