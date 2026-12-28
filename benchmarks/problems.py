"""Data sets and models shared by the benchmarks."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import xgboost
from scipy.special import expit
from scipy.stats import norm
from sklearn import datasets as skl
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor

from xai_evaluation.datasets import make_4ft, make_clusters

DATA = Path(__file__).parents[1] / "data"


class Problem(NamedTuple):
    """Training and test data, min-max normalized with the ranges of the training data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    slopes: np.ndarray | None
    """
    Slope of the target (log-odds of class 1) along each normalized feature, for every test instance.
    For ``clusters``, only the direction is known, and not the size.
    """
    categories: list[list[str]]
    """Groups of one-hot columns."""

    @property
    def regression(self) -> bool:
        return self.y_train.dtype.kind == "f"


class Function(NamedTuple):
    """A target with known slopes, as a function of independent features ``u`` that are uniform between 0 and 1."""

    n_features: int
    target: Callable
    slopes: Callable
    classify: bool = False


def _bump(u):
    return 8 * np.exp(-((u[0] - 0.5) ** 2 + (u[1] - 0.5) ** 2) / 0.08)


FUNCTIONS = {
    "friedman": Function(
        10,
        lambda u: 10 * np.sin(np.pi * u[0] * u[1]) + 20 * (u[2] - 0.5) ** 2 + 10 * u[3] + 5 * u[4],
        lambda u: [
            10 * np.pi * np.cos(np.pi * u[0] * u[1]) * u[1],
            10 * np.pi * np.cos(np.pi * u[0] * u[1]) * u[0],
            40 * (u[2] - 0.5), 10, 5, 0, 0, 0, 0, 0,
        ],
    ),
    # A periodic effect: moving the first feature across its whole range changes nothing.
    "wave": Function(
        4,
        lambda u: 3 * np.cos(2 * np.pi * u[0]) + 4 * u[1] - 2,
        lambda u: [-6 * np.pi * np.sin(2 * np.pi * u[0]), 4, 0, 0],
        classify=True,
    ),
    "sine": Function(
        6,
        lambda u: np.sin(6 * u[0]) + 3 * u[1] - 2 * u[2],
        lambda u: [6 * np.cos(6 * u[0]), 3, -2, 0, 0, 0],
    ),
    "bump": Function(
        6,
        lambda u: _bump(u) + 2 * u[2],
        lambda u: [-_bump(u) * (u[0] - 0.5) / 0.04, -_bump(u) * (u[1] - 0.5) / 0.04, 2, 0, 0, 0],
    ),
}  # fmt: skip


def _known(name: str, distribution: str):
    """Data for one of ``FUNCTIONS`` whose features follow the given distribution."""
    function = FUNCTIONS[name]
    random = np.random.default_rng(0)
    u = random.random((1500, function.n_features))
    if distribution == "uniform":
        x, density = u, np.ones_like(u)
    else:
        x = norm.ppf(u)
        density = norm.pdf(x)
        if distribution == "lognormal":
            x = np.exp(x)
            density = density / x
    y = function.target(u.T)
    # The slope along x is the slope along u times du/dx, which is the density of x.
    slopes = np.column_stack([np.broadcast_to(s, 1500) for s in function.slopes(u.T)]) * density
    if function.classify:
        y = (random.random(1500) < expit(y)).astype(int)
    else:
        y = y + random.normal(0, 0.2, 1500)
        y, slopes = (y - y.mean()) / y.std(), slopes / y.std()
    return pd.DataFrame(x, columns=[f"x{i + 1}" for i in range(x.shape[1])]), pd.Series(y), slopes


def _csv(name: str):
    data = pd.read_csv(DATA / f"{name}.csv", nrows=5000)
    return data.iloc[:, :-1], data.iloc[:, -1].astype(int), None


def _sklearn(load: Callable, dtype: type):
    data = load(as_frame=True)
    return data.data, _target(data.target, dtype), None


def _openml(number: int, dtype: type):
    data = skl.fetch_openml(data_id=number, data_home=DATA, as_frame=True, parser="auto")
    rows = np.random.default_rng(0).permutation(len(data.data))[:5000]
    numeric = data.data.select_dtypes("number").dropna(axis=1).astype(float)
    return numeric.iloc[rows], _target(data.target.iloc[rows], dtype), None


def _target(y: pd.Series, dtype: type) -> pd.Series:
    """Standardized numbers for regression, and 0, 1, ... for the classes."""
    if dtype is int:
        return pd.Series(pd.factorize(y, sort=True)[0], index=y.index)
    y = y.astype(float)
    return (y - y.mean()) / y.std()


# Numbers of data sets at https://www.openml.org. They are downloaded to ``data`` when they are used for the first time.
CLASSIFICATION = {
    "biodegradation": 1494,
    "blood donors": 1464,
    "eeg": 1471,
    "electricity": 151,
    "ionosphere": 59,
    "magic telescope": 1120,
    "pen digits": 32,
    "phoneme": 1489,
    "pima diabetes": 37,
    "satellite image": 182,
    "segment": 40984,
    "sonar": 40,
    "spambase": 44,
    "steel plates": 1504,
    "vehicle": 54,
}
REGRESSION = {
    "abalone": 183,
    "airfoil": 44957,
    "bike sharing": 44063,
    "california housing": 44977,
    "concrete": 44959,
    "cpu activity": 197,
    "energy efficiency": 44960,
    "kin8nm": 189,
    "superconductivity": 43174,
    "wine quality": 287,
}
PUBLIC = ("banknote", "german credit", "higgs", "breast cancer", "wine", "digits", "diabetes")
PUBLIC += (*CLASSIFICATION, *REGRESSION)

SOURCES: dict[str, Callable] = {
    "4-FT": lambda: (*make_4ft(500, random_state=0), None),
    "clusters": lambda: make_clusters(150, random_state=564),
    "breast cancer": lambda: _sklearn(skl.load_breast_cancer, int),
    "wine": lambda: _sklearn(skl.load_wine, int),
    "digits": lambda: _sklearn(skl.load_digits, int),
    "diabetes": lambda: _sklearn(skl.load_diabetes, float),
    # Data of the paper, which paper_data.py rebuilds. Skipped if the files are missing.
    "20-FT": lambda: _csv("20ft"),
    "16-FT": lambda: _csv("16ft"),
    "banknote": lambda: _csv("banknote"),
    "german credit": lambda: _csv("german"),
    "higgs": lambda: _csv("higgs"),
}
SOURCES |= {name: partial(_openml, number, int) for name, number in CLASSIFICATION.items()}
SOURCES |= {name: partial(_openml, number, float) for name, number in REGRESSION.items()}
SOURCES |= {
    f"{name}, {distribution}": partial(_known, name, distribution)
    for name in FUNCTIONS
    for distribution in ("uniform", "normal", "lognormal")
}


def load(name: str) -> Problem:
    X, y, slopes = SOURCES[name]()
    rows = np.arange(len(X))
    train, test = train_test_split(rows, train_size=0.8, random_state=0, stratify=None if y.dtype.kind == "f" else y)
    train = train[:1200]
    low = X.iloc[train].min()
    extent = (X.iloc[train].max() - low).replace(0, 1)
    normalized = (X - low) / extent
    return Problem(
        normalized.iloc[train],
        normalized.iloc[test].clip(0, 1),
        y.iloc[train],
        None if slopes is None else slopes[test] * extent.to_numpy(),
        _categories(X) if name == "german credit" else [],
    )


def _categories(X: pd.DataFrame) -> list[list[str]]:
    encoded = [column for column in X.columns if "_" in column]
    prefixes = dict.fromkeys(column.split("_")[0] for column in encoded)
    return [[column for column in encoded if column.startswith(f"{prefix}_")] for prefix in prefixes]


def available() -> list[str]:
    names = []
    for name, source in SOURCES.items():
        try:
            source()
        except OSError as error:  # no such file, or no connection
            print(f"skipping {name}: {error}")
        else:
            names.append(name)
    return names


def fit(kind: str, problem: Problem) -> BaseEstimator:
    """Fit a neural network, boosted trees, or a random forest, with one thread each."""
    regression = problem.regression
    rounds = 150 if regression or problem.y_train.nunique() == 2 else 50  # each fits one tree per class
    network = {"hidden_layer_sizes": (64, 64, 64), "max_iter": 400, "random_state": 0}
    trees = {"n_estimators": rounds, "max_depth": 4, "learning_rate": 0.1, "n_jobs": 1, "random_state": 0}
    forest = {"n_estimators": 200, "min_samples_leaf": 3, "n_jobs": 1, "random_state": 0}
    model = {
        "network": lambda: MLPRegressor(**network) if regression else MLPClassifier(**network),
        "boosted trees": lambda: xgboost.XGBRegressor(**trees) if regression else xgboost.XGBClassifier(**trees),
        "random forest": lambda: RandomForestRegressor(**forest) if regression else RandomForestClassifier(**forest),
    }[kind]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(problem.X_train, problem.y_train)


MODELS = ("network", "boosted trees", "random forest")
