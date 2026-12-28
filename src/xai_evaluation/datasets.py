"""Synthetic classification data whose important features are known."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state


def make_4ft(n_per_class: int = 500, *, random_state: Any = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    Two informative Gaussian features and two uniform noise features (4-FT in the T-Explainer paper).
    Class 1 is centered at (-2, 2); class 0 is a narrow diagonal band through the origin.
    """
    random = check_random_state(random_state)
    core = [
        random.multivariate_normal([-2.0, 2.0], [[2.0, 0.0], [0.0, 1.0]], size=n_per_class),
        random.multivariate_normal([0.0, 0.0], [[4.1, 3.9], [3.9, 4.1]], size=n_per_class),
    ]
    noise = random.uniform(-4, 4, size=(2 * n_per_class, 2))
    X = pd.DataFrame(np.hstack([np.vstack(core), noise]), columns=["core_1", "core_2", "noise_1", "noise_2"])
    return X, pd.Series(np.repeat([1, 0], n_per_class), name="target")


def make_categorical(
    n_per_class: int = 500, *, n_categories: int = 2, p: float = 0.95, numeric: bool = True, random_state: Any = None
) -> tuple[pd.DataFrame, pd.Series]:
    """
    A one-hot encoded categorical feature that depends on the class, among numeric features.
    Each instance takes the category typical of its class with probability ``p`` and any other one otherwise. The
    second category is typical of class 0; with three categories, class 1 is split between the first and the last.

    Parameters
    ----------
    n_categories
        2 or 3.
    numeric
        Add the four features of :func:`make_4ft` if true, and only two noise features otherwise.
    """
    if n_categories not in (2, 3):
        raise ValueError("n_categories must be 2 or 3")
    random = check_random_state(random_state)
    typical = np.ones(2 * n_per_class, dtype=int)
    typical[:n_per_class] = 0
    if n_categories == 3:
        typical[(n_per_class + 1) // 2 : n_per_class] = 2
    other = (typical + random.randint(1, n_categories, size=len(typical))) % n_categories
    category = np.where(random.random_sample(len(typical)) < p, typical, other)
    names = [f"cat_core_{i + 1}" for i in range(n_categories)]
    encoded = pd.DataFrame(np.eye(n_categories)[category], columns=names)
    X, y = make_4ft(n_per_class, random_state=random)
    return pd.concat([encoded, X if numeric else X[["noise_1", "noise_2"]]], axis=1), y


class ClusterData(NamedTuple):
    """Result of :func:`make_clusters`."""

    X: pd.DataFrame
    y: pd.Series
    weights: np.ndarray
    """
    Weight of each feature in the score that decides about the class, for every instance.
    The slopes of a model that has learned the classes have this direction, but they can have any length.
    """


def make_clusters(
    n_per_cluster: int = 100, *, n_features: int = 20, n_clusters: int = 10, random_state: Any = None
) -> ClusterData:
    """
    Gaussian clusters with their own subsets of relevant features, from OpenXAI (Agarwal et al., 2022).
    Within a cluster, the class depends on whether a weighted sum of about a quarter of the features exceeds a
    threshold. The weights are shared by all clusters. The direction of the correct slopes is therefore known for every
    instance. ``n_per_cluster=2000, random_state=564`` generates the data that the 20-FT (``n_features=20``) and 16-FT
    (``n_features=16``) samples of the T-Explainer paper were drawn from.
    """
    if n_features < n_clusters:
        raise ValueError("n_features must be at least n_clusters")
    random = check_random_state(random_state)
    shared = random.uniform(1, -1, n_features)
    X, weights = [], []
    for cluster in range(n_clusters):
        relevant = random.binomial(1, 0.25, n_features)
        center = 5.0 * (np.arange(n_features) == cluster)
        X.append(random.multivariate_normal(center, np.eye(n_features), n_per_cluster))
        weights.append(np.tile(relevant * shared, (n_per_cluster, 1)))
    data, slopes = np.vstack(X), np.vstack(weights)
    probability = 1 / (1 + np.exp(-np.einsum("ij,ij->i", data, slopes)))
    # Label by the threshold, on a grid, that balances the classes best.
    thresholds = np.linspace(0, 1, 1000)
    imbalance = [abs(0.5 - (probability > t).mean()) for t in thresholds]
    y = (probability > thresholds[int(np.argmin(imbalance))]).astype(int)
    columns = [f"ft_{i + 1}" for i in range(n_features)]
    return ClusterData(pd.DataFrame(data, columns=columns), pd.Series(y, name="target"), slopes)
