import os
import warnings

import pytest
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from xai_evaluation.datasets import make_4ft

os.environ["MPLBACKEND"] = "Agg"  # plot without a display


@pytest.fixture(scope="session")
def split():
    """Min-max normalized 4-FT data: training features, test features, training labels."""
    X, y = make_4ft(200, random_state=0)
    X_train, X_test, y_train, _ = train_test_split(X, y, train_size=0.8, random_state=0)
    low, extent = X_train.min(), X_train.max() - X_train.min()
    return (X_train - low) / extent, ((X_test - low) / extent).clip(0, 1), y_train


@pytest.fixture(scope="session")
def mlp(split):
    X_train, _, y_train = split
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MLPClassifier((16, 16), max_iter=300, random_state=0).fit(X_train, y_train)
