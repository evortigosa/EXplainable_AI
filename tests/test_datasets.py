import numpy as np
import pytest

from xai_evaluation import datasets


def test_4ft_equals_the_original_generator():
    """The generator of the paper built the covariance from axes and variances, and drew the noise class by class."""
    n, random, axes = 40, np.random.RandomState(3), np.array([[1.0, -1.0], [1.0, 1.0]])
    class_1 = random.multivariate_normal([-2.0, 2.0], np.diag([2.0, 1.0]), size=n)
    class_0 = random.multivariate_normal([0.0, 0.0], axes @ np.diag([4.0, 0.1]) @ axes.T, size=n)
    noise_1, noise_0 = random.uniform(-4, 4, size=(n, 2)), random.uniform(-4, 4, size=(n, 2))
    X, y = datasets.make_4ft(n, random_state=3)
    np.testing.assert_allclose(X, np.block([[class_1, noise_1], [class_0, noise_0]]))
    np.testing.assert_array_equal(y, np.repeat([1, 0], n))


@pytest.mark.parametrize("n_categories", [2, 3])
@pytest.mark.parametrize("numeric", [True, False])
def test_categories_depend_on_the_class(n_categories, numeric):
    X, y = datasets.make_categorical(4000, n_categories=n_categories, p=0.8, numeric=numeric, random_state=0)
    assert X.shape == (8000, n_categories + (4 if numeric else 2))
    categories = X.iloc[:, :n_categories]
    assert (categories.sum(axis=1) == 1).all()
    shares = categories.groupby(y).mean().to_numpy()
    expected = {2: [[0.2, 0.8], [0.8, 0.2]], 3: [[0.1, 0.8, 0.1], [0.45, 0.1, 0.45]]}[n_categories]
    np.testing.assert_allclose(shares, expected, atol=0.03)


def test_cluster_weights_are_the_slopes_of_the_label_model():
    data = datasets.make_clusters(200, n_features=12, random_state=0)
    assert data.X.shape == data.weights.shape == (2000, 12)
    assert abs(data.y.mean() - 0.5) < 0.02
    score = np.einsum("ij,ij->i", data.X.to_numpy(), data.weights)
    assert score[data.y == 1].min() > score[data.y == 0].max()


def test_clusters_are_those_of_the_paper():
    """With this seed, the data contain the rows that the original notebook shows for 20-FT, before normalization."""
    X, y, _ = datasets.make_clusters(2000, n_features=20, random_state=564)
    assert (X.columns[0], X.columns[-1]) == ("ft_1", "ft_20")
    np.testing.assert_allclose(X.iloc[0, :3], [4.33853982, -0.38353417, -0.1102883], rtol=1e-7)
    np.testing.assert_allclose(X.iloc[-1, -3:], [0.09807841, 1.46449587, 0.48068826], rtol=1e-7)
    assert y.sum() == 9989


@pytest.mark.parametrize("make", [datasets.make_4ft, datasets.make_categorical, datasets.make_clusters])
def test_random_state_makes_data_reproducible(make):
    first, second, other = (make(20, random_state=seed)[0] for seed in (0, 0, 1))
    assert first.equals(second)
    assert not first.equals(other)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        datasets.make_categorical(n_categories=4)
    with pytest.raises(ValueError):
        datasets.make_clusters(n_features=5, n_clusters=10)
