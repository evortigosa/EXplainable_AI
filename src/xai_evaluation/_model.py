"""Uniform access to the predictions of a black-box model."""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import numpy as np
from scipy.special import expit

from ._data import Features


class ModelAdapter:
    """
    Present any supported model as ``array (m, n) -> array (m, n_outputs)``.

    Parameters
    ----------
    model
        An estimator with ``predict_proba`` (classifier) or ``predict`` (regressor), or any
        callable that maps a batch of rows to one value, or one row of values, per instance.
    features
        The features of the background data. If these are a data frame, the model gets one, too. By default, it gets
        plain arrays.
    batch_size
        Maximum number of rows per call to the model.

    Attributes
    ----------
    log_odds : bool
        Whether log-odds are returned instead of probabilities. False until :meth:`choose_output` decides.
    limits : tuple of numpy.ndarray or float
        Smallest and largest log-odds that can be told from the probabilities of each class, which are rounded to
        exactly 0 or 1 beyond.
    """

    def __init__(self, model: Any, features: Features | None = None, batch_size: int = 10_000) -> None:
        self.classes: np.ndarray | None = None
        self.batch_size = batch_size
        self.log_odds = False
        self.limits: tuple[Any, Any] = (-np.inf, np.inf)
        self.probabilistic = hasattr(model, "predict_proba")
        self._regressor = not self.probabilistic and hasattr(model, "predict")
        self._scores = getattr(model, "decision_function", None)
        if hasattr(model, "get_booster"):  # XGBoost
            self._scores = partial(model.predict, output_margin=True)
        elif hasattr(model, "booster_"):  # LightGBM
            self._scores = partial(model.predict, raw_score=True)
        self._scores_are_log_odds = False
        self._add_up = False
        self._in_32_bits = False
        self._returns_floats = False
        if self.probabilistic:
            classes = getattr(model, "classes_", None)
            if isinstance(classes, list) and any(np.ndim(labels) for labels in classes):
                raise TypeError(
                    f"{type(model).__name__} predicts several targets. Pass a callable that returns the probabilities "
                    "of one of them, e.g. lambda X: model.predict_proba(X)[0], and choose log_odds yourself."
                )
            self._predict = model.predict_proba
            if classes is not None:
                self.classes = np.asarray(classes)
        elif self._regressor or callable(model):
            self._predict = model.predict if self._regressor else model
            method, estimator = getattr(self._predict, "__name__", ""), getattr(self._predict, "__self__", None)
            if method == "predict" and np.size(getattr(estimator, "classes_", ())):  # empty for CatBoostRegressor
                raise TypeError(
                    f"{type(estimator).__name__}.predict returns class labels, which have no useful slope. Pass the "
                    "model itself if it has predict_proba, or a callable with continuous outputs, e.g. "
                    "model.decision_function."
                )
        else:
            raise TypeError("model must have predict_proba or predict, or be callable")

        # An estimator fitted on plain arrays warns when it receives column names.
        fitted_without_names = hasattr(model, "n_features_in_") and not hasattr(model, "feature_names_in_")
        with_names = features is not None and features.columns is not None and not fitted_without_names
        self._features = features if with_names else None

    @property
    def output(self) -> str:
        """What the values that this model returns are."""
        return "log-odds" if self.log_odds else "probability" if self.probabilistic else "prediction"

    def __call__(self, X: np.ndarray, copy: bool = True) -> np.ndarray:
        """Outputs for the rows of ``X``. The model gets a copy of them by default, because some change their input."""
        if self._scores_are_log_odds:
            scores = self._call(self._scores, X, copy)
            return np.hstack([-scores, scores])
        outputs = self._call(self._predict, X, copy)
        if self.classes is not None and outputs.shape[1] != len(self.classes):
            raise ValueError(f"predict_proba returned {outputs.shape[1]} column(s) for {len(self.classes)} classes")
        return self._to_log_odds(outputs) if self.log_odds else outputs

    def _call(self, function: Any, X: np.ndarray, copy: bool = True) -> np.ndarray:
        """Call the model, or one of its methods, in batches, and return one row of outputs per instance."""
        batches = [X[i : i + self.batch_size] for i in range(0, len(X), self.batch_size)]
        outputs = np.concatenate([self._call_once(function, batch.copy() if copy else batch) for batch in batches])
        if not self._returns_floats:
            raise TypeError(
                "the model returns whole numbers. If they are labels, as those of classifiers, outlier detectors and "
                "clusterers, they have no useful slope: pass a callable with continuous outputs instead, e.g. "
                "model.predict_proba or model.decision_function. If they are quantities, convert them to floats."
            )
        return outputs

    def _call_once(self, function: Any, X: np.ndarray) -> np.ndarray:
        result = np.asarray(function(X if self._features is None else self._features.frame(X)))
        self._in_32_bits |= result.dtype == np.float32
        # A list of numbers can be whole by chance for a few rows, so that a single float is enough.
        whole = bool, int, np.bool_, np.integer
        self._returns_floats |= result.dtype.kind not in "biuO" or not all(isinstance(v, whole) for v in result.flat)
        try:
            if result.dtype.kind in "OSU" and any(isinstance(value, (str, bytes)) for value in result.flat):
                raise TypeError  # even if it looks like a number, because it is a label
            outputs = result.astype(float)
        except (TypeError, ValueError):
            raise TypeError(
                "the model does not return numbers. If these are class labels, pass a callable with continuous outputs "
                "instead, e.g. model.predict_proba"
            ) from None
        if outputs.ndim == 1:
            outputs = outputs[:, None]
        if outputs.ndim != 2 or len(outputs) != len(X):
            raise ValueError(f"the model returned shape {outputs.shape} for {len(X)} instances")
        if not np.isfinite(outputs).all():
            raise ValueError("the model returned non-finite predictions")
        return outputs

    def choose_output(self, X: np.ndarray, log_odds: bool | None = None) -> np.ndarray:
        """Return log-odds from now on if asked or, by default, if they are finite. Returns the output for ``X``."""
        outputs = self(X)
        if log_odds is None:
            log_odds = self.probabilistic and self.has_log_odds(X, outputs)
        return self.use_log_odds(X, outputs) if log_odds else outputs

    def has_log_odds(self, X: np.ndarray, p: np.ndarray) -> bool:
        """
        Whether log-odds are finite, judging from the probabilities ``p`` of the rows of ``X``.
        A probability of 0 usually means that the model counts votes, like a random forest. If the model returns its own
        log-odds or other probabilities are tiny, however, the 0 is only the result of rounding.
        """
        if (p > 0).all() or self._own_log_odds(X, p) is not None:
            return True
        # Votes that are weighted by distance can be as small as 1e-8. Differences from 1 in 32 bits are at least 6e-8.
        tiny = p[(p > 0) & (p < (1e-6 if self._computes_in_32_bits(p) else 1e-9))]
        # Isotonic calibration returns many zeros, and values of about 1e-16 that are rounding errors.
        return bool(((tiny < 1e-18) | (tiny > 1e-13)).any())

    def _computes_in_32_bits(self, p: np.ndarray) -> bool:
        """Whether the probabilities ``p`` have only this precision, even if some or all were converted afterward."""
        exact = (p == p.astype(np.float32)).all(axis=0)  # hardly ever by chance, except for 0, 1 and differences from 1
        return self._in_32_bits or bool((exact & ((p > 1e-6) & (p < 1)).any(axis=0)).any())

    def _own_log_odds(self, X: np.ndarray, p: np.ndarray) -> np.ndarray | None:
        """The scores of a binary classifier if they are the log-odds of the probabilities ``p``, else ``None``."""
        if self._scores is None or p.shape[1] != 2:
            return None
        scores = self._call(self._scores, X)
        agree = scores.shape[1] == 1 and np.allclose(expit(scores), p[:, 1:])
        return np.hstack([-scores, scores]) if agree else None

    def use_log_odds(self, X: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        Return log-odds from now on, and those for ``X``, whose probabilities are ``p``, right away.
        Those of the model itself are better, because probabilities close to 1 are rounded.
        """
        if p.min() < -1e-6 or p.max() > 1 + 1e-6:
            raise ValueError("log_odds needs a model that returns probabilities")
        self.log_odds = True
        own = self._own_log_odds(X, p)
        self._scores_are_log_odds = own is not None
        if own is not None:
            return own

        # Models compute some probabilities as 1 - p. If the result is 0, it can be anything below the precision of 1.
        # Others are computed directly, which shows in much smaller values. Then 0 is below the smallest number.
        precision = np.finfo(np.float32 if self._computes_in_32_bits(p) else np.float64)
        rounding, smallest = float(precision.epsneg), float(precision.smallest_subnormal)
        least = np.where(np.where(p > 0, p, 1).min(axis=0) < 1e-6 * rounding, smallest, rounding)
        columns = np.arange(p.shape[1])
        self._add_up = len(columns) > 1 and np.allclose(p.sum(axis=1), 1)
        least_others = [least[columns != c].min() if self._add_up else rounding for c in columns]
        self.limits = np.log(least), -np.log(least_others)
        return self._to_log_odds(p)

    def _to_log_odds(self, p: np.ndarray) -> np.ndarray:
        others = 1 - p
        if self._add_up:
            # Close to 1, p has lost the precision that the probabilities of the other classes still have.
            top = np.arange(len(p)), p.argmax(axis=1)
            rest = p.copy()
            rest[top] = 0
            rest = rest.sum(axis=1)
            others[top] = np.where(np.isclose(rest + p[top], 1), rest, others[top])
        log_odds = np.log(np.where(p > 0, p, 1)) - np.log(np.where(others > 0, others, 1))
        return np.where(p > 0, np.where(others > 0, log_odds, self.limits[1]), self.limits[0])

    def is_rounded(self, log_odds: np.ndarray) -> np.ndarray:
        """Which log-odds are only a limit, because the model returned a probability of exactly 0 or 1."""
        # The tolerance includes the next possible value in 32 bits, 1 - 6e-8, which is not much more precise.
        return np.any([np.isclose(log_odds, limit, rtol=0, atol=1e-7) for limit in self.limits], axis=0)

    def explained_column(self, outputs: np.ndarray, target: Any = None, stacklevel: int = 3) -> np.ndarray:
        """
        Column of ``outputs`` to explain for each instance: that of the largest output or of the ``target``.
        ``target`` is a class label (an output position, for models without classes), or one for each instance.
        ``stacklevel`` is that of a warning, which should point to the code of the user.
        """
        m, n_outputs = outputs.shape
        if target is None:
            if self._regressor and n_outputs > 1:
                raise ValueError(
                    f"the model predicts {n_outputs} quantities; choose one, e.g. target=0 or, for the metrics, "
                    "the function lambda X: model.predict(X)[:, 0]"
                )
            comparable = self.classes is not None or self.log_odds or np.allclose(outputs.sum(axis=1), 1, atol=0.01)
            if n_outputs > 1 and not comparable:
                warnings.warn(
                    f"The function returns {n_outputs} numbers for every instance, and the largest one is explained. "
                    "If they are different quantities instead of scores of classes, choose one, e.g. target=0 or, "
                    "for the metrics, the function lambda X: model(X)[:, 0].",
                    stacklevel=stacklevel,
                )
            return outputs.argmax(axis=1)
        known = np.arange(n_outputs) if self.classes is None else self.classes
        matches = np.atleast_1d(np.asarray(target))[:, None] == known[None, :]
        if not isinstance(matches, np.ndarray) or not matches.any(axis=1).all():
            raise ValueError(f"unknown target {target!r}; choose from {known.tolist()}")
        if len(matches) not in (1, m):
            raise ValueError(f"target has {len(matches)} entries for {m} instances")
        return np.broadcast_to(matches.argmax(axis=1), m)

    def labels(self, index: np.ndarray) -> np.ndarray:
        """Translate output columns back to class labels."""
        return index if self.classes is None else self.classes[index]
