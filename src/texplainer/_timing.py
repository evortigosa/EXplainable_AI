"""A model that tells early if its predictions will take long."""

from __future__ import annotations

import sys
import warnings
from time import perf_counter
from typing import Any

import numpy as np

from xai_evaluation._model import ModelAdapter

_PATIENCE = 90
"""Seconds that creating an explainer may take without a message. After that, it seems to be stuck."""


class TimedModel(ModelAdapter):
    """A model that warns if creating an explainer will probably take long, judging from the first predictions."""

    _expected = 0

    def expect(self, n_predictions: int, remedy: str = "") -> None:
        """Watch the next ``n_predictions``, or stop watching if this is 0. ``remedy`` is what would take less time."""
        self._expected, self._remedy, self._done = n_predictions, remedy, 0
        self._start = self._last = perf_counter()

    def resume(self) -> None:
        """Do not count the time since the last call, which was needed for something else."""
        now = perf_counter()
        self._start, self._last = self._start + now - self._last, now

    def _call_once(self, function: Any, X: np.ndarray) -> np.ndarray:
        outputs = super()._call_once(function, X)
        if self._expected:
            self._judge(len(X))
        return outputs

    def _judge(self, n_rows: int) -> None:
        """Warn if the predictions that are left will probably take long. The last call was for ``n_rows``."""
        now, is_first = perf_counter(), self._done == 0
        self._done += n_rows
        elapsed, left = now - self._start, self._expected - self._done
        # The first call can be slow for other reasons, and any other one by chance.
        pace = min(elapsed / self._done, (now - self._last) / n_rows)
        self._last = now
        # Only a later call with many rows tells how long all others take. Until then, wait for the next one, unless it
        # takes too long itself.
        is_typical = not is_first and n_rows > self.batch_size / 2
        wait = pace * (left if is_typical else min(left, self.batch_size))
        if wait > _PATIENCE and elapsed >= 3:  # some models need a few seconds before their first prediction
            unless = ", unless the model only needed so long to start" if is_first else ""
            warnings.warn(
                f"Creating this explainer will probably take about {(elapsed + pace * left) / 60:.0f} minutes, judging "
                f"from the first {self._done:,} of {self._expected:,} predictions{unless}. It takes less time with "
                f"{self._remedy}, but the attributions are then less accurate.",
                stacklevel=_levels_to_the_user(),
            )
            self._expected = 0


def _levels_to_the_user() -> int:
    """The ``stacklevel`` with which a warning of the calling function points to the code outside of the package."""
    frame, level = sys._getframe(1), 1
    while frame.f_back and frame.f_globals.get("__name__", "").split(".")[0] in ("texplainer", "xai_evaluation"):
        frame, level = frame.f_back, level + 1
    return level
