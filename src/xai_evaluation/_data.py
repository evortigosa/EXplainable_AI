"""The features of a data set, and other data brought into the same form."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd

_HINT = (
    "; if the model is a pipeline that does this itself, explain the steps after that, e.g. pipeline[1:] with the data "
    "from pipeline[:1].transform(...)"
)
_MISSING_VALUES = (
    f"the data contains missing or infinite values in {{}}: replace them first{_HINT}; if the model accepts missing "
    "values, use a code such as -999 and pass a function that turns it back into NaN or, for trees, use "
    "shap.TreeExplainer(model)"
)


class Features:
    """
    Names and order of the features of the background data.

    Parameters
    ----------
    data
        A data frame, whose columns other data frames must contain in any order, or a matrix. Data frames of other
        libraries, such as Polars, are converted to those of pandas, which is what the model gets.

    Attributes
    ----------
    names : list
        Names of the features: ``x0``, ``x1``, ... for a matrix.
    columns : pandas.Index or None
        Columns of the data frame, or ``None`` for a matrix.
    is_whole : numpy.ndarray
        Which columns of the data frame have a type for whole numbers or booleans. None of a matrix, which is always
        treated as one of floats.
    """

    def __init__(self, data: Any) -> None:
        data = _as_pandas(data)
        self.columns: Any = data.columns if isinstance(data, pd.DataFrame) else None
        dtypes = data.dtypes if isinstance(data, pd.DataFrame) else ()
        self._dtypes = [getattr(dtype, "subtype", dtype) for dtype in dtypes]  # sparse columns get the usual type
        self.names: list[Any]
        if self.columns is not None:
            self.names = list(self.columns)
            repeated = sorted({str(name) for name in self.columns[self.columns.duplicated()]})
            if repeated:
                raise ValueError(f"repeated column names: {repeated}")
        elif np.ndim(data) == 2:
            self.names = [f"x{i}" for i in range(np.shape(data)[1])]
        else:
            raise ValueError(f"data must have two dimensions, got {np.ndim(data)}")
        self.is_whole = np.zeros(len(self.names), dtype=bool)
        for i, dtype in enumerate(self._dtypes):
            self.is_whole[i] = getattr(dtype, "kind", "") in ("b", "i", "u")

    def matrix(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate instances and return them as a float matrix with their row labels."""
        X = _as_pandas(X)
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        if isinstance(X, pd.DataFrame):
            if self.columns is not None:
                missing = [name for name in self.names if name not in X.columns]
                if missing:
                    raise ValueError(f"missing features: {missing}")
                X = X[self.names]
            others = [name for name, column in X.items() if not _is_numeric(column)]
            if others:
                raise ValueError(
                    f"features must be numeric: encode {others} as numbers or one-hot columns first{_HINT}; if the "
                    "model takes categories itself, pass their numbers and a function that turns them back"
                )
            index = X.index.to_numpy()
        else:
            X = np.atleast_2d(np.asarray(X.toarray() if hasattr(X, "toarray") else X))
            index = np.arange(len(X))
        if X.ndim != 2 or X.shape[1] != len(self.names):
            raise ValueError(f"expected {len(self.names)} features, got an array of shape {X.shape}")
        try:
            matrix = np.array(X, dtype=float)  # a copy, so that changes to X do not affect results
        except (TypeError, ValueError):
            if np.any(pd.isna(X)):
                raise ValueError(_MISSING_VALUES.format(self._listed(pd.isna(X)))) from None
            raise ValueError(f"features must be numeric: encode categories as one-hot columns first{_HINT}") from None
        if len(matrix) == 0:
            raise ValueError("the data has no rows")
        if not np.isfinite(matrix).all():
            raise ValueError(_MISSING_VALUES.format(self._listed(~np.isfinite(matrix))))
        return matrix, index

    def _listed(self, concerned: Any) -> str:
        """Names of the features with a True in any row, or of the first five of them."""
        names = [str(self.names[i]) for i in np.flatnonzero(np.asarray(concerned).any(axis=0))]
        return ", ".join(names[:5]) + (f" and {len(names) - 5} other features" if len(names) > 5 else "")

    def frame(self, matrix: np.ndarray) -> pd.DataFrame:
        """
        Rows of numbers as a data frame like the original one.
        Whole numbers and booleans get their type back, because a model that turns 3 into a text or a category would
        not recognize 3.0. Only columns with fractions, between two whole numbers, stay floats.
        """
        if not self.is_whole.any():
            return pd.DataFrame(matrix, columns=self.columns)
        if len(set(self._dtypes)) == 1 and isinstance(self._dtypes[0], np.dtype):  # faster than column by column
            with np.errstate(invalid="ignore"):
                numbers = matrix.astype(self._dtypes[0])
            if (numbers == matrix).all():
                return pd.DataFrame(numbers, columns=self.columns)
        columns: dict[int, Any] = dict(enumerate(matrix.T))
        for i in np.flatnonzero(self.is_whole).tolist():
            dtype = self._dtypes[i]
            with np.errstate(invalid="ignore"):
                whole = matrix[:, i].astype(getattr(dtype, "numpy_dtype", dtype))
            if (whole == matrix[:, i]).all():
                columns[i] = pd.array(whole, dtype=dtype)
        frame = pd.DataFrame(columns)
        frame.columns = self.columns
        return frame

    def groups(self, categorical_features: Iterable[Iterable[Any]]) -> list[list[int]]:
        """Positions of the columns of each categorical feature, which can be given by name or position."""
        positions, n = {name: i for i, name in enumerate(self.names)}, len(self.names)

        def position(column: Any) -> int | None:
            if isinstance(column, Hashable) and column in positions:
                return positions[column]
            return range(n)[column] if isinstance(column, (int, np.integer)) and -n <= column < n else None

        groups = []
        for columns in categorical_features:
            if isinstance(columns, str) or not isinstance(columns, Iterable):
                raise ValueError(
                    'categorical_features must be groups of columns, e.g. [["color_red", "color_blue"], ["store"]]'
                )
            columns = list(columns)
            places = [position(column) for column in columns]
            unknown = [column for column, place in zip(columns, places, strict=True) if place is None]
            if unknown:
                raise ValueError(f"unknown columns in categorical_features: {unknown}")
            groups.append([place for place in places if place is not None])
        if [] in groups:
            raise ValueError("categorical_features has a group without columns")
        listed = [c for group in groups for c in group]
        if len(set(listed)) < len(listed):
            raise ValueError("a column can belong to only one categorical feature")
        return groups


def _as_pandas(data: Any) -> Any:
    return data.to_pandas() if hasattr(data, "to_pandas") else data


def _is_numeric(column: pd.Series) -> bool:
    """Whether a column holds numbers. Text that looks like numbers does not count: for the model, it is a category."""
    if column.dtype != object:
        return pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column)
    values = column.dropna()
    try:
        values.astype(float)
    except (TypeError, ValueError):
        return False
    return not any(isinstance(value, str) for value in values)
