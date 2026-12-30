"""The features of a data set, and other data brought into the same form."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

from ._space import limits_without_outliers

_MICROSECOND = pd.Timedelta(1, "us").as_unit("us")  # in nanoseconds, no difference could exceed 292 years
_ONE_AT_A_TIME = Lock()  # otherwise, two threads could give the same number to different categories


class Features:
    """
    Names and order of the features of the background data, and how their values become numbers.
    All calculations use a matrix of floats. In this matrix, a missing number is NaN, a date is the time since the
    earliest one in microseconds, and every other value is a category with a number. :meth:`original` turns the matrix
    back into what the model knows, with the original values and types.

    Parameters
    ----------
    data
        A data frame, whose columns other data frames must contain in any order, or a matrix of numbers. Data frames of
        other libraries, such as Polars, are converted to those of pandas, which is what the model gets.

    Attributes
    ----------
    names : list
        Names of the features: ``x0``, ``x1``, ... for a matrix.
    columns : pandas.Index or None
        Columns of the data frame, or ``None`` for a matrix.
    is_whole : numpy.ndarray
        Which columns of the data frame hold whole numbers or booleans. None of a matrix, which is always treated as one
        of floats.
    categories : dict
        The categories of every column with text or anything else that floats cannot stand for, by its position.
    dates : dict
        The earliest time in every column with dates or durations, by its position.
    """

    def __init__(self, data: Any) -> None:
        data = _as_pandas(data)
        self.columns: Any = data.columns if isinstance(data, pd.DataFrame) else None
        self.names: list[Any]
        if self.columns is not None:
            self.names = list(self.columns)
            _check_names(self.columns)
        elif np.ndim(data) == 2:
            self.names = [f"x{i}" for i in range(np.shape(data)[1])]
        else:
            raise ValueError(f"data must have two dimensions, got {np.ndim(data)}")
        self.is_whole = np.zeros(len(self.names), dtype=bool)
        self.categories: dict[int, _Categories] = {}
        self.dates: dict[int, Any] = {}
        self._gaps: dict[int, Any] = {}
        """What stands for a missing number in every column of objects that has some, for example None."""
        table = data if self.columns is not None else pd.DataFrame(self.matrix(data)[0])
        if len(table) == 0:
            raise ValueError("the data has no rows")
        self._dtypes = [getattr(dtype, "subtype", dtype) for dtype in table.dtypes]  # sparse columns get the usual type
        for i, dtype in enumerate(self._dtypes):
            column = table.iloc[:, i]
            if _is_date(column):
                self.dates[i] = column.min().as_unit("us")
            elif _is_category(column):
                self.categories[i] = _Categories(self.names[i], column)
            elif column.dtype != object:
                self.is_whole[i] = dtype.kind in "biu"
            elif column.isna().any():
                self._gaps[i] = column[column.isna()].iloc[0]
                self.is_whole[i] = all(isinstance(value, (int, np.integer)) for value in column.dropna())
            else:  # complete numbers get their own type, which more models accept
                self._dtypes[i] = column.infer_objects().dtype
                self.is_whole[i] = self._dtypes[i].kind in "biu"
        self._special = [
            i for i, dtype in enumerate(self._dtypes)
            if i in self.categories or not isinstance(dtype, np.dtype) or dtype.kind not in "fc"
        ]
        """Columns that are more than floats."""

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
                _check_names(X.columns)
            index = X.index.to_numpy()
        else:
            is_mixed = bool(self.categories or self.dates)  # numpy would turn the numbers in a list with text into text
            X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=object if is_mixed else None)
            X = np.atleast_2d(X)
            index = np.arange(len(X))
            if is_mixed and X.ndim == 2:
                X = pd.DataFrame(X)
        if X.ndim != 2 or X.shape[1] != len(self.names):
            raise ValueError(f"expected {len(self.names)} features, got an array of shape {X.shape}")
        if isinstance(X, pd.DataFrame):
            X = self._with_numbers(X)
        try:
            matrix = np.array(X, dtype=float)  # a copy, so that changes to X do not affect results
        except (TypeError, ValueError):
            raise ValueError("an array must hold numbers: pass a data frame if there is text or a date") from None
        if len(matrix) == 0:
            raise ValueError("the data has no rows")
        if np.isinf(matrix).any():
            names = [str(self.names[i]) for i in np.flatnonzero(np.isinf(matrix).any(axis=0))]
            others = f" and {len(names) - 5} other features" if len(names) > 5 else ""
            raise ValueError(f"the data contains infinite values in {', '.join(names[:5])}{others}: replace them first")
        return matrix, index

    def _with_numbers(self, X: pd.DataFrame) -> pd.DataFrame:
        """The same data frame with numbers instead of all other values."""
        X = X.copy(deep=False)
        others: dict[str, list[Any]] = {"numbers": [], "dates": []}
        for i, (name, dtype) in enumerate(zip(self.names, X.dtypes, strict=True)):
            if _is_plain(dtype) and i not in self.categories and i not in self.dates:
                continue
            column = X.iloc[:, i]
            if i in self.categories:
                X.isetitem(i, self.categories[i].numbers(column))
            elif column.isna().all():
                X.isetitem(i, np.nan)
            elif i in self.dates:
                times = column.infer_objects()  # the values of a single row are objects
                try:
                    rounded = times.dt.as_unit("us")
                    numbers = (rounded - self.dates[i]) / _MICROSECOND + (times - rounded) / _MICROSECOND
                    are_exact = self._come_back(i, times, numbers.to_numpy())
                except (AttributeError, TypeError):  # the latter if only one of both has a time zone
                    others["dates"].append(name)
                    continue
                except (OverflowError, ValueError):  # beyond the limits of nanoseconds
                    are_exact = False
                if not are_exact:
                    raise ValueError(
                        f"the dates in {[name]} are too far apart to be exact: round them to whole seconds, or replace "
                        "a mark such as pd.Timestamp.max or 9999-12-31 23:59:59.999 by a missing value"
                    )
                X.isetitem(i, numbers)
            elif not _is_numeric(column):
                others["numbers"].append(name)
            else:
                X.isetitem(i, column.to_numpy(dtype=float, na_value=np.nan))
        if any(others.values()):
            what = " and ".join(f"{kind} in {names}" for kind, names in others.items() if names)
            raise ValueError(f"the background data has {what}, but these rows have not: pass them with the same types")
        return X

    def _come_back(self, i: int, times: pd.Series, numbers: np.ndarray) -> bool:
        """Whether the dates of a column can be told from their numbers, except for fractions of a microsecond."""
        if np.nanmax(np.abs(numbers)) < 2**52:  # 143 years, within which floats tell even half microseconds apart
            return True
        original = times.astype(self._dtypes[i]).reset_index(drop=True)
        return not ((self._column(i, numbers) - original).abs() >= _MICROSECOND).any()

    def without_outliers(self, matrix: np.ndarray) -> np.ndarray:
        """Rows of a matrix where outliers count as equal to the closest other value."""
        low, high = limits_without_outliers(matrix)
        low[list(self.categories)], high[list(self.categories)] = -np.inf, np.inf  # numbers without a meaning
        return np.clip(matrix, low, high)

    def parts_with_same_types(self, matrix: np.ndarray) -> list[np.ndarray] | None:
        """
        Positions of the rows that :meth:`frame` should get separately, or ``None`` if there is no reason to do so.
        A gap in a column of whole numbers whose type does not know gaps turns them into floats, also for other rows.
        With many combinations of gaps, only the rows without gaps are separate, as each part takes a call of the model.
        """
        if self.columns is None or not np.isnan(matrix).any():
            return None
        gaps = np.isnan(matrix[:, [i for i in self._special if self.is_whole[i] and _is_plain(self._dtypes[i])]])
        part = np.unique(gaps, axis=0, return_inverse=True)[1].ravel()
        if part.max() >= 10:  # more calls for one batch can take longer than its predictions
            part = gaps.any(axis=1).astype(int)
        return [np.flatnonzero(part == k) for k in range(part.max() + 1)] if part.any() else None

    def original(self, matrix: np.ndarray, as_array: bool = False) -> Any:
        """Rows of a matrix with the original values: a data frame or, for a matrix or on request, an array."""
        as_array &= not any(isinstance(dtype, pd.CategoricalDtype) for dtype in self._dtypes)  # arrays do not have it
        if self.columns is not None and not as_array:
            return self.frame(matrix)
        return self.frame(matrix).to_numpy() if self.categories or self.dates or self._gaps else matrix

    def readable(self, matrix: np.ndarray) -> np.ndarray:
        """Rows of a matrix with the original categories and dates, which makes it one of objects if there are any."""
        if not self.categories and not self.dates:
            return matrix
        rows = matrix.astype(object)
        for i in (*self.categories, *self.dates):
            rows[:, i] = self._column(i, matrix[:, i]).astype(object)
        return rows

    def frame(self, matrix: np.ndarray) -> pd.DataFrame:
        """
        Rows of a matrix as a data frame like the original one.
        All columns get their type back, because a model that turns 3 into a text or a category would not know 3.0.
        Whole numbers only stay floats if there are fractions, between two of them, or gaps that their type does not
        know.
        """
        if not self._special:
            return pd.DataFrame(matrix, columns=self.columns)
        dtype = self._dtypes[0]
        if len(set(self._dtypes)) == 1 and _is_plain(dtype) and not self.categories:
            with np.errstate(invalid="ignore"):  # faster than column by column
                numbers = matrix.astype(dtype)
            if (numbers == matrix).all():
                return pd.DataFrame(numbers, columns=self.columns)
        columns: dict[int, Any] = dict(enumerate(matrix.T))
        for i in self._special:
            columns[i] = self._column(i, matrix[:, i])
        frame = pd.DataFrame(columns)
        if self.columns is not None:
            frame.columns = self.columns
        return frame

    def _column(self, i: int, numbers: np.ndarray) -> Any:
        """The original values of a special column of a matrix."""
        dtype, gaps = self._dtypes[i], np.isnan(numbers)
        if i in self.categories:
            return self.categories[i].values(numbers)
        if i in self.dates:
            whole, rest = np.divmod(np.where(gaps, 0, numbers), 1)
            times = pd.Series(self.dates[i] + pd.to_timedelta(whole.astype("timedelta64[us]"))).astype(dtype)
            if times.dt.unit == "ns":
                times += pd.to_timedelta(np.round(1000 * rest), unit="ns")
            return times.mask(gaps)
        if not isinstance(dtype, np.dtype):  # such a type knows missing values
            try:
                return pd.array(numbers, dtype=dtype)
            except (TypeError, ValueError):
                return numbers
        if self.is_whole[i]:
            with np.errstate(invalid="ignore"):
                whole = numbers.astype("int64" if i in self._gaps else dtype)
            if (whole == numbers)[~gaps].all() and (i in self._gaps or not gaps.any()):
                numbers = whole
        if i in self._gaps:
            numbers = numbers.astype(object)
            numbers[gaps] = self._gaps[i]
            return pd.Series(numbers, dtype=object)
        return numbers

    def groups(self, categorical_features: Iterable[Iterable[Any]]) -> list[list[int]]:
        """
        Positions of the columns of each categorical feature, which can be given by name or position.
        Text and other categories count even if they are not given.
        """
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
        alone = [self.names[i] for group in groups if len(group) > 1 for i in group if i in self.categories]
        if alone:
            raise ValueError(
                f"a column with text or categories is a feature of its own: leave {alone} out of categorical_features"
            )
        listed = [c for group in groups for c in group]
        if len(set(listed)) < len(listed):
            raise ValueError("a column can belong to only one categorical feature")
        return groups + [[i] for i in self.categories if i not in listed]


class _Categories:
    """
    Numbers for the values of a column with text, categories or other objects.
    They start with 2, because a column with 0 and 1 would look like a one-hot encoded one. None, NaN and other marks
    for a missing value have a number each, because encoders take them for different categories. The values of the
    background data come first, in an order that does not depend on the rows. New ones in other data get the next
    numbers.

    Parameters
    ----------
    name
        Name of the column for error messages.
    column
        The column in the background data.
    """

    def __init__(self, name: Any, column: pd.Series) -> None:
        self._name, self._dtype, self._is_object = name, column.dtype, column.dtype == object
        self._numbers: dict[tuple[str, Any], int] = {}
        self._values: list[Any] = []
        self.numbers(column)
        self._known = self._all

    def numbers(self, column: pd.Series) -> np.ndarray:
        """The number of the value in every row. New ones are added, because other threads could use them, too."""
        values = column.astype(object).to_numpy()
        # The type counts too, because 1 and True would be the same key otherwise, and NaN is not even equal to itself.
        keys = [(_kind(v), None if gap else v) for v, gap in zip(values, pd.isna(values), strict=True)]
        if not self._is_object:  # other types have one mark for missing values, which comes first, and no equal values
            keys = [("" if value is None else "value", value) for _, value in keys]
        try:
            occurring = dict(zip(keys, values, strict=True))
        except TypeError as error:
            raise ValueError(f"the values of {self._name!r} cannot be told apart: {error}") from None
        with _ONE_AT_A_TIME:
            new = sorted(occurring.keys() - self._numbers.keys(), key=lambda key: (key[0], str(key[1])))
            if new:
                self._values += [occurring[key] for key in new]
                self._all = self._as_column(self._values)
                self._numbers |= {key: len(self._numbers) + 2 + k for k, key in enumerate(new)}
        return np.array([self._numbers[key] for key in keys], dtype=float)

    def values(self, numbers: np.ndarray) -> pd.Series:
        """The values that have these numbers, in a column of the original type."""
        with np.errstate(invalid="ignore"):
            places = numbers.astype(int) - 2
        wrong = (places != numbers - 2) | (places < 0) | (places >= len(self._all))
        if wrong.any():
            raise ValueError(
                f"the numbers of the categories in {self._name!r} are no quantities: replace them only by others that "
                f"occur in the data, and not by {numbers[wrong][0]:g}"
            )
        column = self._known if places.max() < len(self._known) else self._all
        return pd.Series(column.array.take(places), dtype=column.dtype)

    def _as_column(self, values: list[Any]) -> pd.Series:
        """A column of the original type with the given values."""
        objects, dtype = np.fromiter(values, dtype=object, count=len(values)), self._dtype
        if isinstance(dtype, pd.CategoricalDtype):  # what a new category means is up to the model
            gaps = pd.isna(objects)
            new = [not gap and value not in dtype.categories for value, gap in zip(values, gaps, strict=True)]
            if any(new):
                dtype = pd.CategoricalDtype(dtype.categories.append(pd.Index(objects[new]).unique()), dtype.ordered)
        try:
            return pd.Series(objects, dtype=dtype)
        except (TypeError, ValueError):  # for example, text in a column of floats that had no value before
            return pd.Series(objects, dtype=object)


def _check_names(columns: pd.Index) -> None:
    """Raise if several columns have the same name."""
    repeated = sorted({str(name) for name in columns[columns.duplicated()]})
    if repeated:
        raise ValueError(f"repeated column names: {repeated}")


def _kind(value: Any) -> str:
    """Name of the type of a value. A type of numpy, such as numpy.str_, counts as the usual one for the same values."""
    return type(value.item() if isinstance(value, np.generic) else value).__name__


def _as_pandas(data: Any) -> Any:
    return data.to_pandas() if hasattr(data, "to_pandas") else data


def _is_plain(dtype: Any) -> bool:
    """Whether a column has a type of numpy for numbers."""
    return isinstance(dtype, np.dtype) and dtype.kind in "biufc"


def _is_date(column: pd.Series) -> bool:
    """Whether a column holds dates or durations of a type for them."""
    has_type = isinstance(column.dtype, (np.dtype, pd.DatetimeTZDtype)) and column.dtype.kind in "mM"
    return has_type and bool(column.notna().any())


def _is_category(column: pd.Series) -> bool:
    """
    Whether the values of a column, which are no dates, have to be treated as categories.
    This is the case if they are not numbers, or if floats could not stand for all of them: if there is no value at all,
    if they are large identifiers, or for objects if only some of them are booleans or if missing values have several
    marks, such as None and NaN.
    """
    if not _is_numeric(column) or column.isna().all() or _has_large_identifiers(column):
        return True
    if column.dtype != object:
        return False
    n_booleans = sum(isinstance(value, (bool, np.bool_)) for value in column)
    return 0 < n_booleans < len(column) or len({str(value) for value in column[column.isna()]}) > 1


def _has_large_identifiers(column: pd.Series) -> bool:
    """
    Whether a column has whole numbers above 2**53, which floats would round, that do not look like a quantity.
    Such large quantities are mostly times in nanoseconds, but multiples of 1,000, because clocks are less precise.
    """
    if column.dtype.kind not in "iuO":
        return False
    values = column.dropna()
    if values.max() <= 2**53 and values.min() >= -(2**53):
        return False
    return any(isinstance(v, (int, np.integer)) and abs(int(v)) > 2**53 and int(v) % 1000 for v in values)


def _is_numeric(column: pd.Series) -> bool:
    """
    Whether a column holds numbers, apart from missing values.
    Text that looks like numbers does not count: for the model, it is a category.
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        return False
    if column.dtype != object:
        return pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column)
    values = column.dropna()
    try:
        values.astype(float)
    except (TypeError, ValueError):
        return False
    return not any(isinstance(value, str) for value in values)
