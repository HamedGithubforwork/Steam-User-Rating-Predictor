"""Small helper classes and functions used across the Steam rating project.

This file keeps reusable pieces in one place so preprocessing and training stay
shorter and easier to follow.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin

# Steam text fields such as genres or developers are stored like "Action;RPG;Indie".
# This pattern splits on semicolons while being tolerant of extra spaces around them.
_SPLIT_PATTERN = re.compile(r"\s*;\s*")


def split_semicolon_string(value: object) -> List[str]:
    """Turn a semicolon-separated cell into a clean list of unique labels.

    The goal is to make messy text fields easier to encode later. Empty values
    become empty lists, and repeated labels are removed while keeping order.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, list):
        tokens = value
    else:
        text = str(value).strip()
        if not text:
            return []
        tokens = _SPLIT_PATTERN.split(text)

    cleaned = []
    seen = set()
    for token in tokens:
        token = str(token).strip()
        if not token:
            continue
        if token not in seen:
            cleaned.append(token)
            seen.add(token)
    return cleaned


class MeanRegressor(BaseEstimator, RegressorMixin):
    """Very simple baseline that always predicts the training-set mean.

    This gives the project a reference point: a real model should beat this.
    """

    def fit(self, X: object, y: Sequence[float]) -> "MeanRegressor":
        self.constant_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: Sequence[object]) -> np.ndarray:
        return np.full(shape=(len(X),), fill_value=self.constant_, dtype=float)


class MedianRegressor(BaseEstimator, RegressorMixin):
    """Baseline that always predicts the training-set median.

    This is useful when the target distribution may have skew or outliers.
    """

    def fit(self, X: object, y: Sequence[float]) -> "MedianRegressor":
        self.constant_ = float(np.median(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: Sequence[object]) -> np.ndarray:
        return np.full(shape=(len(X),), fill_value=self.constant_, dtype=float)


class SemicolonMultiHotEncoder(BaseEstimator, TransformerMixin):
    """Encode semicolon-separated labels as one binary column per learned label.

    Example idea:
    - input cell: "Action;RPG"
    - learned labels: ["Action", "Indie", "RPG"]
    - output row: [1, 0, 1]

    The encoder can optionally keep only the top_k most frequent labels so the
    feature space does not explode for long tail categories.
    """

    def __init__(self, top_k: int | None = None, prefix: str = "label") -> None:
        self.top_k = top_k
        self.prefix = prefix

    def fit(self, X: Sequence[Sequence[object]], y: object = None) -> "SemicolonMultiHotEncoder":
        """Learn which labels should get their own output columns.

        We count label frequency on the training data and optionally keep only
        the most common ones.
        """
        series = self._to_series(X)
        counter: Counter[str] = Counter()
        for value in series:
            counter.update(split_semicolon_string(value))

        ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if self.top_k is not None:
            ordered = ordered[: self.top_k]

        self.labels_ = [label for label, _ in ordered]
        self.label_to_index_ = {label: idx for idx, label in enumerate(self.labels_)}
        self.feature_names_in_ = [self.prefix]
        return self

    def transform(self, X: Sequence[Sequence[object]]) -> np.ndarray:
        """Convert each input row into a multi-hot vector using the learned labels."""
        series = self._to_series(X)
        output = np.zeros((len(series), len(self.labels_)), dtype=float)

        for row_idx, value in enumerate(series):
            for label in split_semicolon_string(value):
                idx = self.label_to_index_.get(label)
                if idx is not None:
                    output[row_idx, idx] = 1.0

        return output

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        """Return readable output names so model features stay interpretable."""
        return np.asarray([f"{self.prefix}__{label}" for label in self.labels_], dtype=object)

    @staticmethod
    def _to_series(X: Sequence[Sequence[object]]) -> pd.Series:
        """Normalize different input shapes into one pandas Series.

        ColumnTransformer may pass a DataFrame, Series, or ndarray depending on
        the pipeline step, so this helper keeps the encoder tolerant of those cases.
        """
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != 1:
                raise ValueError("SemicolonMultiHotEncoder expects exactly one input column.")
            return X.iloc[:, 0]

        if isinstance(X, pd.Series):
            return X

        array = np.asarray(X, dtype=object)
        if array.ndim == 1:
            return pd.Series(array)
        if array.ndim == 2 and array.shape[1] == 1:
            return pd.Series(array[:, 0])

        raise ValueError("SemicolonMultiHotEncoder expects a single 1D column of values.")


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute root mean squared error.

    RMSE is one of the main project metrics, so this helper keeps the formula
    in one place and makes evaluation code easier to read.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))
