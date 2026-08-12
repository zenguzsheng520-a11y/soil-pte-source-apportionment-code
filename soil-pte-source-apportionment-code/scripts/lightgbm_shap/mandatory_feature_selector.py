"""Fold-safe feature selector that never removes domain-core variables."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_regression


class MandatoryPlusSelectKBest(BaseEstimator, TransformerMixin):
    """Keep mandatory transformed columns and rank only supplementary columns."""

    def __init__(self, mandatory_indices: tuple[int, ...], extra_feature_count: int):
        self.mandatory_indices = mandatory_indices
        self.extra_feature_count = extra_feature_count

    def fit(self, X: np.ndarray, y: np.ndarray):
        values = np.asarray(X, dtype=float)
        self.n_features_in_ = values.shape[1]
        mandatory = np.asarray(sorted(set(self.mandatory_indices)), dtype=int)
        if np.any(mandatory < 0) or np.any(mandatory >= self.n_features_in_):
            raise ValueError("Mandatory feature index is outside the transformed matrix.")
        mandatory_set = set(mandatory)
        remaining = np.asarray(
            [index for index in range(self.n_features_in_) if index not in mandatory_set],
            dtype=int,
        )
        count = min(int(self.extra_feature_count), len(remaining))
        if count > 0:
            scores, _ = f_regression(values[:, remaining], np.asarray(y, dtype=float))
            scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(float).max)
            chosen = remaining[np.argsort(scores)[-count:]]
        else:
            chosen = np.asarray([], dtype=int)
        self.selected_indices_ = np.asarray(sorted(set(mandatory) | set(chosen)), dtype=int)
        self.support_mask_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_mask_[self.selected_indices_] = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)[:, self.selected_indices_]

    def get_support(self, indices: bool = False):
        return self.selected_indices_.copy() if indices else self.support_mask_.copy()

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = np.asarray(
                [f"x{index}" for index in range(self.n_features_in_)], dtype=object
            )
        return np.asarray(input_features, dtype=object)[self.selected_indices_]
