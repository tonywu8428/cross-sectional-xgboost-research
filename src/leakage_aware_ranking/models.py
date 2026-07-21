"""Deterministic model wrappers and leakage-aware calendar splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


RIDGE_DEFAULTS: dict[str, object] = {"alpha": 1.0, "fit_intercept": True}
XGB_DEFAULTS: dict[str, object] = {
    "objective": "reg:squarederror",
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.05,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 0,
    "verbosity": 0,
}


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _numeric_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    _require_columns(frame, columns)
    values = frame.loc[:, list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("model features must be finite")
    return values


class DataFrameRegressor:
    """Small sklearn-compatible wrapper that preserves DataFrame row indexes."""

    prediction_column = "score"

    def __init__(
        self,
        feature_columns: Sequence[str],
        target_column: str,
        estimator: object,
        prediction_column: str = "score",
    ) -> None:
        if not feature_columns:
            raise ValueError("feature_columns cannot be empty")
        self.feature_columns = tuple(feature_columns)
        self.target_column = target_column
        self.estimator = estimator
        self.prediction_column = prediction_column
        self.is_fitted_ = False

    def fit(self, frame: pd.DataFrame) -> "DataFrameRegressor":
        _require_columns(frame, [*self.feature_columns, self.target_column])
        x = _numeric_matrix(frame, self.feature_columns)
        y = frame[self.target_column].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("model target must be finite")
        self.estimator.fit(x, y)
        self.is_fitted_ = True
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("fit must be called before predict")
        values = np.asarray(
            self.estimator.predict(_numeric_matrix(frame, self.feature_columns)),
            dtype=float,
        )
        return pd.DataFrame({self.prediction_column: values}, index=frame.index)


class RidgePercentileModel(DataFrameRegressor):
    """Ridge baseline trained on the within-date percentile target."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        target_column: str = "label_percentile",
        prediction_column: str = "ridge_percentile_score",
        **overrides: object,
    ) -> None:
        params = {**RIDGE_DEFAULTS, **overrides}
        super().__init__(
            feature_columns,
            target_column,
            Ridge(**params),
            prediction_column,
        )


class XGBPercentileModel(DataFrameRegressor):
    """Fixed shallow XGBoost model trained on the percentile target."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        target_column: str = "label_percentile",
        prediction_column: str = "xgb_percentile_score",
        **overrides: object,
    ) -> None:
        from xgboost import XGBRegressor

        params = {**XGB_DEFAULTS, **overrides}
        super().__init__(
            feature_columns,
            target_column,
            XGBRegressor(**params),
            prediction_column,
        )


class XGBRawReturnModel(DataFrameRegressor):
    """Required ablation using the same XGBoost spec on raw forward return."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        target_column: str = "forward_return_20d",
        prediction_column: str = "xgb_raw_return_score",
        **overrides: object,
    ) -> None:
        from xgboost import XGBRegressor

        params = {**XGB_DEFAULTS, **overrides}
        super().__init__(
            feature_columns,
            target_column,
            XGBRegressor(**params),
            prediction_column,
        )


@dataclass(frozen=True)
class DateSplit:
    """One expanding split, including the dates intentionally purged."""

    train: pd.DataFrame
    evaluation: pd.DataFrame
    train_dates: tuple[pd.Timestamp, ...]
    purged_dates: tuple[pd.Timestamp, ...]
    evaluation_dates: tuple[pd.Timestamp, ...]


def _dated_copy(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    _require_columns(frame, [date_col])
    result = frame.copy()
    result[date_col] = pd.to_datetime(result[date_col], errors="raise")
    if result[date_col].isna().any():
        raise ValueError(f"{date_col} cannot contain missing dates")
    return result


def expanding_date_splits(
    frame: pd.DataFrame,
    date_col: str,
    min_train_sessions: int,
    evaluation_sessions: int = 1,
    purge_sessions: int = 20,
    step_sessions: int | None = None,
) -> Iterator[DateSplit]:
    """Yield calendar-ordered expanding splits with a date-level purge.

    Sessions are distinct values in ``date_col``. Rows from the 20 sessions
    immediately before each evaluation window are excluded from training.
    """

    if min_train_sessions < 1 or evaluation_sessions < 1 or purge_sessions < 0:
        raise ValueError("session counts must be positive (purge may be zero)")
    step = evaluation_sessions if step_sessions is None else step_sessions
    if step < 1:
        raise ValueError("step_sessions must be positive")

    dated = _dated_copy(frame, date_col)
    dates = pd.DatetimeIndex(dated[date_col].drop_duplicates().sort_values())
    first_evaluation = min_train_sessions + purge_sessions

    for start in range(first_evaluation, len(dates), step):
        stop = start + evaluation_sessions
        if stop > len(dates):
            break
        train_stop = start - purge_sessions
        train_dates = dates[:train_stop]
        purged_dates = dates[train_stop:start]
        evaluation_dates = dates[start:stop]
        yield DateSplit(
            train=dated.loc[dated[date_col].isin(train_dates)].copy(),
            evaluation=dated.loc[dated[date_col].isin(evaluation_dates)].copy(),
            train_dates=tuple(train_dates),
            purged_dates=tuple(purged_dates),
            evaluation_dates=tuple(evaluation_dates),
        )


def purged_train_evaluation_split(
    frame: pd.DataFrame,
    date_col: str,
    evaluation_start: str | pd.Timestamp,
    evaluation_end: str | pd.Timestamp | None = None,
    purge_sessions: int = 20,
    label_end_col: str | None = "exit_date",
) -> DateSplit:
    """Build one expanding split around an explicit evaluation date range.

    When ``label_end_col`` is available, training rows are retained only when
    their realized-label interval ends before evaluation starts. This is the
    correct purge for weekly signals with 20-market-session outcomes. The
    date-count fallback exists for generic datasets without explicit label
    end dates.
    """

    if purge_sessions < 0:
        raise ValueError("purge_sessions cannot be negative")
    dated = _dated_copy(frame, date_col)
    start = pd.Timestamp(evaluation_start)
    end = start if evaluation_end is None else pd.Timestamp(evaluation_end)
    if end < start:
        raise ValueError("evaluation_end must not precede evaluation_start")

    all_dates = pd.DatetimeIndex(dated[date_col].drop_duplicates().sort_values())
    prior_dates = all_dates[all_dates < start]
    if label_end_col is not None and label_end_col in dated.columns:
        dated[label_end_col] = pd.to_datetime(dated[label_end_col], errors="coerce")
        prior = dated.loc[dated[date_col] < start]
        train_mask = prior[label_end_col].notna() & (prior[label_end_col] < start)
        train_dates = pd.DatetimeIndex(
            prior.loc[train_mask, date_col].drop_duplicates().sort_values()
        )
        purged_dates = pd.DatetimeIndex(
            prior.loc[~train_mask, date_col].drop_duplicates().sort_values()
        )
    else:
        train_dates = prior_dates[:-purge_sessions] if purge_sessions else prior_dates
        purged_dates = prior_dates[-purge_sessions:] if purge_sessions else prior_dates[:0]
    evaluation_dates = all_dates[(all_dates >= start) & (all_dates <= end)]
    if evaluation_dates.empty:
        raise ValueError("evaluation range contains no observations")

    return DateSplit(
        train=dated.loc[dated[date_col].isin(train_dates)].copy(),
        evaluation=dated.loc[dated[date_col].isin(evaluation_dates)].copy(),
        train_dates=tuple(train_dates),
        purged_dates=tuple(purged_dates),
        evaluation_dates=tuple(evaluation_dates),
    )
