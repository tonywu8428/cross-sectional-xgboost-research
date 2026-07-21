"""Prespecified adjusted price and volume features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS


def _rolling_max_drawdown(values: np.ndarray) -> float:
    peaks = np.maximum.accumulate(values)
    return float(np.min(values / peaks - 1.0))


def compute_price_volume_features(
    ohlcv: pd.DataFrame,
    spy_ohlcv: pd.DataFrame,
) -> pd.DataFrame:
    """Compute v1 raw features using observations at or before each row date."""

    close = ohlcv["close"].astype(float)
    volume = ohlcv["volume"].astype(float)
    returns = close.pct_change(fill_method=None)
    spy_returns = spy_ohlcv["close"].astype(float).pct_change(fill_method=None).reindex(close.index)

    covariance = returns.rolling(60, min_periods=60).cov(spy_returns)
    market_variance = spy_returns.rolling(60, min_periods=60).var()
    asset_variance = returns.rolling(60, min_periods=60).var()
    beta = covariance / market_variance
    residual_variance = (asset_variance - covariance.pow(2) / market_variance).clip(lower=0.0)
    dollar_volume = close * volume
    adv20 = dollar_volume.rolling(20, min_periods=20).mean()

    result = pd.DataFrame(index=close.index)
    result["return_5d"] = close.pct_change(5, fill_method=None)
    result["return_20d"] = close.pct_change(20, fill_method=None)
    result["return_60d"] = close.pct_change(60, fill_method=None)
    result["return_120d"] = close.pct_change(120, fill_method=None)
    result["momentum_6_1"] = close.shift(21) / close.shift(126) - 1.0
    result["momentum_12_1"] = close.shift(21) / close.shift(252) - 1.0
    result["distance_52w_high"] = close / close.rolling(252, min_periods=252).max() - 1.0
    result["realized_vol_20d"] = returns.rolling(20, min_periods=20).std() * np.sqrt(252.0)
    result["realized_vol_60d"] = returns.rolling(60, min_periods=60).std() * np.sqrt(252.0)
    result["beta_60d"] = beta
    result["residual_vol_60d"] = np.sqrt(residual_variance * 252.0)
    result["avg_dollar_volume_20d"] = adv20
    result["avg_dollar_volume_20d_change"] = adv20 / adv20.shift(20) - 1.0
    result["amihud_20d"] = (returns.abs() / dollar_volume).rolling(20, min_periods=20).mean()
    result["max_drawdown_60d"] = close.rolling(60, min_periods=60).apply(
        _rolling_max_drawdown, raw=True
    )
    return result.loc[:, FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def percentile_rank_features(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    date_column: str = "signal_date",
    suffix: str = "_rank",
) -> pd.DataFrame:
    """Append same-date percentile ranks without changing raw features."""

    result = frame.copy()
    ranked = result.groupby(date_column, sort=False)[list(feature_columns)].rank(
        method="average", pct=True
    )
    ranked.columns = [f"{column}{suffix}" for column in feature_columns]
    return pd.concat([result, ranked], axis=1)
