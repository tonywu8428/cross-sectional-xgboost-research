"""Calendar alignment, signal-time eligibility, and target construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS
from .data import active_members
from .features import compute_price_volume_features, percentile_rank_features


def map_execution_dates(
    signal_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    spy_sessions: pd.DatetimeIndex,
    exit_sessions_after_entry: int = 20,
) -> pd.DataFrame:
    """Map each signal to the next SPY session and session +20 exit."""

    sessions = pd.DatetimeIndex(spy_sessions).tz_localize(None).normalize().sort_values().unique()
    rows: list[dict[str, pd.Timestamp]] = []
    for value in pd.DatetimeIndex(signal_dates):
        signal = pd.Timestamp(value).normalize()
        signal_position = sessions.searchsorted(signal, side="right")
        if signal_position >= len(sessions):
            entry = pd.NaT
            exit_date = pd.NaT
        else:
            entry = sessions[signal_position]
            exit_position = signal_position + exit_sessions_after_entry
            exit_date = sessions[exit_position] if exit_position < len(sessions) else pd.NaT
        rows.append({"signal_date": signal, "entry_date": entry, "exit_date": exit_date})
    return pd.DataFrame(rows)


def _finite_positive(value: object) -> bool:
    return bool(pd.notna(value) and np.isfinite(float(value)) and float(value) > 0.0)


def build_signal_eligibility(
    intervals: pd.DataFrame,
    prices: Mapping[str, pd.DataFrame],
    spy_ohlcv: pd.DataFrame,
    signal_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    minimum_history_sessions: int = 252,
) -> pd.DataFrame:
    """Build candidate rows using no information later than the entry session.

    Exit prices are deliberately absent from this function. Each active member
    receives an eligibility flag and a stable exclusion reason.
    """

    schedule = map_execution_dates(signal_dates, spy_ohlcv.index)
    feature_cache = {
        ticker: compute_price_volume_features(frame, spy_ohlcv)
        for ticker, frame in prices.items()
        if ticker != "SPY"
    }
    spy_sessions = pd.DatetimeIndex(spy_ohlcv.index).sort_values().unique()
    rows: list[dict[str, object]] = []

    for dates in schedule.itertuples(index=False):
        signal = pd.Timestamp(dates.signal_date)
        entry = dates.entry_date
        history_position = int(spy_sessions.searchsorted(signal, side="left"))
        for ticker in active_members(intervals, signal):
            record: dict[str, object] = {
                "ticker": ticker,
                "signal_date": signal,
                "entry_date": entry,
                "exit_date": dates.exit_date,
                "eligible": False,
                "exclusion_reason": None,
            }
            price = prices.get(str(ticker))
            if price is None:
                record["exclusion_reason"] = "missing_price_history"
            elif pd.isna(entry):
                record["exclusion_reason"] = "missing_entry_session"
            elif history_position < minimum_history_sessions:
                record["exclusion_reason"] = "insufficient_market_history"
            elif signal not in price.index or not _finite_positive(price.at[signal, "close"]):
                record["exclusion_reason"] = "missing_signal_close"
            elif entry not in price.index or not _finite_positive(price.at[entry, "open"]):
                record["exclusion_reason"] = "missing_entry_open"
            elif not _finite_positive(price.at[signal, "volume"]):
                record["exclusion_reason"] = "nonpositive_signal_volume"
            else:
                feature_row = feature_cache[str(ticker)].reindex([signal]).iloc[0]
                record.update(feature_row.to_dict())
                if not np.isfinite(feature_row.to_numpy(dtype=float)).all():
                    record["exclusion_reason"] = "incomplete_features"
                else:
                    record["eligible"] = True
                    record["entry_open"] = float(price.at[entry, "open"])
            rows.append(record)

    base_columns = [
        "ticker",
        "signal_date",
        "entry_date",
        "exit_date",
        "eligible",
        "exclusion_reason",
        "entry_open",
    ]
    result = pd.DataFrame(rows)
    for column in base_columns:
        if column not in result:
            result[column] = pd.Series(dtype="object")
    for column in FEATURE_COLUMNS:
        if column not in result:
            result[column] = pd.Series(dtype="float64")
    if result.empty:
        return result.loc[:, [*base_columns, *FEATURE_COLUMNS]]
    return result.sort_values(["signal_date", "ticker"], ignore_index=True)


def add_forward_outcomes(
    eligibility: pd.DataFrame,
    prices: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach scheduled exit prices and returns without changing eligibility."""

    result = eligibility.copy()
    result["exit_open"] = np.nan
    result["forward_return_20d"] = np.nan
    result["outcome_available"] = False
    result["outcome_exclusion_reason"] = None
    for index, row in result.loc[result["eligible"]].iterrows():
        exit_date = row["exit_date"]
        price = prices.get(str(row["ticker"]))
        if pd.isna(exit_date):
            result.at[index, "outcome_exclusion_reason"] = "missing_scheduled_exit_session"
            continue
        if price is None or exit_date not in price.index:
            result.at[index, "outcome_exclusion_reason"] = "missing_scheduled_exit_open"
            continue
        exit_open = price.at[exit_date, "open"]
        if not _finite_positive(exit_open):
            result.at[index, "outcome_exclusion_reason"] = "invalid_scheduled_exit_open"
            continue
        result.at[index, "exit_open"] = float(exit_open)
        result.at[index, "forward_return_20d"] = float(exit_open) / float(row["entry_open"]) - 1.0
        result.at[index, "outcome_available"] = True
    return result


def add_within_date_labels(
    frame: pd.DataFrame,
    *,
    date_column: str = "signal_date",
    outcome_column: str = "forward_return_20d",
    label_column: str = "label_percentile",
) -> pd.DataFrame:
    """Rank finite outcomes within each signal date; missing outcomes stay NaN."""

    result = frame.copy()
    finite = np.isfinite(pd.to_numeric(result[outcome_column], errors="coerce"))
    result[label_column] = np.nan
    result.loc[finite, label_column] = (
        result.loc[finite].groupby(date_column, sort=False)[outcome_column].rank(
            method="average", pct=True
        )
    )
    return result


def build_research_dataset(
    intervals: pd.DataFrame,
    prices: Mapping[str, pd.DataFrame],
    signal_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    spy_ticker: str = "SPY",
    minimum_history_sessions: int = 252,
) -> pd.DataFrame:
    """Construct eligible observations, raw outcomes, labels, and feature ranks."""

    spy = prices[spy_ticker]
    eligibility = build_signal_eligibility(
        intervals,
        prices,
        spy,
        signal_dates,
        minimum_history_sessions=minimum_history_sessions,
    )
    outcomes = add_forward_outcomes(eligibility, prices)
    labelled = add_within_date_labels(outcomes)
    eligible = labelled.loc[labelled["eligible"]].reset_index(drop=True)
    return percentile_rank_features(eligible) if not eligible.empty else eligible
