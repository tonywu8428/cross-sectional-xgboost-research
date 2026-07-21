from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt

from leakage_aware_ranking.data import (
    active_members,
    load_membership_intervals,
    load_ohlcv_cache,
    select_weekly_signal_dates,
)
from leakage_aware_ranking.dataset import (
    add_forward_outcomes,
    add_within_date_labels,
    build_signal_eligibility,
    map_execution_dates,
)
from leakage_aware_ranking.features import compute_price_volume_features


def _prices(sessions: pd.DatetimeIndex, scale: float = 1.0) -> pd.DataFrame:
    close = scale * (100.0 + np.arange(len(sessions)) * 0.2 + np.sin(np.arange(len(sessions)) / 9))
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0 + np.arange(len(sessions)),
        },
        index=sessions,
    ).rename_axis("date")


def test_weekly_signal_and_execution_date_alignment() -> None:
    sessions = pd.bdate_range("2023-01-02", periods=40).difference(
        pd.DatetimeIndex(["2023-01-16", "2023-02-20"])
    )
    weekly = select_weekly_signal_dates(sessions)
    assert list(weekly[:2]) == [pd.Timestamp("2023-01-06"), pd.Timestamp("2023-01-13")]

    schedule = map_execution_dates([weekly[0]], sessions, exit_sessions_after_entry=20)
    assert schedule.loc[0, "entry_date"] == pd.Timestamp("2023-01-09")
    assert schedule.loc[0, "exit_date"] == sessions[sessions.get_loc("2023-01-09") + 20]


def test_membership_intervals_are_start_inclusive_end_exclusive() -> None:
    intervals = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "start_date": pd.to_datetime(["2023-01-10", "2023-01-01"]),
            "end_date": pd.to_datetime(["2023-01-20", None]),
        }
    )
    assert list(active_members(intervals, "2023-01-10")) == ["AAA", "BBB"]
    assert list(active_members(intervals, "2023-01-20")) == ["BBB"]


def test_local_membership_aliases_and_nested_cache_layout(tmp_path) -> None:
    membership_path = tmp_path / "membership.csv"
    pd.DataFrame(
        {
            "ticker": ["AAA"],
            "member_start_date": ["2023-01-01"],
            "member_end_exclusive_date": [None],
        }
    ).to_csv(membership_path, index=False)
    intervals = load_membership_intervals(membership_path)
    assert list(intervals.columns) == ["ticker", "start_date", "end_date"]

    ticker_dir = tmp_path / "cache" / "AAA"
    ticker_dir.mkdir(parents=True)
    sessions = pd.bdate_range("2023-01-02", periods=3)
    frame = _prices(sessions).reset_index()
    frame.columns = [column.title() for column in frame.columns]
    frame.to_parquet(ticker_dir / "swing_1d_adjusted.parquet", index=False)
    cache = load_ohlcv_cache(tmp_path / "cache", ["AAA"])
    assert list(cache) == ["AAA"]
    assert list(cache["AAA"].columns) == ["open", "high", "low", "close", "volume"]


def test_features_do_not_change_when_future_prices_change() -> None:
    sessions = pd.bdate_range("2021-01-01", periods=330)
    asset = _prices(sessions)
    spy = _prices(sessions, scale=2.0)
    cutoff = sessions[280]
    expected = compute_price_volume_features(asset, spy).loc[:cutoff]

    changed_asset = asset.copy()
    changed_spy = spy.copy()
    changed_asset.loc[changed_asset.index > cutoff, ["open", "close", "volume"]] *= 50
    changed_spy.loc[changed_spy.index > cutoff, "close"] *= 0.1
    actual = compute_price_volume_features(changed_asset, changed_spy).loc[:cutoff]
    pdt.assert_frame_equal(actual, expected)


def test_missing_future_exit_does_not_change_signal_eligibility() -> None:
    sessions = pd.bdate_range("2021-01-01", periods=340)
    spy = _prices(sessions, scale=2.0)
    asset = _prices(sessions)
    signal = sessions[280]
    schedule = map_execution_dates([signal], sessions)
    exit_date = schedule.loc[0, "exit_date"]
    intervals = pd.DataFrame(
        {"ticker": ["AAA"], "start_date": [sessions[0]], "end_date": [pd.NaT]}
    )

    with_exit = {"SPY": spy, "AAA": asset}
    without_exit_asset = asset.drop(exit_date)
    without_exit = {"SPY": spy, "AAA": without_exit_asset}
    eligible_a = build_signal_eligibility(intervals, with_exit, spy, [signal])
    eligible_b = build_signal_eligibility(intervals, without_exit, spy, [signal])
    assert bool(eligible_a.loc[0, "eligible"])
    assert bool(eligible_b.loc[0, "eligible"])

    outcome_a = add_forward_outcomes(eligible_a, with_exit)
    outcome_b = add_forward_outcomes(eligible_b, without_exit)
    assert bool(outcome_a.loc[0, "outcome_available"])
    assert not bool(outcome_b.loc[0, "outcome_available"])
    assert outcome_b.loc[0, "outcome_exclusion_reason"] == "missing_scheduled_exit_open"
    assert bool(outcome_b.loc[0, "eligible"])


def test_within_date_percentile_labels_handle_ties_and_missing_outcomes() -> None:
    date_a = pd.Timestamp("2024-01-05")
    frame = pd.DataFrame(
        {
            "signal_date": [date_a, date_a, date_a, date_a, pd.Timestamp("2024-01-12")],
            "forward_return_20d": [-0.1, 0.2, 0.2, np.nan, 0.5],
        }
    )
    labelled = add_within_date_labels(frame)
    assert labelled.loc[0, "label_percentile"] == 1 / 3
    assert labelled.loc[1, "label_percentile"] == 5 / 6
    assert labelled.loc[2, "label_percentile"] == 5 / 6
    assert np.isnan(labelled.loc[3, "label_percentile"])
    assert labelled.loc[4, "label_percentile"] == 1.0
