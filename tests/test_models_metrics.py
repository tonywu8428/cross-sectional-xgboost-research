import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from leakage_aware_ranking.metrics import (
    date_level_spearman_ic,
    orthogonalized_score_ic,
    moving_block_bootstrap_ci,
)
from leakage_aware_ranking.models import (
    RidgePercentileModel,
    XGBPercentileModel,
    XGBRawReturnModel,
    expanding_date_splits,
    purged_train_evaluation_split,
)
from leakage_aware_ranking.portfolio import account_four_sleeve_portfolio


def test_date_level_rank_ic_is_computed_before_time_aggregation():
    frame = pd.DataFrame(
        {
            "signal_date": ["2025-01-03"] * 3 + ["2025-01-10"] * 3,
            "score": [1, 2, 3, 1, 2, 3],
            "realized": [10, 20, 30, 30, 20, 10],
        }
    )

    result = date_level_spearman_ic(
        frame, "signal_date", "score", "realized"
    )

    assert result["n_obs"].tolist() == [3, 3]
    assert result["rank_ic"].tolist() == pytest.approx([1.0, -1.0])
    assert result["rank_ic"].mean() == pytest.approx(0.0)


def test_orthogonalized_score_ic_residualizes_model_score_within_each_date():
    momentum = np.array([-1.0, -1.0, 1.0, 1.0])
    orthogonal_signal = np.array([1.0, -1.0, 2.0, -2.0])
    frame = pd.DataFrame(
        {
            "date": ["2025-01-03"] * 4,
            "model": 2.0 * momentum + orthogonal_signal,
            "momentum": momentum,
            "future": orthogonal_signal,
        }
    )

    result = orthogonalized_score_ic(
        frame, "date", "model", "momentum", "future"
    )

    assert result.loc[0, "orthogonalized_score_ic"] == pytest.approx(1.0)


def test_moving_block_bootstrap_is_deterministic_and_contains_constant_mean():
    date_ic = pd.DataFrame(
        {"date": pd.date_range("2025-01-01", periods=8), "rank_ic": [0.2] * 8}
    )

    first = moving_block_bootstrap_ci(
        date_ic, date_col="date", block_length=3, n_bootstrap=100, random_state=7
    )
    second = moving_block_bootstrap_ci(
        date_ic, date_col="date", block_length=3, n_bootstrap=100, random_state=7
    )

    pdt.assert_frame_equal(first, second)
    assert first.loc[0, "mean_ic"] == pytest.approx(0.2)
    assert first.loc[0, "ci_lower"] == pytest.approx(0.2)
    assert first.loc[0, "ci_upper"] == pytest.approx(0.2)


def test_expanding_split_purges_exactly_twenty_explicit_sessions():
    dates = pd.bdate_range("2024-01-01", periods=30)
    frame = pd.DataFrame(
        {"signal_date": np.repeat(dates, 2), "ticker": ["A", "B"] * len(dates)}
    )

    first = next(
        expanding_date_splits(
            frame,
            date_col="signal_date",
            min_train_sessions=5,
            evaluation_sessions=1,
            purge_sessions=20,
        )
    )

    assert first.train_dates == tuple(dates[:5])
    assert first.purged_dates == tuple(dates[5:25])
    assert first.evaluation_dates == (dates[25],)
    assert first.train["signal_date"].max() < first.purged_dates[0]
    assert len(first.evaluation) == 2


def test_explicit_split_purges_only_labels_overlapping_evaluation_start():
    signal_dates = pd.to_datetime(
        ["2024-11-29", "2024-12-06", "2024-12-13", "2024-12-20", "2025-01-03"]
    )
    frame = pd.DataFrame(
        {
            "signal_date": signal_dates,
            "exit_date": pd.to_datetime(
                ["2024-12-27", "2025-01-06", "2025-01-13", "2025-01-21", "2025-02-03"]
            ),
            "ticker": ["A"] * 5,
        }
    )

    split = purged_train_evaluation_split(
        frame,
        date_col="signal_date",
        evaluation_start="2025-01-01",
        evaluation_end="2025-12-31",
        label_end_col="exit_date",
    )

    assert split.train_dates == (pd.Timestamp("2024-11-29"),)
    assert split.purged_dates == (
        pd.Timestamp("2024-12-06"),
        pd.Timestamp("2024-12-13"),
        pd.Timestamp("2024-12-20"),
    )
    assert split.evaluation_dates == (pd.Timestamp("2025-01-03"),)


def test_entry_and_exit_one_way_costs_are_charged_on_correct_notionals():
    tickers = [f"T{i:02d}" for i in range(10)]
    frame = pd.DataFrame(
        {
            "signal_date": ["2025-01-03"] * 10,
            "entry_date": ["2025-01-06"] * 10,
            "exit_date": ["2025-02-03"] * 10,
            "ticker": tickers,
            "score": np.arange(10, dtype=float),
            "entry_price": [100.0] * 10,
            "exit_price": [100.0] * 9 + [110.0],
        }
    )

    result = account_four_sleeve_portfolio(frame, cost_bps=10)
    lot = result.lots.iloc[0]
    summary = result.signal_portfolios.iloc[0]

    assert lot["ticker"] == "T09"
    assert lot["capital_weight"] == pytest.approx(0.25)
    assert lot["entry_cost"] == pytest.approx(0.25 * 0.001)
    assert lot["exit_cost"] == pytest.approx(0.25 * 1.10 * 0.001)
    assert lot["gross_pnl"] == pytest.approx(0.25 * 0.10)
    assert lot["net_pnl"] == pytest.approx(0.025 - 0.00025 - 0.000275)
    assert summary["net_sleeve_return"] == pytest.approx(0.0979)
    assert result.exclusions.empty


def test_same_ticker_on_later_signal_remains_an_independent_lot():
    rows = []
    for date, entry, exit_date in [
        ("2025-01-03", "2025-01-06", "2025-02-03"),
        ("2025-01-10", "2025-01-13", "2025-02-10"),
    ]:
        for index in range(10):
            rows.append(
                {
                    "signal_date": date,
                    "entry_date": entry,
                    "exit_date": exit_date,
                    "ticker": "WINNER" if index == 9 else f"X{index}",
                    "score": index,
                    "entry_price": 100.0,
                    "exit_price": 101.0,
                }
            )

    result = account_four_sleeve_portfolio(pd.DataFrame(rows), cost_bps=0)

    assert result.lots["ticker"].tolist() == ["WINNER", "WINNER"]
    assert result.lots["sleeve_id"].tolist() == [0, 1]


def test_selected_missing_exit_invalidates_and_reports_whole_signal_portfolio():
    frame = pd.DataFrame(
        {
            "signal_date": ["2025-01-03"] * 10,
            "entry_date": ["2025-01-06"] * 10,
            "exit_date": ["2025-02-03"] * 10,
            "ticker": [f"T{i}" for i in range(10)],
            "score": np.arange(10),
            "entry_price": [100.0] * 10,
            "exit_price": [101.0] * 9 + [np.nan],
        }
    )

    result = account_four_sleeve_portfolio(frame)

    assert not bool(result.signal_portfolios.loc[0, "portfolio_valid"])
    assert np.isnan(result.signal_portfolios.loc[0, "net_total_capital_pnl"])
    assert result.exclusions.loc[0, "affected_tickers"] == "T9"


def test_dataframe_model_wrappers_are_deterministic_and_keep_indexes():
    x = np.linspace(-1.0, 1.0, 40)
    frame = pd.DataFrame(
        {
            "f1": x,
            "f2": x**2,
            "label_percentile": (x + 1.0) / 2.0,
            "forward_return_20d": x * 0.05,
        },
        index=np.arange(100, 140),
    )

    ridge = RidgePercentileModel(["f1", "f2"]).fit(frame)
    ridge_prediction = ridge.predict(frame.iloc[:3])
    assert ridge_prediction.index.tolist() == [100, 101, 102]
    assert ridge_prediction.columns.tolist() == ["ridge_percentile_score"]

    xgb_a = XGBPercentileModel(["f1", "f2"], n_estimators=12).fit(frame)
    xgb_b = XGBPercentileModel(["f1", "f2"], n_estimators=12).fit(frame)
    pdt.assert_frame_equal(xgb_a.predict(frame), xgb_b.predict(frame))

    raw = XGBRawReturnModel(["f1", "f2"], n_estimators=12).fit(frame)
    assert raw.predict(frame).columns.tolist() == ["xgb_raw_return_score"]
