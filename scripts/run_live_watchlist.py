from __future__ import annotations

import argparse
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from leakage_aware_ranking.config import FEATURE_COLUMNS, RANKED_FEATURE_COLUMNS
from leakage_aware_ranking.data import active_members, load_membership_intervals
from leakage_aware_ranking.features import compute_price_volume_features
from leakage_aware_ranking.models import RidgePercentileModel, XGBPercentileModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a research-only live US watchlist.")
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top", type=int, default=20)
    return parser.parse_args()


def last_completed_us_date() -> tuple[pd.Timestamp, str]:
    now = datetime.now(ZoneInfo("America/New_York"))
    cutoff = pd.Timestamp(now.date())
    status = "after_close"
    if now.time() < time(16, 15):
        cutoff -= pd.Timedelta(days=1)
        status = "market_open_or_preclose"
    return cutoff, status


def normalize_download(raw: pd.DataFrame, ticker: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    try:
        frame = raw[ticker].copy()
    except KeyError:
        return pd.DataFrame()
    frame.columns = [str(column).lower() for column in frame.columns]
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    columns = ["open", "high", "low", "close", "volume"]
    if not set(columns).issubset(frame.columns):
        return pd.DataFrame()
    return frame.loc[frame.index <= cutoff, columns].dropna(how="all").sort_index()


def build_live_features(
    prices: dict[str, pd.DataFrame], tickers: list[str], signal_date: pd.Timestamp
) -> pd.DataFrame:
    spy = prices["SPY"]
    rows: list[dict[str, object]] = []
    for ticker in tickers:
        frame = prices.get(ticker)
        if frame is None or signal_date not in frame.index:
            continue
        features = compute_price_volume_features(frame, spy).reindex([signal_date]).iloc[0]
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            continue
        rows.append({"ticker": ticker, "signal_date": signal_date, **features.to_dict()})
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    ranked = result[list(FEATURE_COLUMNS)].rank(method="average", pct=True)
    ranked.columns = list(RANKED_FEATURE_COLUMNS)
    return pd.concat([result, ranked], axis=1)


def main() -> None:
    args = parse_args()
    cutoff, market_status = last_completed_us_date()
    intervals = load_membership_intervals(args.membership)
    tickers = list(active_members(intervals, cutoff).astype(str))
    download_tickers = sorted(set([*tickers, "SPY"]))
    raw = yf.download(
        download_tickers,
        period="2y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )
    prices = {
        ticker: frame
        for ticker in download_tickers
        if not (frame := normalize_download(raw, ticker, cutoff)).empty
    }
    if "SPY" not in prices or prices["SPY"].empty:
        raise RuntimeError("SPY download failed")
    signal_date = pd.Timestamp(prices["SPY"].index.max())
    live = build_live_features(prices, tickers, signal_date)
    if live.empty:
        raise RuntimeError("no eligible live rows")

    history = pd.read_parquet(args.dataset)
    history["exit_date"] = pd.to_datetime(history["exit_date"], errors="coerce")
    train = history.loc[
        history["label_percentile"].notna()
        & history["forward_return_20d"].notna()
        & history["exit_date"].notna()
        & (history["exit_date"] < signal_date)
    ].copy()
    ridge = RidgePercentileModel(RANKED_FEATURE_COLUMNS).fit(train)
    xgb = XGBPercentileModel(RANKED_FEATURE_COLUMNS).fit(train)
    live["ridge_score"] = ridge.predict(live)["ridge_percentile_score"]
    live["xgb_score"] = xgb.predict(live)["xgb_percentile_score"]
    live["xgb_rank"] = live["xgb_score"].rank(ascending=False, method="min").astype(int)
    live["ridge_rank"] = live["ridge_score"].rank(ascending=False, method="min").astype(int)
    live["momentum_12_1_rank"] = live["momentum_12_1"].rank(
        ascending=False, method="min"
    ).astype(int)
    live["xgb_percentile"] = live["xgb_score"].rank(pct=True)
    live["ridge_percentile"] = live["ridge_score"].rank(pct=True)
    live["momentum_12_1_percentile"] = live["momentum_12_1"].rank(pct=True)
    live["consensus_score"] = live[
        ["xgb_percentile", "ridge_percentile", "momentum_12_1_percentile"]
    ].mean(axis=1)
    live["consensus_rank"] = live["consensus_score"].rank(
        ascending=False, method="min"
    ).astype(int)

    columns = [
        "ticker",
        "signal_date",
        "consensus_rank",
        "xgb_rank",
        "ridge_rank",
        "momentum_12_1_rank",
        "xgb_score",
        "ridge_score",
        "momentum_12_1",
        "return_20d",
        "return_60d",
        "realized_vol_20d",
        "distance_52w_high",
    ]
    ranked = live.sort_values(["consensus_rank", "xgb_rank", "ticker"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranked.loc[:, columns].to_csv(args.output_dir / "live_watchlist_full.csv", index=False)
    top = ranked.head(args.top).loc[:, columns].copy()
    top.to_csv(args.output_dir / "live_watchlist_top.csv", index=False)
    metadata = pd.Series(
        {
            "generated_at_new_york": datetime.now(ZoneInfo("America/New_York")).isoformat(),
            "market_status": market_status,
            "signal_date": signal_date.date().isoformat(),
            "active_members": len(tickers),
            "downloaded_price_series": len(prices) - 1,
            "eligible_stocks": len(live),
            "coverage": len(live) / len(tickers),
            "training_rows": len(train),
            "training_last_realized_exit": train["exit_date"].max().date().isoformat(),
            "ranking_rule": "mean percentile of XGBoost, Ridge, and 12-1 momentum",
            "research_only": True,
        }
    )
    metadata.to_json(args.output_dir / "live_watchlist_metadata.json", indent=2)
    print(metadata.to_string())
    print("\nTOP WATCHLIST")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
