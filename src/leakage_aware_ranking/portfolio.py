"""Transparent four-sleeve top-decile lot accounting."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Sequence

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


@dataclass(frozen=True)
class PortfolioAccountingResult:
    """DataFrame outputs kept separate for traceability and reporting."""

    lots: pd.DataFrame
    signal_portfolios: pd.DataFrame
    exclusions: pd.DataFrame


def select_top_decile(
    frame: pd.DataFrame,
    signal_date_col: str,
    ticker_col: str,
    score_col: str,
    top_fraction: float = 0.10,
) -> pd.DataFrame:
    """Select exactly ceil(N * fraction) names per date with stable tie-breaking."""

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    _require_columns(frame, [signal_date_col, ticker_col, score_col])
    eligible = frame.loc[np.isfinite(pd.to_numeric(frame[score_col], errors="coerce"))].copy()
    selected: list[pd.DataFrame] = []
    for _, group in eligible.groupby(signal_date_col, sort=True, observed=True):
        count = max(1, ceil(len(group) * top_fraction))
        ranked = group.sort_values(
            [score_col, ticker_col], ascending=[False, True], kind="mergesort"
        ).head(count)
        ranked = ranked.copy()
        ranked["selection_rank"] = np.arange(1, len(ranked) + 1)
        ranked["eligible_count"] = len(group)
        selected.append(ranked)
    if not selected:
        return eligible.assign(
            selection_rank=pd.Series(dtype="int64"),
            eligible_count=pd.Series(dtype="int64"),
        )
    return pd.concat(selected).sort_index(kind="stable")


def account_four_sleeve_portfolio(
    frame: pd.DataFrame,
    signal_date_col: str = "signal_date",
    entry_date_col: str = "entry_date",
    exit_date_col: str = "exit_date",
    ticker_col: str = "ticker",
    score_col: str = "score",
    entry_price_col: str = "entry_price",
    exit_price_col: str = "exit_price",
    forward_return_col: str | None = None,
    cost_bps: float = 10.0,
    top_fraction: float = 0.10,
    sleeve_weight: float = 0.25,
    sleeve_count: int = 4,
) -> PortfolioAccountingResult:
    """Create independent lots and charge costs on entry and exit notionals.

    A missing exit in any selected lot invalidates that whole signal portfolio,
    which is reported in ``exclusions`` and omitted from primary performance.
    """

    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    if sleeve_count != 4 or not np.isclose(sleeve_weight, 0.25):
        raise ValueError("the frozen v1 contract requires four 25% sleeves")

    required = [signal_date_col, entry_date_col, exit_date_col, ticker_col, score_col]
    if forward_return_col is None:
        required.extend([entry_price_col, exit_price_col])
    else:
        required.append(forward_return_col)
    _require_columns(frame, required)

    candidates = frame.copy()
    if forward_return_col is None:
        entry = pd.to_numeric(candidates[entry_price_col], errors="coerce")
        candidates = candidates.loc[np.isfinite(entry) & (entry > 0)].copy()
    selected = select_top_decile(
        candidates, signal_date_col, ticker_col, score_col, top_fraction
    )

    signal_dates = pd.Index(selected[signal_date_col].drop_duplicates().sort_values())
    sleeve_by_date = {date: index % sleeve_count for index, date in enumerate(signal_dates)}
    selected["sleeve_id"] = selected[signal_date_col].map(sleeve_by_date).astype("Int64")
    counts = selected.groupby(signal_date_col, observed=True)[ticker_col].transform("size")
    selected["capital_weight"] = sleeve_weight / counts

    if forward_return_col is None:
        entry = pd.to_numeric(selected[entry_price_col], errors="coerce")
        exit_price = pd.to_numeric(selected[exit_price_col], errors="coerce")
        selected["gross_return"] = exit_price / entry - 1.0
        missing_exit = ~np.isfinite(exit_price) | (exit_price <= 0)
    else:
        selected["gross_return"] = pd.to_numeric(
            selected[forward_return_col], errors="coerce"
        )
        missing_exit = ~np.isfinite(selected["gross_return"])

    invalid_dates = set(selected.loc[missing_exit, signal_date_col])
    selected["portfolio_valid"] = ~selected[signal_date_col].isin(invalid_dates)
    rate = cost_bps / 10_000.0
    selected["entry_cost"] = selected["capital_weight"] * rate
    selected["exit_notional"] = selected["capital_weight"] * (
        1.0 + selected["gross_return"]
    )
    selected["exit_cost"] = selected["exit_notional"] * rate
    selected["gross_pnl"] = selected["capital_weight"] * selected["gross_return"]
    selected["net_pnl"] = (
        selected["gross_pnl"] - selected["entry_cost"] - selected["exit_cost"]
    )
    selected.loc[~selected["portfolio_valid"], ["exit_cost", "gross_pnl", "net_pnl"]] = np.nan

    summary_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    for signal_date, group in selected.groupby(signal_date_col, sort=True, observed=True):
        valid = bool(group["portfolio_valid"].all())
        summary_rows.append(
            {
                signal_date_col: signal_date,
                "sleeve_id": int(group["sleeve_id"].iloc[0]),
                "n_lots": len(group),
                "portfolio_valid": valid,
                "gross_sleeve_return": group["gross_pnl"].sum(min_count=len(group))
                / sleeve_weight,
                "net_sleeve_return": group["net_pnl"].sum(min_count=len(group))
                / sleeve_weight,
                "gross_total_capital_pnl": group["gross_pnl"].sum(min_count=len(group)),
                "net_total_capital_pnl": group["net_pnl"].sum(min_count=len(group)),
                "entry_cost": group["entry_cost"].sum(),
                "exit_cost": group["exit_cost"].sum(min_count=len(group)),
            }
        )
        if not valid:
            affected = group.loc[missing_exit.reindex(group.index, fill_value=False), ticker_col]
            exclusion_rows.append(
                {
                    signal_date_col: signal_date,
                    "reason": "selected_lot_missing_exit",
                    "affected_tickers": ",".join(sorted(affected.astype(str))),
                    "affected_count": len(affected),
                }
            )

    signal_portfolios = pd.DataFrame(summary_rows)
    exclusions = pd.DataFrame(
        exclusion_rows,
        columns=[signal_date_col, "reason", "affected_tickers", "affected_count"],
    )
    return PortfolioAccountingResult(
        lots=selected.sort_values(
            [signal_date_col, "selection_rank"], kind="stable"
        ).reset_index(drop=True),
        signal_portfolios=signal_portfolios,
        exclusions=exclusions,
    )
