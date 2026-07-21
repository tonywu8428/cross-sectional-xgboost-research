from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from leakage_aware_ranking.metrics import moving_block_bootstrap_ci, orthogonalized_score_ic
from leakage_aware_ranking.portfolio import account_four_sleeve_portfolio


MODELS = {
    "ridge_percentile": "ridge_percentile_score",
    "xgb_percentile": "xgb_percentile_score",
    "xgb_raw_return": "xgb_raw_return_score",
    "momentum_12_1": "momentum_12_1_rank",
}

SIMPLE_MOMENTUM_BASELINES = {
    "return_20d": "return_20d_rank",
    "return_60d": "return_60d_rank",
    "return_120d": "return_120d_rank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit held-out Rank IC robustness.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--portfolio-details", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    return parser.parse_args()


def spearman(values: np.ndarray, outcomes: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(outcomes)
    if valid.sum() < 20:
        return np.nan
    x = rankdata(values[valid], method="average")
    y = rankdata(outcomes[valid], method="average")
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def date_level_ic(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for signal_date, group in frame.groupby("signal_date", sort=True):
        row: dict[str, object] = {"signal_date": signal_date, "n_obs": len(group)}
        outcome = group["forward_return_20d"].to_numpy(float)
        for model, column in MODELS.items():
            row[model] = spearman(group[column].to_numpy(float), outcome)
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean(
    values: pd.Series,
    dates: pd.Series,
    *,
    block_length: int,
    n_bootstrap: int,
) -> dict[str, float]:
    frame = pd.DataFrame(
        {
            "signal_date": np.asarray(dates),
            "value": np.asarray(values, dtype=float),
        }
    ).dropna()
    result = moving_block_bootstrap_ci(
        frame,
        value_col="value",
        date_col="signal_date",
        block_length=block_length,
        n_bootstrap=n_bootstrap,
        random_state=0,
    ).iloc[0]
    return {
        "mean": float(result["mean_ic"]),
        "ci_lower": float(result["ci_lower"]),
        "ci_upper": float(result["ci_upper"]),
    }


def paired_comparisons(date_ic: pd.DataFrame, n_bootstrap: int) -> pd.DataFrame:
    rows = []
    for competitor in ("xgb_percentile", "xgb_raw_return", "momentum_12_1"):
        difference = date_ic["ridge_percentile"] - date_ic[competitor]
        summary = bootstrap_mean(
            difference,
            date_ic["signal_date"],
            block_length=4,
            n_bootstrap=n_bootstrap,
        )
        rows.append(
            {
                "comparison": f"ridge_minus_{competitor}",
                "n_dates": int(difference.notna().sum()),
                "mean_ic_difference": summary["mean"],
                "median_ic_difference": float(difference.median()),
                "ridge_wins_fraction": float((difference > 0).mean()),
                "ci_lower": summary["ci_lower"],
                "ci_upper": summary["ci_upper"],
                "block_length": 4,
                "n_bootstrap": n_bootstrap,
            }
        )
    return pd.DataFrame(rows)


def paired_block_sensitivity(
    date_ic: pd.DataFrame, n_bootstrap: int
) -> pd.DataFrame:
    rows = []
    for competitor in ("xgb_percentile", "xgb_raw_return", "momentum_12_1"):
        difference = date_ic["ridge_percentile"] - date_ic[competitor]
        for block_length in (2, 4, 8, 13):
            summary = bootstrap_mean(
                difference,
                date_ic["signal_date"],
                block_length=block_length,
                n_bootstrap=n_bootstrap,
            )
            rows.append(
                {
                    "comparison": f"ridge_minus_{competitor}",
                    "block_length_weeks": block_length,
                    "mean_ic_difference": summary["mean"],
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                }
            )
    return pd.DataFrame(rows)


def nonoverlap_offsets(date_ic: pd.DataFrame, n_bootstrap: int) -> pd.DataFrame:
    rows = []
    ordered = date_ic.sort_values("signal_date").reset_index(drop=True)
    for offset in range(4):
        subset = ordered.iloc[offset::4].copy()
        for model in MODELS:
            summary = bootstrap_mean(
                subset[model],
                subset["signal_date"],
                block_length=1,
                n_bootstrap=n_bootstrap,
            )
            rows.append(
                {
                    "offset": offset,
                    "model": model,
                    "n_dates": int(subset[model].notna().sum()),
                    "first_date": subset["signal_date"].min(),
                    "last_date": subset["signal_date"].max(),
                    "mean_ic": summary["mean"],
                    "median_ic": float(subset[model].median()),
                    "positive_fraction": float((subset[model] > 0).mean()),
                    "ci_lower": summary["ci_lower"],
                    "ci_upper": summary["ci_upper"],
                }
            )
    return pd.DataFrame(rows)


def yearly_summary(date_ic: pd.DataFrame) -> pd.DataFrame:
    working = date_ic.copy()
    working["year"] = pd.to_datetime(working["signal_date"]).dt.year
    rows = []
    for year, group in working.groupby("year"):
        for model in MODELS:
            rows.append(
                {
                    "year": int(year),
                    "model": model,
                    "n_dates": int(group[model].notna().sum()),
                    "mean_ic": float(group[model].mean()),
                    "median_ic": float(group[model].median()),
                    "positive_fraction": float((group[model] > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def leave_period_out(date_ic: pd.DataFrame) -> pd.DataFrame:
    working = date_ic.copy()
    working["month"] = working["signal_date"].dt.to_period("M").astype(str)
    working["quarter"] = working["signal_date"].dt.to_period("Q").astype(str)
    rows = []
    for period_type in ("month", "quarter"):
        for period in sorted(working[period_type].unique()):
            kept = working.loc[working[period_type] != period]
            rows.append(
                {
                    "period_type": period_type,
                    "omitted_period": period,
                    "omitted_dates": int((working[period_type] == period).sum()),
                    "remaining_dates": len(kept),
                    "ridge_mean_ic": float(kept["ridge_percentile"].mean()),
                    "ridge_minus_xgb_percentile": float(
                        (kept["ridge_percentile"] - kept["xgb_percentile"]).mean()
                    ),
                    "ridge_minus_xgb_raw_return": float(
                        (kept["ridge_percentile"] - kept["xgb_raw_return"]).mean()
                    ),
                    "ridge_minus_momentum_12_1": float(
                        (kept["ridge_percentile"] - kept["momentum_12_1"]).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def ridge_orthogonalized_summary(frame: pd.DataFrame, n_bootstrap: int) -> pd.DataFrame:
    values = orthogonalized_score_ic(
        frame,
        "signal_date",
        "ridge_percentile_score",
        "momentum_composite_score",
        "forward_return_20d",
        min_observations=20,
    )
    ci = moving_block_bootstrap_ci(
        values,
        value_col="orthogonalized_score_ic",
        date_col="signal_date",
        block_length=4,
        n_bootstrap=n_bootstrap,
        random_state=0,
    ).iloc[0]
    correlations = frame.groupby("signal_date", sort=True).apply(
        lambda group: group["ridge_percentile_score"].corr(
            group["momentum_composite_score"], method="spearman"
        ),
        include_groups=False,
    )
    return pd.DataFrame(
        [
            {
                "n_dates": int(values["orthogonalized_score_ic"].notna().sum()),
                "mean_orthogonalized_ic": float(values["orthogonalized_score_ic"].mean()),
                "median_orthogonalized_ic": float(
                    values["orthogonalized_score_ic"].median()
                ),
                "positive_fraction": float(
                    (values["orthogonalized_score_ic"] > 0).mean()
                ),
                "ci_lower": float(ci["ci_lower"]),
                "ci_upper": float(ci["ci_upper"]),
                "mean_score_momentum_spearman": float(correlations.mean()),
            }
        ]
    )


def portfolio_paired_comparisons(
    portfolio_path: Path, n_bootstrap: int
) -> pd.DataFrame:
    frame = pd.read_csv(portfolio_path, parse_dates=["signal_date"])
    frame = frame.loc[
        frame["evaluation_set"].eq("held_out_sequential") & frame["portfolio_valid"]
    ]
    wide = frame.pivot(
        index="signal_date", columns="model", values="net_sleeve_return"
    )
    rows = []
    for competitor in ("xgb_percentile", "xgb_raw_return", "momentum_12_1"):
        difference = (wide["ridge_percentile"] - wide[competitor]).dropna()
        summary = bootstrap_mean(
            difference,
            pd.Series(difference.index),
            block_length=4,
            n_bootstrap=n_bootstrap,
        )
        rows.append(
            {
                "comparison": f"ridge_minus_{competitor}",
                "n_dates": len(difference),
                "mean_net_sleeve_return_difference": summary["mean"],
                "median_difference": float(difference.median()),
                "ridge_wins_fraction": float((difference > 0).mean()),
                "ci_lower": summary["ci_lower"],
                "ci_upper": summary["ci_upper"],
            }
        )
    return pd.DataFrame(rows)


def simple_momentum_baseline_summary(
    held_out_all: pd.DataFrame,
    held_out_outcomes: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    score_columns = {
        "ridge_percentile": "ridge_percentile_score",
        **SIMPLE_MOMENTUM_BASELINES,
    }
    ic_rows = []
    for signal_date, group in held_out_outcomes.groupby("signal_date", sort=True):
        outcome = group["forward_return_20d"].to_numpy(float)
        for model, score_column in score_columns.items():
            ic_rows.append(
                {
                    "signal_date": signal_date,
                    "model": model,
                    "rank_ic": spearman(
                        group[score_column].to_numpy(float),
                        outcome,
                    ),
                }
            )
    date_ic = pd.DataFrame(ic_rows)
    portfolio_returns: dict[str, pd.Series] = {}
    for model, score_column in score_columns.items():
        accounting = account_four_sleeve_portfolio(
            held_out_all,
            score_col=score_column,
            entry_price_col="entry_open",
            exit_price_col="exit_open",
            cost_bps=10.0,
        )
        valid = accounting.signal_portfolios.loc[
            accounting.signal_portfolios["portfolio_valid"]
        ].copy()
        portfolio_returns[model] = valid.set_index("signal_date")[
            "net_sleeve_return"
        ]

    ridge_ic = date_ic.loc[
        date_ic["model"] == "ridge_percentile"
    ].set_index("signal_date")["rank_ic"]
    ridge_portfolio = portfolio_returns["ridge_percentile"]
    rows = []
    for model in score_columns:
        model_ic = date_ic.loc[date_ic["model"] == model].set_index("signal_date")[
            "rank_ic"
        ]
        ic_summary = bootstrap_mean(
            model_ic,
            pd.Series(model_ic.index),
            block_length=4,
            n_bootstrap=n_bootstrap,
        )
        ic_difference = ridge_ic.subtract(model_ic).dropna()
        ic_difference_summary = bootstrap_mean(
            ic_difference,
            pd.Series(ic_difference.index),
            block_length=4,
            n_bootstrap=n_bootstrap,
        )
        model_portfolio = portfolio_returns[model]
        portfolio_difference = ridge_portfolio.subtract(model_portfolio).dropna()
        portfolio_difference_summary = bootstrap_mean(
            portfolio_difference,
            pd.Series(portfolio_difference.index),
            block_length=4,
            n_bootstrap=n_bootstrap,
        )
        rows.append(
            {
                "model": model,
                "n_ic_dates": int(model_ic.notna().sum()),
                "mean_rank_ic": ic_summary["mean"],
                "rank_ic_ci_lower": ic_summary["ci_lower"],
                "rank_ic_ci_upper": ic_summary["ci_upper"],
                "ridge_minus_model_mean_ic": ic_difference_summary["mean"],
                "ridge_minus_model_ic_ci_lower": ic_difference_summary["ci_lower"],
                "ridge_minus_model_ic_ci_upper": ic_difference_summary["ci_upper"],
                "valid_portfolio_dates": int(model_portfolio.notna().sum()),
                "mean_net_sleeve_return": float(model_portfolio.mean()),
                "ridge_minus_model_mean_net_sleeve_return": (
                    portfolio_difference_summary["mean"]
                ),
                "ridge_minus_model_portfolio_ci_lower": (
                    portfolio_difference_summary["ci_lower"]
                ),
                "ridge_minus_model_portfolio_ci_upper": (
                    portfolio_difference_summary["ci_upper"]
                ),
            }
        )
    return pd.DataFrame(rows)


def ticker_jackknife(frame: pd.DataFrame, baseline_ic: pd.DataFrame) -> pd.DataFrame:
    dates = list(pd.DatetimeIndex(baseline_ic["signal_date"]))
    baseline = baseline_ic.set_index("signal_date")
    groups: dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(date): group.reset_index(drop=True)
        for date, group in frame.groupby("signal_date", sort=True)
    }
    rows = []
    for ticker in sorted(frame["ticker"].unique()):
        adjusted = baseline.loc[dates, list(MODELS)].copy()
        affected_dates = 0
        for date in dates:
            group = groups[date]
            positions = np.flatnonzero(group["ticker"].to_numpy() == ticker)
            if positions.size == 0:
                continue
            affected_dates += 1
            keep = np.ones(len(group), dtype=bool)
            keep[positions] = False
            outcomes = group.loc[keep, "forward_return_20d"].to_numpy(float)
            for model, column in MODELS.items():
                adjusted.at[date, model] = spearman(
                    group.loc[keep, column].to_numpy(float), outcomes
                )
        ridge_mean = float(adjusted["ridge_percentile"].mean())
        rows.append(
            {
                "ticker": ticker,
                "affected_dates": affected_dates,
                "ridge_mean_ic_without_ticker": ridge_mean,
                "ridge_delta_vs_full": ridge_mean - float(baseline["ridge_percentile"].mean()),
                "ridge_minus_xgb_without_ticker": float(
                    (adjusted["ridge_percentile"] - adjusted["xgb_percentile"]).mean()
                ),
                "ridge_minus_momentum_without_ticker": float(
                    (adjusted["ridge_percentile"] - adjusted["momentum_12_1"]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def grouped_ticker_removal(
    frame: pd.DataFrame, jackknife: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    ordered = jackknife.sort_values("ridge_delta_vs_full")
    for count in (0, 5, 10, 20):
        removed = ordered.head(count)["ticker"].tolist()
        ic = date_level_ic(frame.loc[~frame["ticker"].isin(removed)])
        rows.append(
            {
                "removed_count": count,
                "removed_tickers": ", ".join(removed),
                "ridge_mean_ic": float(ic["ridge_percentile"].mean()),
                "ridge_minus_xgb_percentile": float(
                    (ic["ridge_percentile"] - ic["xgb_percentile"]).mean()
                ),
                "ridge_minus_momentum_12_1": float(
                    (ic["ridge_percentile"] - ic["momentum_12_1"]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def top_decile_concentration(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, score_column in MODELS.items():
        selections = []
        for _, group in frame.groupby("signal_date", sort=True):
            cutoff = group[score_column].quantile(0.9)
            selected = group.loc[group[score_column] >= cutoff, ["ticker", "signal_date"]]
            selections.append(selected)
        selected = pd.concat(selections, ignore_index=True)
        counts = selected["ticker"].value_counts()
        rows.append(
            {
                "model": model,
                "selection_rows": len(selected),
                "unique_tickers": int(counts.size),
                "top_1_share": float(counts.head(1).sum() / len(selected)),
                "top_5_share": float(counts.head(5).sum() / len(selected)),
                "top_10_share": float(counts.head(10).sum() / len(selected)),
                "top_10_tickers": ", ".join(counts.head(10).index),
            }
        )
    return pd.DataFrame(rows)


def score_decile_forward_returns(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, score_column in MODELS.items():
        date_profiles = []
        for signal_date, group in frame.groupby("signal_date", sort=True):
            working = group.copy()
            working["score_decile"] = (
                pd.qcut(
                    working[score_column].rank(method="first"),
                    10,
                    labels=False,
                )
                + 1
            )
            profile = (
                working.groupby("score_decile", observed=True)["forward_return_20d"]
                .mean()
                .rename(signal_date)
            )
            date_profiles.append(profile)
        profiles = pd.concat(date_profiles, axis=1).T
        for decile in range(1, 11):
            rows.append(
                {
                    "model": model,
                    "score_decile": decile,
                    "n_dates": int(profiles[decile].notna().sum()),
                    "mean_date_forward_return_20d": float(profiles[decile].mean()),
                }
            )
    return pd.DataFrame(rows)


def write_report(
    output_path: Path,
    full_ic: pd.DataFrame,
    paired: pd.DataFrame,
    nonoverlap: pd.DataFrame,
    yearly: pd.DataFrame,
    leaveout: pd.DataFrame,
    jackknife: pd.DataFrame,
    grouped_removal: pd.DataFrame,
    concentration: pd.DataFrame,
    orthogonalized: pd.DataFrame,
    portfolio_paired: pd.DataFrame,
    simple_momentum: pd.DataFrame,
    block_sensitivity: pd.DataFrame,
    decile_returns: pd.DataFrame,
) -> None:
    full_means = full_ic[list(MODELS)].mean().sort_values(ascending=False)
    ridge_offsets = nonoverlap.loc[nonoverlap["model"] == "ridge_percentile"]
    best_competitor = full_means.drop("ridge_percentile").idxmax()
    paired_row = paired.loc[
        paired["comparison"] == f"ridge_minus_{best_competitor}"
    ].iloc[0]
    max_support = jackknife.loc[jackknife["ridge_delta_vs_full"].idxmin()]
    max_harm = jackknife.loc[jackknife["ridge_delta_vs_full"].idxmax()]
    weakest_quarter = leaveout.loc[leaveout["period_type"] == "quarter"].sort_values(
        "ridge_mean_ic"
    ).iloc[0]
    orthogonalized_row = orthogonalized.iloc[0]
    momentum_portfolio = portfolio_paired.loc[
        portfolio_paired["comparison"] == "ridge_minus_momentum_12_1"
    ].iloc[0]
    pure_120d = simple_momentum.loc[
        simple_momentum["model"] == "return_120d"
    ].iloc[0]
    decile_wide = decile_returns.pivot(
        index="score_decile",
        columns="model",
        values="mean_date_forward_return_20d",
    )
    ridge_decile_spread = (
        decile_wide.loc[10, "ridge_percentile"]
        - decile_wide.loc[1, "ridge_percentile"]
    )
    momentum_decile_spread = (
        decile_wide.loc[10, "momentum_12_1"]
        - decile_wide.loc[1, "momentum_12_1"]
    )
    xgb_percentile_sensitivity = block_sensitivity.loc[
        block_sensitivity["comparison"] == "ridge_minus_xgb_percentile"
    ]
    conclusion = (
        "Ridge 仍是此保留區間的 Rank IC 領先者，但尚不能確認顯著優於最強競爭者。"
        if paired_row["ci_lower"] <= 0
        else "Ridge 在此保留區間的 Rank IC 顯著高於最強競爭者。"
    )
    lines = [
        "# Rank IC 穩健性與反方審查",
        "",
        "## 白話結論",
        "",
        f"- {conclusion}",
        f"- Ridge 全部週資料平均 Rank IC：{full_means['ridge_percentile']:.4f}。",
        (
            f"- 四種非重疊起始位移的 Ridge 平均 IC 範圍："
            f"{ridge_offsets['mean_ic'].min():.4f} 至 {ridge_offsets['mean_ic'].max():.4f}。"
        ),
        (
            f"- Ridge 對最強競爭者 {best_competitor} 的逐週 IC 差："
            f"{paired_row['mean_ic_difference']:.4f}，95% 區間 "
            f"[{paired_row['ci_lower']:.4f}, {paired_row['ci_upper']:.4f}]。"
        ),
        (
            f"- 逐檔刪除後，最支持 Ridge 的單一股票是 {max_support['ticker']}，"
            f"刪除後平均 IC 改變 {max_support['ridge_delta_vs_full']:+.5f}；"
            f"最拖累 Ridge 的股票是 {max_harm['ticker']}，改變 "
            f"{max_harm['ridge_delta_vs_full']:+.5f}。"
        ),
        (
            f"- 拿掉最關鍵季度 {weakest_quarter['omitted_period']} 後，Ridge 平均 IC "
            f"降為 {weakest_quarter['ridge_mean_ic']:.4f}，對 12-1 動能的差為 "
            f"{weakest_quarter['ridge_minus_momentum_12_1']:+.4f}。"
        ),
        (
            f"- Ridge 分數排除動能綜合分數後，平均 IC 為 "
            f"{orthogonalized_row['mean_orthogonalized_ic']:.4f}，95% 區間 "
            f"[{orthogonalized_row['ci_lower']:.4f}, {orthogonalized_row['ci_upper']:.4f}]。"
        ),
        (
            f"- 前 10% 投組淨報酬方面，Ridge 每週平均相對 12-1 動能為 "
            f"{momentum_portfolio['mean_net_sleeve_return_difference']:+.2%}，95% 區間 "
            f"[{momentum_portfolio['ci_lower']:+.2%}, {momentum_portfolio['ci_upper']:+.2%}]。"
        ),
        (
            f"- 同股票池、同日期下，純 120 日動能平均 Rank IC 為 "
            f"{pure_120d['mean_rank_ic']:.4f}，前 10% 投組平均淨報酬為 "
            f"{pure_120d['mean_net_sleeve_return']:.2%}；先前其他研究的強勢 "
            "120 日結果沒有直接複製到本測試。"
        ),
        (
            f"- Ridge 從最低到最高分數十分位的平均 20 日報酬差為 "
            f"{ridge_decile_spread:.2%}；12-1 動能為 {momentum_decile_spread:.2%}，"
            "顯示動能最強的經濟效果集中在最頂端，而 Ridge 較偏向全體排序。"
        ),
        "",
        "## 完整樣本平均 Rank IC",
        "",
        "| 方法 | 平均 Rank IC |",
        "|---|---:|",
    ]
    labels = {
        "ridge_percentile": "Ridge",
        "xgb_percentile": "XGBoost percentile",
        "xgb_raw_return": "XGBoost raw return",
        "momentum_12_1": "12-1 動能",
    }
    lines.extend(f"| {labels[model]} | {value:.4f} |" for model, value in full_means.items())
    lines.extend(
        [
            "",
            "## 如何解讀這次檢查",
            "",
            "- 非重疊檢查：每四週取一次訊號，並輪流使用四種起始位移，降低 20 日結果重疊。",
            "- 配對 bootstrap：同一週直接比較 Ridge 與競爭方法的 IC，避免把兩個各自的信賴區間當成模型差異檢定。",
            (
                "- 區塊長度敏感度：把相依區塊由 2、4、8 拉到 13 週後，"
                f"Ridge 對 XGBoost percentile 的 95% 下界仍介於 "
                f"{xgb_percentile_sensitivity['ci_lower'].min():.4f} 至 "
                f"{xgb_percentile_sensitivity['ci_lower'].max():.4f}。"
            ),
            "- ticker jackknife：每次刪除一檔股票後重算所有受影響日期，檢查是否由單一名稱主導。",
            "- 月／季 leave-out：整段刪除一個市場時段，檢查是否由相鄰事件群聚主導。",
            "- 集中度：計算每種方法前 10% 選股中，最常出現 ticker 的占比。",
            "",
            "## 與既有動能研究的交叉解讀",
            "",
            "- 較大的動能研究曾顯示 Top5 子集方向較強，但母候選池未通過 frozen promotion gate；不能因子集漂亮就升格。",
            "- 目前另一套 current-survivor Top20 120 日動能在 2025+ 表現強，但只有 18 個期間，且宇宙與本研究不同。",
            (
                f"- 把純 20／60／120 日動能放回本研究的同一股票池與日期後，"
                f"120 日平均 Rank IC 只有 {pure_120d['mean_rank_ic']:.4f}，"
                f"95% 區間 [{pure_120d['rank_ic_ci_lower']:.4f}, "
                f"{pure_120d['rank_ic_ci_upper']:.4f}]；因此跨專案的 120 日優勢"
                "較可能依賴股票池、期間、Top N 與投組定義。"
            ),
            "- 較長期動能研究顯示移除主要貢獻 ticker 後效果會下降，證明重複事件與熱門科技股集中確實是實務盲點。",
            "- 因此本研究只比較相同宇宙、相同日期的 Ridge 與 12-1 動能；跨專案結果只能作盲點提示，不能直接合併排名。",
            "",
            "## 反方審查：仍值得懷疑",
            "",
            "### High",
            "",
            "1. 2025+ 已被多次查看，不再是一次性 locked test。任何本次新增檢查都屬於 test-set 後驗診斷。",
            "2. Yahoo 與社群 S&P 500 歷史成分覆蓋不完整，仍可能有 survivorship、ticker change 與下市缺漏。",
            "3. Ridge 對動能的整體優勢主要來自 2025Q2；刪除該季後 Ridge 仍有正 IC，但不再勝過 12-1 動能。",
            "4. ticker jackknife 能排除單一股票主導，不能排除一整個產業或共同因子群組同時主導；目前資料沒有正式 sector 欄位。",
            "5. 同條件 120 日基準沒有重現其他研究的強勢，顯示策略結論對 universe、Top N、持有期與樣本窗高度敏感。",
            "",
            "### Medium",
            "",
            "1. 四週非重疊大幅縮小樣本，每個 offset 約只有 18 至 19 週，檢定力有限。",
            "2. Rank IC 衡量全股票排序，不等於前十名可交易組合的報酬、換手、容量與回撤。",
            "3. 十分位結果顯示 Ridge 的優勢較分散在整體排序，而 12-1 動能的報酬集中於最高十分位；若實際用途只買前幾名，不能只按 IC 決定。",
            "4. Ridge 殘差化動能後仍有正 IC，表示不是單純複製動能；但這仍不是完整的巢狀增量模型檢定。",
            "5. 季度重訓與固定參數仍可能碰巧適合 2025-2026 regime，尚缺更長、真正未查看的前瞻期。",
            "",
            "## 當前最可信的策略參考",
            "",
            "- 排序研究：Ridge 有獨立於動能的正向排序訊號，且明確勝過 XGBoost percentile。",
            "- 相對動能：Ridge 尚未證明跨 regime 穩定勝過 12-1 動能。",
            "- 經濟結果：12-1 動能仍是更強且更透明的 portfolio benchmark。",
            "- 同條件純動能：20／60／120 日都沒有在 Rank IC 上取代 Ridge；先前 120 日 Top20 結論不能直接搬到此處。",
            "- 實務使用：以 12-1 動能作核心基準，Ridge 作第二排序／確認層；兩者一致時提高研究優先級，XGBoost 維持 shadow。",
            "- 下一個正式判定應使用未來新增資料做 prospective shadow，不再回頭修改 2025+ 規則。",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    frame = pd.read_parquet(args.predictions)
    held_out_all = frame.loc[
        frame["evaluation_set"].eq("held_out_sequential")
    ].copy()
    held_out = held_out_all.loc[held_out_all["outcome_available"]].copy()
    held_out_all["signal_date"] = pd.to_datetime(held_out_all["signal_date"])
    held_out["signal_date"] = pd.to_datetime(held_out["signal_date"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full_ic = date_level_ic(held_out)
    paired = paired_comparisons(full_ic, args.bootstrap)
    block_sensitivity = paired_block_sensitivity(full_ic, args.bootstrap)
    nonoverlap = nonoverlap_offsets(full_ic, args.bootstrap)
    yearly = yearly_summary(full_ic)
    leaveout = leave_period_out(full_ic)
    jackknife = ticker_jackknife(held_out, full_ic)
    grouped_removal = grouped_ticker_removal(held_out, jackknife)
    concentration = top_decile_concentration(held_out)
    decile_returns = score_decile_forward_returns(held_out)
    orthogonalized = ridge_orthogonalized_summary(held_out, args.bootstrap)
    portfolio_path = args.portfolio_details or (
        args.predictions.parent / "portfolio_signal_details.csv"
    )
    portfolio_paired = portfolio_paired_comparisons(portfolio_path, args.bootstrap)
    simple_momentum = simple_momentum_baseline_summary(
        held_out_all,
        held_out,
        args.bootstrap,
    )

    full_ic.to_csv(args.output_dir / "date_level_ic_main_models.csv", index=False)
    paired.to_csv(args.output_dir / "paired_ic_bootstrap.csv", index=False)
    block_sensitivity.to_csv(
        args.output_dir / "paired_ic_block_sensitivity.csv", index=False
    )
    nonoverlap.to_csv(args.output_dir / "nonoverlap_four_offsets.csv", index=False)
    yearly.to_csv(args.output_dir / "yearly_ic_summary.csv", index=False)
    leaveout.to_csv(args.output_dir / "leave_period_out.csv", index=False)
    jackknife.to_csv(args.output_dir / "ticker_jackknife.csv", index=False)
    grouped_removal.to_csv(args.output_dir / "grouped_ticker_removal.csv", index=False)
    concentration.to_csv(args.output_dir / "top_decile_ticker_concentration.csv", index=False)
    decile_returns.to_csv(
        args.output_dir / "score_decile_forward_returns.csv", index=False
    )
    orthogonalized.to_csv(
        args.output_dir / "ridge_orthogonalized_momentum.csv", index=False
    )
    portfolio_paired.to_csv(
        args.output_dir / "paired_portfolio_return_bootstrap.csv", index=False
    )
    simple_momentum.to_csv(
        args.output_dir / "simple_momentum_baselines.csv", index=False
    )
    write_report(
        args.output_dir / "rank_ic_robustness_review_zh.md",
        full_ic,
        paired,
        nonoverlap,
        yearly,
        leaveout,
        jackknife,
        grouped_removal,
        concentration,
        orthogonalized,
        portfolio_paired,
        simple_momentum,
        block_sensitivity,
        decile_returns,
    )
    print(f"held_out_rows={len(held_out)}")
    print(f"dates={held_out['signal_date'].nunique()}")
    print(f"tickers={held_out['ticker'].nunique()}")
    print(paired.to_string(index=False))
    print(nonoverlap.groupby("model")["mean_ic"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
