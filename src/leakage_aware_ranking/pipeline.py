from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import RANKED_FEATURE_COLUMNS, ResearchConfig
from .data import load_membership_intervals, load_ohlcv_cache, select_weekly_signal_dates
from .dataset import add_forward_outcomes, add_within_date_labels, build_signal_eligibility
from .features import percentile_rank_features
from .metrics import (
    date_level_spearman_ic,
    orthogonalized_score_ic,
    moving_block_bootstrap_ci,
    summarize_date_level_ic,
)
from .models import RidgePercentileModel, XGBPercentileModel, XGBRawReturnModel
from .notebook import write_research_notebook
from .portfolio import account_four_sleeve_portfolio
from .report import write_html_report


MODEL_SCORE_COLUMNS = {
    "momentum_6_1": "momentum_6_1_rank",
    "momentum_12_1": "momentum_12_1_rank",
    "momentum_composite": "momentum_composite_score",
    "ridge_percentile": "ridge_percentile_score",
    "xgb_percentile": "xgb_percentile_score",
    "xgb_raw_return": "xgb_raw_return_score",
}


def public_config_payload(config: ResearchConfig) -> dict[str, str]:
    """Serialize run settings without leaking machine-specific absolute paths."""

    payload = {key: str(value) for key, value in asdict(config).items()}
    payload["membership_path"] = Path(config.membership_path).name
    payload["ohlcv_cache_dir"] = "<local-ohlcv-cache>"
    return payload


def run_research(config: ResearchConfig, output_dir: Path) -> dict[str, Path]:
    """Run the frozen v1 workflow and persist auditable artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    intervals = load_membership_intervals(config.membership_path)
    prices = load_ohlcv_cache(config.ohlcv_cache_dir)
    if config.spy_ticker not in prices:
        raise ValueError(f"{config.spy_ticker} is missing from the OHLCV cache")

    signal_dates = select_weekly_signal_dates(prices[config.spy_ticker])
    signal_dates = signal_dates[signal_dates >= pd.Timestamp(config.minimum_signal_date)]
    eligibility = build_signal_eligibility(
        intervals,
        prices,
        prices[config.spy_ticker],
        signal_dates,
        minimum_history_sessions=config.minimum_history_sessions,
    )
    audited = add_within_date_labels(add_forward_outcomes(eligibility, prices))
    eligible = audited.loc[audited["eligible"]].reset_index(drop=True)
    dataset = percentile_rank_features(eligible) if not eligible.empty else eligible
    exclusions = build_exclusion_report(audited)
    coverage = build_coverage_report(dataset, intervals, signal_dates, config)
    passing_dates = pd.DatetimeIndex(
        coverage.loc[coverage["eligibility_gate_passed"], "signal_date"]
    )
    modeling = dataset.loc[dataset["signal_date"].isin(passing_dates)].copy()
    modeling["momentum_composite_score"] = modeling[
        [
            "return_20d_rank",
            "return_60d_rank",
            "return_120d_rank",
            "momentum_6_1_rank",
            "momentum_12_1_rank",
        ]
    ].mean(axis=1)
    modeling = add_spy_forward_return(modeling, prices[config.spy_ticker])
    predictions = generate_quarterly_predictions(modeling)
    model_metrics, date_ic = evaluate_signals(predictions)
    portfolio_metrics, portfolio_details = evaluate_portfolios(predictions)
    combined_metrics = model_metrics.merge(
        portfolio_metrics, on=["model", "evaluation_set"], how="outer"
    )
    summary = build_summary(config, coverage, predictions, combined_metrics)

    artifacts = {
        "dataset": output_dir / "dataset.parquet",
        "predictions": output_dir / "predictions.parquet",
        "coverage": output_dir / "coverage.csv",
        "exclusions": output_dir / "exclusions.csv",
        "model_metrics": output_dir / "model_metrics.csv",
        "date_ic": output_dir / "date_level_ic.csv",
        "portfolio_details": output_dir / "portfolio_signal_details.csv",
        "summary": output_dir / "summary.json",
        "input_manifest": output_dir / "input_manifest.json",
        "report": output_dir / "research_report.html",
        "notebook": output_dir.parent.parent / "notebooks" / "research_walkthrough.ipynb",
    }
    dataset.to_parquet(artifacts["dataset"], index=False)
    predictions.to_parquet(artifacts["predictions"], index=False)
    coverage.to_csv(artifacts["coverage"], index=False)
    exclusions.to_csv(artifacts["exclusions"], index=False)
    combined_metrics.to_csv(artifacts["model_metrics"], index=False)
    date_ic.to_csv(artifacts["date_ic"], index=False)
    portfolio_details.to_csv(artifacts["portfolio_details"], index=False)
    artifacts["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    artifacts["input_manifest"].write_text(
        json.dumps(build_input_manifest(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_html_report(
        artifacts["report"],
        summary=summary,
        model_metrics=_format_metrics_for_report(combined_metrics),
        coverage=coverage.tail(12),
        limitations=[
            "Community-maintained S&P 500 membership is not an official licensed point-in-time feed.",
            "Yahoo coverage is incomplete for delisted, acquired, and historical ticker spells.",
            "The 2021+ period contains limited independent market regimes; risk metrics are descriptive.",
            "Selected portfolios with missing scheduled exits are invalidated rather than silently dropped.",
        ],
    )
    write_research_notebook(artifacts["notebook"])
    return artifacts


def build_coverage_report(
    dataset: pd.DataFrame,
    intervals: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    config: ResearchConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for signal_date in signal_dates:
        active = (
            (intervals["start_date"] <= signal_date)
            & (intervals["end_date"].isna() | (signal_date < intervals["end_date"]))
        )
        active_count = int(intervals.loc[active, "ticker"].nunique())
        group = dataset.loc[dataset["signal_date"] == signal_date]
        eligible_count = int(group["ticker"].nunique())
        outcome_count = int(group.loc[group["outcome_available"], "ticker"].nunique())
        eligibility_coverage = eligible_count / active_count if active_count else np.nan
        outcome_coverage = outcome_count / eligible_count if eligible_count else np.nan
        rows.append(
            {
                "signal_date": signal_date,
                "active_members": active_count,
                "eligible_members": eligible_count,
                "outcomes_available": outcome_count,
                "eligibility_coverage": eligibility_coverage,
                "outcome_coverage": outcome_coverage,
                "eligibility_gate_passed": bool(
                    eligibility_coverage >= config.minimum_eligibility_coverage
                ),
                "outcome_audit_passed": bool(
                    outcome_coverage >= config.minimum_outcome_coverage
                ),
            }
        )
    return pd.DataFrame(rows)


def build_exclusion_report(audited: pd.DataFrame) -> pd.DataFrame:
    signal_exclusions = (
        audited.loc[~audited["eligible"]]
        .groupby(["signal_date", "exclusion_reason"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    outcome_exclusions = (
        audited.loc[audited["eligible"] & ~audited["outcome_available"]]
        .groupby(["signal_date", "outcome_exclusion_reason"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .rename(columns={"outcome_exclusion_reason": "exclusion_reason"})
    )
    signal_exclusions["stage"] = "eligibility"
    outcome_exclusions["stage"] = "outcome"
    return pd.concat([signal_exclusions, outcome_exclusions], ignore_index=True).sort_values(
        ["signal_date", "stage", "exclusion_reason"], ignore_index=True
    )


def generate_quarterly_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit fixed models at each quarter boundary using only realized prior labels."""
    required = [
        "signal_date",
        "exit_date",
        "label_percentile",
        "forward_return_20d",
        *RANKED_FEATURE_COLUMNS,
    ]
    _require_columns(frame, required)
    result = frame.copy()
    result["signal_date"] = pd.to_datetime(result["signal_date"])
    result["exit_date"] = pd.to_datetime(result["exit_date"])
    result["evaluation_set"] = np.select(
        [
            result["signal_date"].dt.year == 2024,
            result["signal_date"].dt.year >= 2025,
        ],
        ["development", "held_out_sequential"],
        default="training",
    )
    result["prediction_train_cutoff"] = pd.NaT
    for score_col in (
        "ridge_percentile_score",
        "xgb_percentile_score",
        "xgb_raw_return_score",
    ):
        result[score_col] = np.nan

    evaluation = result.loc[result["signal_date"] >= pd.Timestamp("2024-01-01")]
    quarters = evaluation["signal_date"].dt.to_period("Q").drop_duplicates().sort_values()
    for quarter in quarters:
        quarter_start = quarter.start_time.normalize()
        quarter_end = quarter.end_time.normalize()
        train = result.loc[
            result["label_percentile"].notna()
            & result["forward_return_20d"].notna()
            & result["exit_date"].notna()
            & (result["exit_date"] < quarter_start)
        ]
        evaluate_mask = result["signal_date"].between(quarter_start, quarter_end)
        evaluate = result.loc[evaluate_mask]
        if train.empty or evaluate.empty:
            continue
        models = [
            RidgePercentileModel(RANKED_FEATURE_COLUMNS),
            XGBPercentileModel(RANKED_FEATURE_COLUMNS),
            XGBRawReturnModel(RANKED_FEATURE_COLUMNS),
        ]
        for model in models:
            model.fit(train)
            prediction = model.predict(evaluate)
            result.loc[evaluate.index, prediction.columns[0]] = prediction.iloc[:, 0]
        result.loc[evaluate.index, "prediction_train_cutoff"] = train["exit_date"].max()
    return result


def add_spy_forward_return(frame: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["spy_forward_return_20d"] = np.nan
    for index, row in result.iterrows():
        entry_date = row["entry_date"]
        exit_date = row["exit_date"]
        if entry_date in spy.index and exit_date in spy.index:
            entry = spy.at[entry_date, "open"]
            exit_price = spy.at[exit_date, "open"]
            if pd.notna(entry) and pd.notna(exit_price) and entry > 0 and exit_price > 0:
                result.at[index, "spy_forward_return_20d"] = exit_price / entry - 1.0
    return result


def evaluate_signals(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    evaluation = predictions.loc[
        predictions["evaluation_set"].isin(["development", "held_out_sequential"])
        & predictions["outcome_available"]
    ].copy()
    metric_rows: list[dict[str, Any]] = []
    date_frames: list[pd.DataFrame] = []
    for evaluation_set in ("development", "held_out_sequential"):
        subset = evaluation.loc[evaluation["evaluation_set"] == evaluation_set]
        for model, score_col in MODEL_SCORE_COLUMNS.items():
            ic = date_level_spearman_ic(
                subset, "signal_date", score_col, "forward_return_20d", min_observations=20
            )
            ic["model"] = model
            ic["evaluation_set"] = evaluation_set
            date_frames.append(ic)
            summary = summarize_date_level_ic(ic).iloc[0].to_dict()
            finite_ic = ic.loc[ic["rank_ic"].notna()]
            if finite_ic.empty:
                ci = {"ci_lower": np.nan, "ci_upper": np.nan}
            else:
                ci = moving_block_bootstrap_ci(
                    finite_ic,
                    date_col="signal_date",
                    block_length=4,
                    n_bootstrap=1_000,
                    random_state=0,
                ).iloc[0].to_dict()
            row = {"model": model, "evaluation_set": evaluation_set, **summary, **ci}
            if model == "xgb_percentile":
                orthogonalized = orthogonalized_score_ic(
                    subset,
                    "signal_date",
                    score_col,
                    "momentum_composite_score",
                    "forward_return_20d",
                    min_observations=20,
                )
                row["mean_orthogonalized_score_ic"] = orthogonalized[
                    "orthogonalized_score_ic"
                ].mean()
                finite_orthogonalized = orthogonalized.loc[
                    orthogonalized["orthogonalized_score_ic"].notna()
                ]
                if finite_orthogonalized.empty:
                    row["orthogonalized_ci_lower"] = np.nan
                    row["orthogonalized_ci_upper"] = np.nan
                else:
                    orthogonalized_ci = moving_block_bootstrap_ci(
                        finite_orthogonalized,
                        value_col="orthogonalized_score_ic",
                        date_col="signal_date",
                        block_length=4,
                        n_bootstrap=1_000,
                        random_state=0,
                    ).iloc[0]
                    row["orthogonalized_ci_lower"] = orthogonalized_ci["ci_lower"]
                    row["orthogonalized_ci_upper"] = orthogonalized_ci["ci_upper"]
                row["score_momentum_correlation"] = _mean_date_correlation(
                    subset, score_col, "momentum_composite_score"
                )
                overlap, return_gap = _top_decile_comparison(
                    subset, score_col, "momentum_composite_score"
                )
                row["top_decile_overlap_vs_momentum"] = overlap
                row["xgb_only_minus_momentum_only_return"] = return_gap
            else:
                row["mean_orthogonalized_score_ic"] = np.nan
                row["orthogonalized_ci_lower"] = np.nan
                row["orthogonalized_ci_upper"] = np.nan
                row["score_momentum_correlation"] = np.nan
                row["top_decile_overlap_vs_momentum"] = np.nan
                row["xgb_only_minus_momentum_only_return"] = np.nan
            metric_rows.append(row)
    return pd.DataFrame(metric_rows), pd.concat(date_frames, ignore_index=True)


def evaluate_portfolios(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    evaluation = predictions.loc[
        predictions["evaluation_set"].isin(["development", "held_out_sequential"])
    ].copy()
    metric_rows: list[dict[str, Any]] = []
    detail_frames: list[pd.DataFrame] = []
    for evaluation_set in ("development", "held_out_sequential"):
        subset = evaluation.loc[evaluation["evaluation_set"] == evaluation_set]
        for model, score_col in MODEL_SCORE_COLUMNS.items():
            accounting = account_four_sleeve_portfolio(
                subset,
                score_col=score_col,
                entry_price_col="entry_open",
                exit_price_col="exit_open",
                cost_bps=10.0,
            )
            details = accounting.signal_portfolios.copy()
            details["model"] = model
            details["evaluation_set"] = evaluation_set
            detail_frames.append(details)
            valid = details.loc[details["portfolio_valid"]]
            returns = valid["net_total_capital_pnl"].dropna()
            metric_rows.append(
                {
                    "model": model,
                    "evaluation_set": evaluation_set,
                    "valid_signal_portfolios": int(len(valid)),
                    "invalid_signal_portfolios": int((~details["portfolio_valid"]).sum()),
                    "mean_total_capital_pnl": returns.mean() if len(returns) else np.nan,
                    "cumulative_fixed_notional_pnl": returns.sum() if len(returns) else np.nan,
                }
            )
        for model, return_col in (
            ("eligible_universe_ew", "forward_return_20d"),
            ("spy", "spy_forward_return_20d"),
        ):
            reference = _account_reference(subset, return_col, cost_bps=10.0)
            reference["model"] = model
            reference["evaluation_set"] = evaluation_set
            detail_frames.append(reference)
            returns = reference["net_total_capital_pnl"].dropna()
            metric_rows.append(
                {
                    "model": model,
                    "evaluation_set": evaluation_set,
                    "valid_signal_portfolios": int(reference["portfolio_valid"].sum()),
                    "invalid_signal_portfolios": int((~reference["portfolio_valid"]).sum()),
                    "mean_total_capital_pnl": returns.mean() if len(returns) else np.nan,
                    "cumulative_fixed_notional_pnl": returns.sum() if len(returns) else np.nan,
                }
            )
    return pd.DataFrame(metric_rows), pd.concat(detail_frames, ignore_index=True)


def build_summary(
    config: ResearchConfig,
    coverage: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
) -> dict[str, Any]:
    test = metrics.loc[metrics["evaluation_set"] == "held_out_sequential"]
    xgb = test.loc[test["model"] == "xgb_percentile"]
    raw_xgb = test.loc[test["model"] == "xgb_raw_return"]
    ridge = test.loc[test["model"] == "ridge_percentile"]
    momentum = test.loc[test["model"] == "momentum_composite"]
    momentum_12_1 = test.loc[test["model"] == "momentum_12_1"]
    conclusion = "Locked-test evidence is not available."
    if not xgb.empty and not momentum.empty:
        xgb_ic = xgb.iloc[0]["mean_ic"]
        momentum_ic = momentum.iloc[0]["mean_ic"]
        orthogonalized = xgb.iloc[0]["mean_orthogonalized_score_ic"]
        xgb_ci = (xgb.iloc[0]["ci_lower"], xgb.iloc[0]["ci_upper"])
        if pd.notna(xgb_ic) and pd.notna(momentum_ic):
            ridge_ic = ridge.iloc[0]["mean_ic"] if not ridge.empty else np.nan
            raw_ic = raw_xgb.iloc[0]["mean_ic"] if not raw_xgb.empty else np.nan
            xgb_portfolio = xgb.iloc[0]["cumulative_fixed_notional_pnl"]
            momentum_portfolio = (
                momentum_12_1.iloc[0]["cumulative_fixed_notional_pnl"]
                if not momentum_12_1.empty
                else np.nan
            )
            conclusion = (
                f"XGBoost percentile regression has positive held-out mean Rank IC ({xgb_ic:.4f}) "
                f"and orthogonalized-score IC versus momentum ({orthogonalized:.4f}), but its Rank IC interval "
                f"[{xgb_ci[0]:.4f}, {xgb_ci[1]:.4f}] crosses zero. Ridge ranks better ({ridge_ic:.4f}), "
                f"the raw-return XGBoost ablation is similar ({raw_ic:.4f}), and the 12-1 momentum "
                f"fixed-notional cohort P&L exceeds XGBoost ({momentum_portfolio:.2%} vs {xgb_portfolio:.2%}). "
                "V1 therefore does not establish XGBoost superiority; it identifies a weak, distinct, "
                "uncertain signal worth diagnosing rather than promoting as live Alpha."
            )
    return {
        "research_scope": "coverage-restricted historical methodology study",
        "primary_model": "XGBoost percentile regression",
        "signal_dates": int(coverage["signal_date"].nunique()),
        "passing_signal_dates": int(coverage["eligibility_gate_passed"].sum()),
        "median_eligible": int(coverage["eligible_members"].median()) if len(coverage) else 0,
        "headline_cost": "10 bps / side",
        "conclusion": conclusion,
        "membership_sha256": _sha256_file(config.membership_path),
        "config": public_config_payload(config),
        "prediction_rows": int(len(predictions)),
    }


def _mean_date_correlation(frame: pd.DataFrame, left: str, right: str) -> float:
    values = []
    for _, group in frame.groupby("signal_date", sort=True):
        value = group[left].corr(group[right], method="spearman")
        if pd.notna(value):
            values.append(value)
    return float(np.mean(values)) if values else np.nan


def _top_decile_comparison(
    frame: pd.DataFrame,
    model_score: str,
    momentum_score: str,
) -> tuple[float, float]:
    overlaps: list[float] = []
    return_gaps: list[float] = []
    for _, group in frame.groupby("signal_date", sort=True):
        valid = group.dropna(subset=[model_score, momentum_score, "forward_return_20d"])
        if valid.empty:
            continue
        count = max(1, int(np.ceil(len(valid) * 0.10)))
        model_top = set(valid.nlargest(count, model_score)["ticker"])
        momentum_top = set(valid.nlargest(count, momentum_score)["ticker"])
        overlaps.append(len(model_top & momentum_top) / count)
        model_only = valid.loc[valid["ticker"].isin(model_top - momentum_top)]
        momentum_only = valid.loc[valid["ticker"].isin(momentum_top - model_top)]
        if not model_only.empty and not momentum_only.empty:
            return_gaps.append(
                model_only["forward_return_20d"].mean()
                - momentum_only["forward_return_20d"].mean()
            )
    return (
        float(np.mean(overlaps)) if overlaps else np.nan,
        float(np.mean(return_gaps)) if return_gaps else np.nan,
    )


def _account_reference(
    frame: pd.DataFrame,
    return_col: str,
    *,
    cost_bps: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rate = cost_bps / 10_000.0
    for signal_date, group in frame.groupby("signal_date", sort=True):
        returns = pd.to_numeric(group[return_col], errors="coerce")
        finite = returns[np.isfinite(returns)]
        valid = len(finite) > 0
        gross = finite.mean() if valid else np.nan
        net_total = (
            0.25 * gross - 0.25 * rate - 0.25 * (1.0 + gross) * rate
            if valid
            else np.nan
        )
        rows.append(
            {
                "signal_date": signal_date,
                "sleeve_id": len(rows) % 4,
                "n_lots": int(len(finite)),
                "portfolio_valid": valid,
                "gross_sleeve_return": gross,
                "net_sleeve_return": net_total / 0.25 if valid else np.nan,
                "gross_total_capital_pnl": 0.25 * gross if valid else np.nan,
                "net_total_capital_pnl": net_total,
                "entry_cost": 0.25 * rate if valid else np.nan,
                "exit_cost": 0.25 * (1.0 + gross) * rate if valid else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_input_manifest(config: ResearchConfig) -> dict[str, Any]:
    """Bind a run to exact local inputs, configuration, source, and libraries."""
    price_files = sorted(Path(config.ohlcv_cache_dir).rglob("*.parquet"))
    config_payload = public_config_payload(config)
    source_root = Path(__file__).parent
    source_files = sorted(source_root.glob("*.py"))
    source_digest = sha256()
    for path in source_files:
        source_digest.update(path.name.encode("utf-8"))
        source_digest.update(path.read_bytes())
    config_digest = sha256(
        json.dumps(config_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    packages = {}
    for package in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "xgboost"):
        packages[package] = version(package)
    return {
        "membership": {
            "path": Path(config.membership_path).name,
            "sha256": _sha256_file(config.membership_path),
        },
        "price_cache": {
            "root": "<local-ohlcv-cache>",
            "file_count": len(price_files),
            "files": [
                {
                    "path": str(path.relative_to(config.ohlcv_cache_dir)),
                    "sha256": _sha256_file(path),
                }
                for path in price_files
            ],
        },
        "config": config_payload,
        "config_sha256": config_digest,
        "source_sha256": source_digest.hexdigest(),
        "packages": packages,
    }


def _format_metrics_for_report(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "model",
        "evaluation_set",
        "n_dates",
        "mean_ic",
        "ci_lower",
        "ci_upper",
        "mean_orthogonalized_score_ic",
        "orthogonalized_ci_lower",
        "orthogonalized_ci_upper",
        "top_decile_overlap_vs_momentum",
        "xgb_only_minus_momentum_only_return",
        "cumulative_fixed_notional_pnl",
        "invalid_signal_portfolios",
    ]
    result = frame.loc[:, columns].copy()
    for column in (
        "mean_ic",
        "ci_lower",
        "ci_upper",
        "mean_orthogonalized_score_ic",
        "orthogonalized_ci_lower",
        "orthogonalized_ci_upper",
        "top_decile_overlap_vs_momentum",
        "xgb_only_minus_momentum_only_return",
        "cumulative_fixed_notional_pnl",
    ):
        result[column] = result[column].map(
            lambda value: "n/a" if pd.isna(value) else f"{value:.4f}"
        )
    return result
