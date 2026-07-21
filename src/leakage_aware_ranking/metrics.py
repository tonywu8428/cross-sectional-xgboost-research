"""Cross-sectional ranking metrics with date-level inference."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def date_level_spearman_ic(
    frame: pd.DataFrame,
    date_col: str,
    score_col: str,
    target_col: str,
    min_observations: int = 2,
) -> pd.DataFrame:
    """Compute Spearman Rank IC independently for every signal date."""

    if min_observations < 2:
        raise ValueError("min_observations must be at least two")
    _require_columns(frame, [date_col, score_col, target_col])
    rows: list[dict[str, object]] = []
    for date, group in frame.groupby(date_col, sort=True, observed=True):
        pairs = group[[score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        ic = np.nan
        if len(pairs) >= min_observations:
            ic = pairs[score_col].rank(method="average").corr(
                pairs[target_col].rank(method="average"), method="pearson"
            )
        rows.append({date_col: date, "n_obs": len(pairs), "rank_ic": float(ic)})
    return pd.DataFrame(rows, columns=[date_col, "n_obs", "rank_ic"])


def residualize_scores_within_date(
    frame: pd.DataFrame,
    date_col: str,
    score_col: str,
    momentum_col: str,
    output_col: str = "residualized_score",
) -> pd.DataFrame:
    """OLS-residualize model scores on an intercept and momentum within date."""

    _require_columns(frame, [date_col, score_col, momentum_col])
    result = frame.copy()
    result[output_col] = np.nan
    for _, group in result.groupby(date_col, sort=True, observed=True):
        values = group[[score_col, momentum_col]].replace([np.inf, -np.inf], np.nan)
        valid = values.notna().all(axis=1)
        if not valid.any():
            continue
        y = values.loc[valid, score_col].to_numpy(dtype=float)
        momentum = values.loc[valid, momentum_col].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(momentum)), momentum])
        fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        result.loc[values.index[valid], output_col] = y - fitted
    return result


def orthogonalized_score_ic(
    frame: pd.DataFrame,
    date_col: str,
    score_col: str,
    momentum_col: str,
    target_col: str,
    min_observations: int = 2,
) -> pd.DataFrame:
    """Rank IC of the model-score component orthogonal to momentum.

    The outcome is not residualized, so this is not a partial correlation or a
    direct estimate of incremental forecasting value.
    """

    residual_col = "__incremental_residual_score__"
    residualized = residualize_scores_within_date(
        frame, date_col, score_col, momentum_col, residual_col
    )
    result = date_level_spearman_ic(
        residualized, date_col, residual_col, target_col, min_observations
    )
    return result.rename(columns={"rank_ic": "orthogonalized_score_ic"})


def summarize_date_level_ic(
    date_ic: pd.DataFrame,
    value_col: str = "rank_ic",
) -> pd.DataFrame:
    """Return an unweighted time-series summary of valid date-level ICs."""

    _require_columns(date_ic, [value_col])
    values = pd.to_numeric(date_ic[value_col], errors="coerce").dropna()
    return pd.DataFrame(
        [
            {
                "n_dates": int(len(values)),
                "mean_ic": values.mean() if len(values) else np.nan,
                "median_ic": values.median() if len(values) else np.nan,
                "std_ic": values.std(ddof=1) if len(values) > 1 else np.nan,
                "positive_fraction": (values > 0).mean() if len(values) else np.nan,
            }
        ]
    )


def moving_block_bootstrap_ci(
    date_ic: pd.DataFrame,
    value_col: str = "rank_ic",
    date_col: str | None = None,
    block_length: int = 4,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    random_state: int = 0,
) -> pd.DataFrame:
    """Percentile CI for mean IC using overlapping moving blocks over dates."""

    _require_columns(date_ic, [value_col])
    if block_length < 1 or n_bootstrap < 1:
        raise ValueError("block_length and n_bootstrap must be positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")

    ordered = date_ic.sort_values(date_col) if date_col is not None else date_ic
    values = pd.to_numeric(ordered[value_col], errors="coerce").dropna().to_numpy(float)
    if values.size == 0:
        raise ValueError("date_ic contains no finite IC values")

    length = min(block_length, len(values))
    starts = np.arange(len(values) - length + 1)
    blocks_needed = int(np.ceil(len(values) / length))
    rng = np.random.default_rng(random_state)
    bootstrap_means = np.empty(n_bootstrap, dtype=float)
    for draw in range(n_bootstrap):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        sample = np.concatenate([values[start : start + length] for start in chosen])
        bootstrap_means[draw] = sample[: len(values)].mean()

    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return pd.DataFrame(
        [
            {
                "n_dates": len(values),
                "mean_ic": values.mean(),
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence_level": confidence_level,
                "block_length": length,
                "n_bootstrap": n_bootstrap,
                "random_state": random_state,
            }
        ]
    )
