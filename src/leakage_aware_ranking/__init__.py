"""Leakage-aware cross-sectional equity research utilities."""

from .config import FEATURE_COLUMNS, ResearchConfig
from .data import (
    active_members,
    load_membership_intervals,
    load_ohlcv_cache,
    load_ticker_ohlcv,
    select_weekly_signal_dates,
)
from .dataset import (
    add_forward_outcomes,
    add_within_date_labels,
    build_research_dataset,
    build_signal_eligibility,
    map_execution_dates,
)
from .features import compute_price_volume_features, percentile_rank_features

__all__ = [
    "FEATURE_COLUMNS",
    "ResearchConfig",
    "active_members",
    "add_forward_outcomes",
    "add_within_date_labels",
    "build_research_dataset",
    "build_signal_eligibility",
    "compute_price_volume_features",
    "load_membership_intervals",
    "load_ohlcv_cache",
    "load_ticker_ohlcv",
    "map_execution_dates",
    "percentile_rank_features",
    "select_weekly_signal_dates",
]
