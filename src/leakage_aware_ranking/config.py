"""Configuration shared by data and dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


FEATURE_COLUMNS: tuple[str, ...] = (
    "return_5d",
    "return_20d",
    "return_60d",
    "return_120d",
    "momentum_6_1",
    "momentum_12_1",
    "distance_52w_high",
    "realized_vol_20d",
    "realized_vol_60d",
    "beta_60d",
    "residual_vol_60d",
    "avg_dollar_volume_20d",
    "avg_dollar_volume_20d_change",
    "amihud_20d",
    "max_drawdown_60d",
)

RANKED_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"{column}_rank" for column in FEATURE_COLUMNS
)


@dataclass(frozen=True)
class ResearchConfig:
    """Paths and frozen timing parameters for the v1 research dataset."""

    membership_path: Path
    ohlcv_cache_dir: Path
    spy_ticker: str = "SPY"
    minimum_history_sessions: int = 252
    exit_sessions_after_entry: int = 20
    minimum_signal_date: str = "2021-01-01"
    minimum_eligibility_coverage: float = 0.90
    minimum_outcome_coverage: float = 0.95

    def __post_init__(self) -> None:
        object.__setattr__(self, "membership_path", Path(self.membership_path))
        object.__setattr__(self, "ohlcv_cache_dir", Path(self.ohlcv_cache_dir))
        if self.minimum_history_sessions < 252:
            raise ValueError("minimum_history_sessions must cover the 252-session feature")
        if self.exit_sessions_after_entry <= 0:
            raise ValueError("exit_sessions_after_entry must be positive")
        for name in ("minimum_eligibility_coverage", "minimum_outcome_coverage"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
