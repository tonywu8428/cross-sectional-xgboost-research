"""Input loading and market-calendar helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported table format: {path}")


def load_membership_intervals(path: str | Path) -> pd.DataFrame:
    """Load effective-dated membership with inclusive start/exclusive end.

    Accepted columns are case-insensitive ``ticker``, ``start_date``, and
    ``end_date``. The source-specific ``member_start_date`` and
    ``member_end_exclusive_date`` aliases are also accepted. A missing end
    date represents an open interval.
    """

    frame = _read_table(Path(path)).copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    frame = frame.rename(
        columns={
            "member_start_date": "start_date",
            "member_end_exclusive_date": "end_date",
        }
    )
    required = {"ticker", "start_date", "end_date"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"membership table is missing columns: {sorted(missing)}")

    result = frame.loc[:, ["ticker", "start_date", "end_date"]].copy()
    result["ticker"] = result["ticker"].astype("string").str.strip().str.upper()
    result["start_date"] = pd.to_datetime(result["start_date"], errors="raise").dt.normalize()
    result["end_date"] = pd.to_datetime(result["end_date"], errors="coerce").dt.normalize()
    if result["ticker"].isna().any() or (result["ticker"] == "").any():
        raise ValueError("membership tickers must be non-empty")
    invalid = result["end_date"].notna() & (result["end_date"] <= result["start_date"])
    if invalid.any():
        raise ValueError("membership end_date must be later than start_date")
    return result.sort_values(["ticker", "start_date"], ignore_index=True)


def active_members(intervals: pd.DataFrame, date: str | pd.Timestamp) -> pd.Index:
    """Return tickers active on ``date`` under [start_date, end_date) rules."""

    session = pd.Timestamp(date).normalize()
    active = (intervals["start_date"] <= session) & (
        intervals["end_date"].isna() | (session < intervals["end_date"])
    )
    return pd.Index(intervals.loc[active, "ticker"].drop_duplicates().sort_values(), name="ticker")


def _normalise_ohlcv(frame: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).strip().lower().replace("adj ", "") for column in result.columns]
    if "date" in result.columns:
        result["date"] = pd.to_datetime(result.pop("date"), errors="raise")
        result = result.set_index("date")
    elif not isinstance(result.index, pd.DatetimeIndex):
        raise ValueError("OHLCV data requires a Date column or DatetimeIndex")
    result.index = pd.DatetimeIndex(result.index).tz_localize(None).normalize()
    missing = set(_OHLCV_COLUMNS).difference(result.columns)
    if missing:
        label = f" for {ticker}" if ticker else ""
        raise ValueError(f"OHLCV data{label} is missing columns: {sorted(missing)}")
    result = result.loc[:, list(_OHLCV_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if result.index.has_duplicates:
        raise ValueError(f"OHLCV dates must be unique{f' for {ticker}' if ticker else ''}")
    return result.sort_index().rename_axis("date")


def load_ticker_ohlcv(path: str | Path, ticker: str | None = None) -> pd.DataFrame:
    """Load and normalize one adjusted OHLCV parquet file."""

    file_path = Path(path)
    inferred_ticker = ticker or file_path.stem
    return _normalise_ohlcv(pd.read_parquet(file_path), inferred_ticker)


def load_ohlcv_cache(
    cache_dir: str | Path,
    tickers: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load a per-ticker adjusted OHLCV parquet cache.

    Flat ``TICKER.parquet`` files and the local
    ``TICKER/swing_1d_adjusted.parquet`` layout are supported. When
    ``tickers`` is omitted, every matching file is loaded.
    """

    root = Path(cache_dir)
    files = sorted(
        (
            *root.glob("*.parquet"),
            *root.glob("*.pq"),
            *root.glob("*/swing_1d_adjusted.parquet"),
        )
    )
    by_ticker = {
        (path.parent.name if path.name == "swing_1d_adjusted.parquet" else path.stem).upper(): path
        for path in files
    }
    requested = sorted(by_ticker) if tickers is None else [str(t).strip().upper() for t in tickers]
    missing = [ticker for ticker in requested if ticker not in by_ticker]
    if missing:
        raise FileNotFoundError(f"missing OHLCV parquet files for: {missing}")
    return {ticker: load_ticker_ohlcv(by_ticker[ticker], ticker) for ticker in requested}


def select_weekly_signal_dates(spy_ohlcv: pd.DataFrame | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Select the final available SPY session in every ISO calendar week."""

    sessions = spy_ohlcv.index if isinstance(spy_ohlcv, pd.DataFrame) else spy_ohlcv
    dates = pd.DatetimeIndex(sessions).tz_localize(None).normalize().sort_values().unique()
    if dates.empty:
        return pd.DatetimeIndex([], name="signal_date")
    iso = dates.isocalendar()
    table = pd.DataFrame({"date": dates, "iso_year": iso.year, "iso_week": iso.week})
    selected = table.groupby(["iso_year", "iso_week"], sort=True)["date"].max()
    return pd.DatetimeIndex(selected.to_numpy(), name="signal_date")
