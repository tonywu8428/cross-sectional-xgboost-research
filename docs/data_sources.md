# Data Sources And Redistribution Boundary

## Historical Membership

The historical S&P 500 membership foundation was reconstructed from the
[fja05680/sp500](https://github.com/fja05680/sp500) community-maintained snapshots.
It is not an official licensed S&P constituent feed and should not be described as a
complete point-in-time universe.

The pipeline expects a CSV or Parquet table with case-insensitive columns:

- `ticker`
- `start_date` or `member_start_date`
- `end_date` or `member_end_exclusive_date`

Intervals use an inclusive start and exclusive end. The raw snapshots and reconstructed
membership file are not redistributed in this repository.

## Adjusted OHLCV

The historical run used a local cache of Yahoo adjusted daily OHLCV data. The loader
accepts either flat `TICKER.parquet` files or
`TICKER/swing_1d_adjusted.parquet`, with `Date`, `Open`, `High`, `Low`, `Close`, and
`Volume` fields.

Yahoo coverage is incomplete for delisted, acquired, and renamed securities. The raw
price cache is excluded from Git and users are responsible for obtaining data under the
source's current terms.

## What Is Committed

- Source code, tests, research contract, methodology, and provenance documentation.
- Aggregate coverage, model, Rank IC, cohort, and robustness diagnostics.
- A self-contained HTML report and an explanatory notebook without embedded raw data.

## What Is Excluded

- Raw membership snapshots and Yahoo OHLCV files.
- Generated `dataset.parquet` and `predictions.parquet` files.
- Live watchlist outputs.
- The full local input manifest because it inventories machine-specific cache files.

Committed outputs support review of the reported evidence; exact-number reproduction
requires access to the same source snapshots and price history identified by local
hashes.
