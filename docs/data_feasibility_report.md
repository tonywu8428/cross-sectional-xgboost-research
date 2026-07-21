# Data Feasibility Gate

Assessment date: 2026-07-15.

## Available Foundation

The local research cache contains:

- 1,697 historical S&P 500 membership snapshots from 2005-01-06 through 2026-06-02.
- 970 historical ticker spellings and 1,005 membership intervals.
- 778 Yahoo adjusted daily OHLCV parquet files present at the final v1 run.
- Adjusted columns: Date, Open, High, Low, Close, Volume.

The membership source is community-maintained, not an official licensed S&P constituent feed.

## Historical Member-Price Coverage

| Year | Coverage |
| --- | ---: |
| 2015 | 75.32% |
| 2016 | 78.31% |
| 2017 | 81.11% |
| 2018 | 82.71% |
| 2019 | 85.29% |
| 2020 | 88.49% |
| 2021 | 90.30% |
| 2022 | 92.72% |
| 2023 | 95.24% |
| 2024 | 96.73% |
| 2025 | 98.46% |
| 2026 | 99.80% |

Overall 2005-2026 coverage is only 70.75%, with 338 historical tickers having no usable Yahoo prices and 35 ticker spells requiring mapping review.

## Gate Decision

**Conditional GO for a 2021+ coverage-restricted methodology study.**

- The prior 2023-only training proposal is rejected as too short.
- V1 uses 2021-2023 training, 2024 development, and 2025+ held-out sequential evaluation.
- This gives more market regimes but still does not establish full point-in-time Alpha.
- Every signal date must report eligible membership and outcome coverage.
- The project may demonstrate research engineering and comparative evidence; it may not claim a complete survivorship-bias-free S&P 500 strategy.

## Public Reproducibility

- Pipeline reproducibility: publish source URLs, schemas, commands, and a synthetic dataset path.
- Exact-number reproducibility: depends on preserving source hashes and legally redistributable snapshots.
- Raw Yahoo and membership files should not be assumed redistributable until source terms are checked.
