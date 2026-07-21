# Leakage-Aware Cross-Sectional XGBoost Research

An auditable empirical study of whether a task-aligned XGBoost model adds cross-sectional ranking information beyond transparent momentum baselines in US large-cap equities.

> Research and educational use only. This repository does not provide investment advice or a live trading strategy.

## Research Question

> Under identical universe, signal dates, execution, holding period, and transaction costs, does XGBoost provide incremental 20-trading-day cross-sectional ranking value beyond canonical momentum?

The project is designed to remain useful if XGBoost loses. Success means reproducible data handling, no detected look-ahead leakage, fair comparisons, and a defensible diagnosis of positive or negative results.

## V1 Design

- Coverage-restricted historical S&P 500 universe using effective-dated community membership snapshots.
- Weekly signals formed after the last market close of each ISO week.
- Entry at the next trading-day adjusted open; exit at the twentieth trading-day adjusted open after entry.
- Primary target: within-signal-date percentile rank of forward 20-day open-to-open return.
- Models: Ridge, XGBoost percentile-label regression, and XGBoost raw-return-label ablation.
- Baselines: 6-1 momentum, 12-1 momentum, and a normalized momentum composite.
- Portfolio diagnostic: long-only top decile, each weekly cohort evaluated at 25% of initial notional.
- Costs: 0, 10, and 25 bps per one-way trade.
- Primary evidence: date-level Spearman Rank IC and block-bootstrap confidence intervals.

## Important Limitation

The free Yahoo price cache does not provide complete delisted-security and historical ticker coverage. Results must be described as a **coverage-restricted research backtest**, not a complete point-in-time S&P 500 strategy or live-trading claim.

## Repository Map

- `docs/research_contract.md`: frozen v1 timing, target, split, and portfolio rules.
- `docs/literature_map.md`: what the cited research supports and does not support.
- `docs/data_feasibility_report.md`: current membership and price-coverage gate.
- `docs/provenance.md`: cited, adapted, independently implemented, and reused inputs.
- `docs/data_sources.md`: external data sources, expected schemas, and redistribution boundary.
- `docs/研究導讀_zh.md`: Chinese plain-language guide.
- `src/leakage_aware_ranking/`: tested research pipeline.
- `tests/`: synthetic no-network tests.
- `notebooks/`: explanatory analysis, not core business logic.

## Status

V1 is implemented and evaluated. The 2025+ held-out sequential evaluation does **not** establish
XGBoost superiority: percentile-label XGBoost has mean Rank IC 0.0345 with a
95% block-bootstrap interval of [-0.0086, 0.0784], while Ridge reaches 0.0587
and 12-1 momentum produces the stronger fixed-notional cohort P&L. See
`docs/results_zh.md` for the decision-ready interpretation and
`outputs/rank_ic_robustness/rank_ic_robustness_review_zh.md` for the
non-overlapping-date, ticker-jackknife, paired-bootstrap, regime, and
same-universe momentum-baseline audit.

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev,report]'
.venv/bin/pytest -q
.venv/bin/larank run \
  --membership /path/to/sp500_membership_intervals.csv \
  --cache-dir /path/to/yfinance/cache \
  --output-dir outputs/latest

.venv/bin/python scripts/run_rank_ic_robustness.py \
  --predictions outputs/latest/predictions.parquet \
  --portfolio-details outputs/latest/portfolio_signal_details.csv \
  --output-dir outputs/rank_ic_robustness \
  --bootstrap 5000
```

The run writes the data audit, exact input hashes, predictions, model and cohort metrics,
self-contained HTML report, and generated walkthrough notebook. Machine-specific paths
are removed from public artifacts. The membership-file SHA-256 is recorded in
`outputs/latest/summary.json`; the full local input manifest is generated for audit but intentionally
excluded from Git because it inventories the user's private data cache.

The optional live research watchlist requires:

```bash
.venv/bin/pip install -e '.[live]'
```

It remains research-only and is not part of the historical promotion decision.

## Data Boundary

Raw Yahoo OHLCV, historical membership snapshots, generated modeling datasets, and
row-level predictions are not redistributed. The committed outputs are aggregate or
diagnostic research artifacts. See `docs/data_sources.md` for source and schema details.
