# Method And Code Provenance

| Component | Status | Notes |
| --- | --- | --- |
| Cross-sectional momentum baselines | Cited and independently implemented | Definitions anchored in the momentum literature |
| XGBoost algorithm | Cited dependency | No claim of inventing the model |
| Percentile-ranked target | Adapted from cross-sectional ML literature | Exact open-to-open timing contract is project-specific |
| Weekly signal and fixed-notional cohorts | Project design | Chosen to compare overlapping 20-session lots; not a sleeve NAV ledger |
| Rank IC and portfolio evaluation layers | Adapted from Qlib and asset-pricing practice | Implemented independently in this repository |
| Historical membership raw source | External community data | `fja05680/sp500`; source URL and hash must be preserved |
| Yahoo adjusted OHLCV | External market-data cache | Coverage and ticker limitations explicitly reported |
| Prior stock-research findings | Research motivation only | Existing model, feature, and backtest code is not imported |
| Core pipeline code | Independent implementation | Must remain understandable and tested outside notebooks |

## Boundary With Prior Work

Prior internal experiments found that XGBoost did not reliably beat simple 60/120-day momentum and that target alignment mattered. This project treats those results as a prior motivating observation. It does not copy the prior model pipeline. Its independent contribution is a smaller public research contract, longer 2021+ restricted sample, canonical baselines, explicit open-to-open execution, primary percentile-label comparison, staggered accounting, and reproducibility tests.

## Reproducibility Record

- A locally generated `outputs/latest/input_manifest.json` records the membership hash, price-file inventory and SHA-256 values, config hash, source-package hash, and core library versions. It is intentionally excluded from Git because it inventories a private cache.
- `outputs/latest/summary.json` retains the public-safe membership hash and run settings without machine-specific absolute paths.
- `requirements-lock.txt` records the full Python environment snapshot.
- A code commit SHA was not available before the first repository commit; this run is therefore held-out sequential evaluation, not a formally preregistered locked test.
