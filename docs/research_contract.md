# V1 Research Contract

Initial design recorded before primary model implementation on 2026-07-15.
Because no external preregistration timestamp exists, the 2025+ period is
described as held-out sequential evaluation, not a formally locked test.

## Hypothesis

The primary hypothesis is incremental rather than absolute:

> A shallow XGBoost regressor trained on a within-date percentile-ranked 20-day target can add same-date cross-sectional ranking information beyond canonical momentum under identical execution and cost assumptions.

Positive portfolio return is not required. The primary model must be compared with the same eligible observations used by every baseline.

## Scope And Data

- Market: US equities.
- Universe: effective-dated historical S&P 500 membership intersected with signal-time price-history eligibility.
- Source status: community-maintained membership plus Yahoo adjusted OHLCV; coverage-restricted, not official complete point-in-time data.
- Research signals: 2021-01-01 onward, subject to a per-date coverage gate.
- Training: 2021-2023.
- Development: 2024.
- Held-out sequential evaluation: 2025 onward.

## Signal And Execution Contract

- Signal date: the final available SPY trading session in each ISO week.
- Feature cutoff: signal-date close. No feature may use later data.
- Entry date: the next SPY trading session after the signal date.
- Exit date: the twentieth SPY trading session after entry.
- Entry and exit prices: adjusted open on the exact scheduled dates.
- Missing entry: security is not entered and receives an explicit exclusion reason.
- Missing exit: never silently discarded. Primary performance excludes the affected signal portfolio and reports it; a separate conservative sensitivity analysis may apply a predeclared terminal-return assumption.

## Eligibility

At the signal date a security must:

- be inside a membership interval whose start is inclusive and end is exclusive;
- have an adjusted close on the signal date and adjusted open on the entry date;
- have at least 252 prior market sessions needed by the longest feature;
- pass finite-price and positive-volume checks using only data available by entry;
- not be selected or rejected using future exit-price availability.

Signal dates with insufficient eligible-universe coverage are reported and excluded by a fixed gate, not selectively retained for performance.

## Features

V1 uses only prespecified adjusted price and volume features:

- 5-day return / short-term reversal;
- 20-, 60-, and 120-day return;
- 6-1 and 12-1 momentum;
- distance from the 52-week high;
- 20- and 60-day realized volatility;
- 60-day beta and residual volatility versus SPY;
- 20-day average dollar volume and its 20-day change;
- 20-day Amihud-style illiquidity proxy;
- 60-day maximum drawdown.

Continuous features are percentile-ranked within each signal date after raw feature construction. No fundamentals, analyst data, sectors, sentiment, or future-defined screen scores enter v1.

## Targets And Models

- Primary label: within-date percentile rank of 20-session forward adjusted-open return.
- Auxiliary outcome: raw 20-session forward adjusted-open return.
- Primary model: `XGBRegressor(objective="reg:squarederror")` trained on the percentile label.
- Required ablation: the same XGBoost specification trained on raw return.
- Linear baseline: Ridge trained on the percentile label and identical features.
- Post-v1 only: `XGBRanker` / LambdaMART with date query groups.

Hyperparameters are shallow and fixed after development. Broad search is prohibited.

## Baselines

- 6-1 momentum ranking.
- 12-1 momentum ranking.
- Equal-weight percentile composite of 20-, 60-, 120-day, 6-1, and 12-1 momentum.
- Ridge using the same features and primary label.
- Eligible-universe equal weight and SPY as investment references.
- Random ranking is a deterministic smoke test, not a serious benchmark.

## Validation

- Expanding-window, calendar-ordered retraining.
- A 20-market-session purge at every train/evaluation boundary.
- No shuffled cross-validation.
- Development data may select one fixed shallow parameter set.
- Held-out data did not drive the v1 feature, label, universe, or parameter choices; this is documented process, not externally verifiable preregistration.

## Portfolio Accounting

- Each weekly signal is evaluated at a fixed 25% of initial notional.
- Each weekly cohort equally weights the predicted top 10% of eligible securities.
- A lot remains open until its scheduled exit; later signals do not close it early.
- The same ticker in multiple weekly cohorts remains as an independent lot.
- Entry and exit costs are each charged at 0, 10, or 25 bps per one-way trade.
- Headline comparisons use the 10-bps-per-side scenario; zero-cost results are never the sole headline.

## Metrics

Primary:

- Spearman Rank IC computed separately on each signal date, then aggregated through time.
- Moving-block bootstrap confidence interval over the date-level IC series.
- Orthogonalized-score IC after residualizing model scores against momentum scores within date. The outcome is not residualized, so this is not partial correlation or proof of incremental forecasting value.

Portfolio and diagnostics:

- top-decile active return versus eligible-universe equal weight;
- comparison with identical-rule momentum portfolios and SPY;
- coverage, invalid portfolios, top-decile overlap, and selected-name concentration;
- XGBoost-only versus momentum-only holdings and score correlation.

Fixed-initial-notional cohort P&L is descriptive. It is not a sleeve NAV return, Sharpe estimate, or proof of stable Alpha.

## Stop Rules

Do not add LightGBM, Transformer, sectors, alternate horizons, or new markets until:

- synthetic leakage and accounting tests pass;
- one sample is traceable end to end;
- all baselines share identical observations and costs;
- data exclusions and missing outcomes are reported;
- the author can explain each table, formula, and assumption without relying on generated prose.
