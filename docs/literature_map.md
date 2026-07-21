# Focused Literature Map

This is a positioning review, not evidence that XGBoost must generate Alpha.

| Source | What it supports | What it does not support | V1 consequence |
| --- | --- | --- | --- |
| [Chen & Guestrin, XGBoost](https://arxiv.org/abs/1603.02754) | Regularized scalable tree boosting and sparse-data engineering | Financial return predictability | Use XGBoost as a strong tabular nonlinear model, not as an Alpha claim |
| [Gu, Kelly & Xiu, Empirical Asset Pricing via ML](https://academic.oup.com/rfs/article/33/5/2223/5758276) | Boosted trees can capture nonlinear characteristic interactions; momentum, liquidity, and volatility are important | Our free-data universe, weekly schedule, 20-day horizon, or long-only portfolio | Keep compact price/volume features and a strong linear baseline |
| [Poh et al., Cross-Sectional Strategies by Learning to Rank](https://arxiv.org/abs/2012.07149) | Ranking is distinct from return-magnitude regression; date groups and top-decile evaluation are meaningful | Their CRSP 1980-2019 monthly long-short, volatility-scaled, cost-free results do not transfer directly | Use ranking-aligned labels now; reserve LambdaMART as a preregistered post-v1 extension |
| [XGBoost official Learning-to-Rank documentation](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/learning_to_rank.html) | `qid` grouping and LambdaMART objectives are technically available | Signal dates are not automatically valid information-retrieval query groups | Do not make `XGBRanker` the first model |
| [Microsoft Qlib benchmark](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md) | Evaluate model scores through both IC/Rank IC and portfolio outcomes; repeated seeds matter | CSI300/CSI500 benchmark values do not predict US results | Separate signal metrics from portfolio metrics and preserve workflow manifests |
| [Cakici et al., Machine Learning and the Cross-Section of Expected Returns](https://link.springer.com/article/10.1057/s41260-023-00318-z) | Cross-sectional rank transformations can improve robustness to noisy return magnitudes | A long-sample, anomaly-rich international study does not validate Yahoo price-only features | Primary percentile label plus raw-return ablation |

## Direct XGBoost Evidence: Caution

- [Guida & Coqueret](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3225288) use extreme gradient boosting for US multi-factor portfolio selection, but their 12-month sector-neutral task differs materially from this 20-day price/volume study.
- A [2026 practitioner manuscript](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6675380) compares Ridge, XGBoost, and LightGBM on Yahoo large-cap data and reports a strong Ridge result. It is close to the proposed task but recent and non-peer-reviewed, so it is a useful warning rather than authoritative evidence.

## Research Position

The literature justifies testing shallow boosted trees against strong linear and momentum baselines. It does not justify expecting XGBoost to win. The original contribution is the independently implemented timing contract, coverage gate, task-aligned target comparison, fair portfolio accounting, and failure diagnosis.
