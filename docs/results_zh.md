# V1 結果與決策

## 結論先行

這一版沒有證明 XGBoost 優於簡單基準。它找到的是一個方向為正、與動能選股差異很大，但統計上仍不確定的訊號。最合理的決策是保留研究流程與負結果，下一版先診斷特徵、regime 與資料覆蓋，不為了績效換測試期或直接堆更複雜模型。由於沒有外部 preregistration 時間戳，2025 年以後稱為 held-out sequential evaluation，而非正式 locked test。

## Held-Out Sequential Evaluation：2025 年以後

| 方法 | 平均 Rank IC | 95% 區間 | 10 bps/side 固定名目 cohort P&L |
|---|---:|---:|---:|
| XGBoost percentile | 0.0345 | [-0.0086, 0.0784] | 34.99% |
| XGBoost raw return | 0.0380 | [-0.0084, 0.0897] | 36.71% |
| Ridge percentile | 0.0587 | [0.0132, 0.1082] | 35.96% |
| 12-1 momentum | 0.0381 | [-0.0175, 0.0914] | 54.06% |
| Momentum composite | 0.0203 | [-0.0440, 0.0714] | 44.77% |
| SPY | 不適用 | 不適用 | 24.33% |

此欄是把每週 cohort 以初始資本 25% 固定名目計算後加總，適合做模型間一致比較；它沒有追蹤逐 sleeve NAV、現金與再投資，因此不是可實現累積報酬、Sharpe 或穩定年化報酬。

## 與動能不同的分數成分

- XGBoost percentile score 先對 momentum composite 殘差化後的平均 Rank IC：0.0370。
- 95% 區塊 bootstrap 區間：[-0.0040, 0.0794]，跨過零。
- 兩者分數的逐日 Spearman 相關：-0.1148。
- Top-decile 平均持股重疊：8.38%。
- XGBoost-only 減 momentum-only 的後續 20 日平均報酬：-0.64 個百分點。

這個 orthogonalized-score IC 沒有同時殘差化 outcome，因此不是 partial correlation，也不能直接證明增量預測價值。低相關與低重疊證明模型不是只複製 momentum；但獨有持股表現較差，表示「不同」目前尚未轉化為「更好」。

## 資料與樣本

- 訊號日共 288 個，其中 269 個通過 signal-time eligibility gate。
- 預測資料 128,807 列，合格股票數中位數為 479。
- 訓練期：2021 至 2023；development：2024；held-out sequential evaluation：2025 年以後。
- Yahoo 價格快取對下市、併購與歷史 ticker 的覆蓋不完整，因此只能稱為 coverage-restricted historical study。
- 2026 年尾端缺少完整 20 日結果的訊號不會被事前 eligibility gate 排除；它們仍產生預測，但 IC 只使用可觀測 outcomes，且相關 cohorts 被明確標成 invalid。

## 目前可信的主張

1. 管線明確分開 feature cutoff、signal、次日開盤 entry 與第 20 個交易日開盤 exit。
2. 訓練樣本必須在評估期開始前已完成 exit，避免 label 區間跨入評估期。
3. 模型與基準共用 universe、日期、持有期、成本與缺值規則。
4. XGBoost 在本資料與特徵下沒有展現相對 Ridge、raw label 或 12-1 momentum 的明確優勢。

## 尚不能主張

- 完整 point-in-time S&P 500 回測或無 survivorship bias。
- XGBoost 已產生可部署 Alpha。
- 34.99% 固定初始名目 cohort P&L 等同可實現投資績效。
- percentile target 優於 raw-return target。
- 結果可外推至高頻、order flow 或即時 inference。

## 下一個合理實驗

先做預先定義的分層診斷：按市場 regime、產業與波動分組檢查 orthogonalized-score IC，並評估特徵消融與排名穩定性。真正的增量檢驗應比較 momentum-only 與 momentum-plus-XGBoost 的巢狀 OOS 預測。若訊號在多個 regime 仍穩定，再評估 LightGBM 或 XGBRanker，而不是先導入 Transformer。

## 穩健性審查更新

後續審查加入四週非重疊訊號、逐 ticker jackknife、Ridge 對各方法的配對 block bootstrap、月季 leave-out、不同區塊長度、分數十分位與同股票池純 20／60／120 日動能基準。

- Ridge 平均 Rank IC 為 0.0587，四種非重疊位移都保持正值。
- Ridge 相對 XGBoost percentile 的逐週 IC 差為 0.0242，2 至 13 週區塊長度的 95% 區間下界均高於零。
- Ridge 相對 12-1 動能的 IC 差為 0.0206，但 95% 區間 [-0.0439, 0.0905]；尚未證明跨 regime 勝出。
- 刪除任何單一 ticker 對 Ridge 平均 IC 的影響都很小，但拿掉 2025Q2 後，Ridge 不再領先 12-1 動能。
- Ridge 的最高與最低十分位報酬差為 1.53%，12-1 動能為 2.41%；Ridge 較適合全體排序，動能的經濟效果較集中於最頂端。
- 同條件純 120 日動能平均 Rank IC 為 0.0155，沒有重現另一套 current-survivor Top20 研究的強勢結果。

因此目前最可信的策略參考不是宣稱單一贏家，而是以 12-1 動能作透明核心基準、Ridge 作第二排序或確認層，XGBoost 維持 shadow。完整證據與反方質疑見 `outputs/rank_ic_robustness/rank_ic_robustness_review_zh.md`。
