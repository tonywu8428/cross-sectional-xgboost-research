# 面試攻防筆記

## 為什麼不是直接預測上漲或下跌？

投資組合每週要解的是「同一時間哪些股票相對更值得選」，因此橫截面排序比單檔方向分類更接近實際決策。主模型預測同日 percentile label，並保留 raw-return label 作 ablation，檢查任務對齊是否真的改善排序。

## 為什麼主模型不是 XGBRanker？

XGBoost 的 LambdaMART 是成熟的資訊檢索 ranking 方法，但把每個 signal date 視為 query group 是金融上的適配，不是無需驗證的標準答案。第一版先用文獻較常見的 regress-then-rank 作可信基準，之後才單獨評估 ranking objective。

## 為什麼用每週訊號和四個 cohorts？

20 日持有期約四週。若每週都產生訊號，市場同時會存在約四批不同進場日的持股。V1 將每批以初始資本 25% 的固定名目比較，明確保留重疊 lots 與雙邊成本；但尚未追蹤逐 sleeve NAV，因此結果只能稱 cohort P&L，不能稱可實現投組報酬。

## Purge 和 embargo 在防什麼？

一筆 20 日 label 使用 signal date 之後約一個月的價格。如果訓練樣本的 label 區間跨進 evaluation period，模型等於間接使用評估期結果。Purge 移除邊界附近會重疊的訓練樣本；embargo 則避免緊鄰樣本透過高度相關的市場路徑造成資訊污染。

## 為什麼不能把所有股票列當獨立樣本？

同一週數百檔股票共同受到利率、市場風險偏好和產業行情影響。真正獨立的時間證據更接近 signal-date 數，而不是 dataframe row 數，所以 Rank IC 要先逐日期計算，信賴區間也要保留時間區塊。

## XGBoost 輸給 momentum 怎麼辦？

如果比較條件公平，這表示目前價量特徵和樣本不足以支持穩定的非線性增量訊號。下一步應檢查 score correlation、orthogonalized-score IC、非重疊持股、regime 與 coverage，而不是直接換 Transformer 或重新挑測試期。

## 這是不是完整 point-in-time 回測？

不是。Membership 有日期效力，但 Yahoo 對下市、併購和舊 ticker 的價格覆蓋不完整。專案稱為 coverage-restricted historical study；完整 PIT 宣稱需要含 delisted returns、corporate actions 與可靠 ticker mapping 的正式資料源。
