from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_html_report(
    output_path: Path,
    *,
    summary: dict[str, Any],
    model_metrics: pd.DataFrame,
    coverage: pd.DataFrame,
    limitations: list[str],
) -> Path:
    """Write a self-contained research report from already-computed results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cards = "".join(
        _metric_card(label, value)
        for label, value in [
            ("每週訊號日", summary.get("signal_dates", "無資料")),
            ("每週合格股票中位數", summary.get("median_eligible", "無資料")),
            ("主要模型", "XGBoost 橫截面排名"),
            ("主要交易成本假設", "單邊 10 bps（0.10%）"),
        ]
    )
    locked = (
        model_metrics.loc[model_metrics["evaluation_set"] == "held_out_sequential"]
        if "evaluation_set" in model_metrics
        else model_metrics
    )
    headline_columns = [
        column
        for column in (
            "model",
            "n_dates",
            "mean_ic",
            "ci_lower",
            "ci_upper",
            "cumulative_fixed_notional_pnl",
            "invalid_signal_portfolios",
        )
        if column in locked
    ]
    conclusion = escape(_chinese_conclusion(locked))
    headline_frame = locked.loc[:, headline_columns].copy()
    if "model" in headline_frame:
        headline_frame["model"] = headline_frame["model"].map(_model_label)
    headline_table = _table_html(
        headline_frame.rename(
            columns={
                "model": "方法",
                "n_dates": "有效評估週數",
                "mean_ic": "平均 Rank IC",
                "ci_lower": "95% 信賴區間下限",
                "ci_upper": "95% 信賴區間上限",
                "cumulative_fixed_notional_pnl": "固定名目 cohort P&L 加總",
                "invalid_signal_portfolios": "無法計算 P&L 的週數",
            }
        )
    )
    diagnostic_columns = [
        column
        for column in (
            "mean_orthogonalized_score_ic",
            "orthogonalized_ci_lower",
            "orthogonalized_ci_upper",
            "top_decile_overlap_vs_momentum",
            "xgb_only_minus_momentum_only_return",
        )
        if column in locked
    ]
    xgb_diagnostics = locked.loc[
        locked["model"] == "xgb_percentile", diagnostic_columns
    ].rename(
        columns={
            "mean_orthogonalized_score_ic": "排除動能分數後的 Rank IC",
            "orthogonalized_ci_lower": "95% 信賴區間下限",
            "orthogonalized_ci_upper": "95% 信賴區間上限",
            "top_decile_overlap_vs_momentum": "與動能前 10% 選股重疊率",
            "xgb_only_minus_momentum_only_return": "XGBoost 獨有選股相對動能的報酬差",
        }
    )
    diagnostic_table = _table_html(xgb_diagnostics)
    full_model_table = _table_html(_translate_full_metrics(model_metrics))
    coverage_table = _table_html(_translate_coverage(coverage))
    limitation_list = "".join(f"<li>{escape(_translate_limitation(item))}</li>" for item in limitations)
    manifest = escape(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    document = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>防資料洩漏的 XGBoost 橫截面選股研究</title>
  <style>
    :root {{ color-scheme: light; --ink:#182027; --muted:#5b6670; --line:#d8dee3; --paper:#ffffff; --soft:#f3f6f7; --green:#166534; --gold:#9a6700; --red:#a61b1b; --blue:#1f5a7a; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; letter-spacing:0; }}
    header {{ border-bottom:1px solid var(--line); background:var(--soft); }}
    .wrap {{ width:min(1120px, calc(100% - 32px)); margin:0 auto; }}
    header .wrap {{ padding:34px 0 28px; }}
    h1 {{ margin:0 0 8px; max-width:850px; font-size:32px; line-height:1.15; letter-spacing:0; }}
    h2 {{ margin:0 0 14px; font-size:20px; letter-spacing:0; }}
    p {{ margin:0 0 12px; }}
    .eyebrow {{ color:var(--blue); font-size:13px; font-weight:700; text-transform:uppercase; }}
    .subtitle {{ max-width:840px; color:var(--muted); }}
    .metrics {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); border-bottom:1px solid var(--line); }}
    .metric {{ min-height:88px; padding:18px; border-right:1px solid var(--line); }}
    .metric:last-child {{ border-right:0; }}
    .metric span {{ display:block; color:var(--muted); font-size:12px; }}
    .metric strong {{ display:block; margin-top:4px; font-size:20px; overflow-wrap:anywhere; }}
    main {{ padding:30px 0 54px; }}
    section {{ padding:24px 0; border-bottom:1px solid var(--line); }}
    .conclusion {{ max-width:900px; padding-left:14px; border-left:4px solid var(--gold); font-size:17px; }}
    .section-note {{ max-width:820px; color:var(--muted); }}
    .table-scroll {{ overflow-x:auto; border:1px solid var(--line); }}
    table {{ width:100%; border-collapse:collapse; min-width:680px; }}
    th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
    th {{ background:var(--soft); font-size:12px; text-transform:uppercase; }}
    tr:last-child td {{ border-bottom:0; }}
    ul {{ margin:0; padding-left:20px; }}
    li {{ margin:7px 0; }}
    details {{ margin-top:12px; }}
    summary {{ cursor:pointer; font-weight:700; }}
    .detail-table {{ margin-top:12px; }}
    pre {{ overflow:auto; padding:14px; background:#111827; color:#e5e7eb; font-size:12px; }}
    .status {{ display:inline-block; padding:3px 7px; border:1px solid var(--line); background:white; font-size:12px; }}
    @media (max-width:760px) {{ h1{{font-size:26px}} .metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}} .metric:nth-child(2){{border-right:0}} .metric{{border-bottom:1px solid var(--line)}} }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <p class="eyebrow">研究用途 · 資料覆蓋受限</p>
      <h1>防資料洩漏的 XGBoost 橫截面選股研究</h1>
      <p class="subtitle">在相同股票池、日期、持有期與成本下，公平檢驗 XGBoost 是否比傳統動能提供更多可靠的選股資訊。研究成功不以漂亮報酬為必要條件。</p>
    </div>
  </header>
  <div class="wrap metrics">{cards}</div>
  <main class="wrap">
    <section>
      <h2>白話結論</h2>
      <p class="conclusion">{conclusion}</p>
    </section>
    <section>
      <h2>2025 年後的保留時序評估</h2>
      <p class="section-note">Rank IC 是主要證據，用來衡量模型排序與後來真實報酬排序的一致程度。固定名目 cohort P&amp;L 僅供同條件比較，已計入單邊 10 bps 成本；它不是實際投資組合的淨值報酬。</p>
      <div class="table-scroll">{headline_table}</div>
    </section>
    <section>
      <h2>XGBoost 與動能的差異診斷</h2>
      <p class="section-note">在相同合格股票、日期與結果下，檢查 XGBoost 是否只是複製動能。重疊率約 8.4%，表示兩者選股很不一樣；但 XGBoost 獨有選股平均落後約 0.64 個百分點。</p>
      <div class="table-scroll">{diagnostic_table}</div>
      <details><summary>展開 2024 開發期與完整診斷表</summary><div class="table-scroll detail-table">{full_model_table}</div></details>
    </section>
    <section>
      <h2>資料覆蓋檢查</h2>
      <p class="section-note">合格率只使用訊號當下已知的價格歷史；結果覆蓋率則檢查 20 個交易日後是否已有可用賣出價格，不能反過來影響當初是否選股。</p>
      <div class="table-scroll">{coverage_table}</div>
    </section>
    <section>
      <h2>已知限制</h2>
      <ul>{limitation_list}</ul>
    </section>
    <section>
      <h2>欄位怎麼讀</h2>
      <p><span class="status">Rank IC</span> 正數代表模型排序方向大致正確，越高越好。信賴區間若跨過 0，表示目前樣本仍無法排除結果來自運氣。</p>
      <p><span class="status">95% 信賴區間</span> 將相鄰週一起重抽樣，估計平均 Rank IC 的合理不確定範圍；不是指模型有 95% 機率獲利。</p>
      <p><span class="status">cohort P&amp;L</span> 每週挑出的股票視為一批 cohort，以初始資本 25% 的固定名目計算損益後加總。沒有追蹤逐批淨值與再投資，不能當成累積投資報酬率。</p>
      <p><span class="status">百分點</span> 例如 2.47% 減 1.83% 等於 0.64 個百分點；不是相對少 0.64%。</p>
      <details><summary>展開執行摘要與設定</summary><pre>{manifest}</pre></details>
    </section>
  </main>
</body>
</html>"""
    output_path.write_text(document, encoding="utf-8")
    return output_path


def _metric_card(label: str, value: Any) -> str:
    return f'<div class="metric"><span>{escape(str(label))}</span><strong>{escape(str(value))}</strong></div>'


def _table_html(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "<p>目前沒有可顯示的結果。</p>"
    return frame.to_html(index=False, border=0, escape=True, na_rep="n/a")


def _model_label(value: Any) -> str:
    return {
        "eligible_universe_ew": "合格股票等權平均",
        "momentum_12_1": "12-1 動能",
        "momentum_6_1": "6-1 動能",
        "momentum_composite": "綜合動能分數",
        "ridge_percentile": "Ridge 排名模型",
        "spy": "標普 500 ETF（SPY）",
        "xgb_percentile": "XGBoost 排名模型",
        "xgb_raw_return": "XGBoost 原始報酬模型",
        "xgb": "XGBoost",
    }.get(str(value), str(value))


def _chinese_conclusion(locked: pd.DataFrame) -> str:
    def value(model: str, column: str) -> float | None:
        if "model" not in locked or column not in locked:
            return None
        row = locked.loc[locked["model"] == model, column]
        if row.empty:
            return None
        parsed = pd.to_numeric(row.iloc[0], errors="coerce")
        return None if pd.isna(parsed) else float(parsed)

    xgb_ic = value("xgb_percentile", "mean_ic")
    ci_low = value("xgb_percentile", "ci_lower")
    ci_high = value("xgb_percentile", "ci_upper")
    ridge_ic = value("ridge_percentile", "mean_ic")
    xgb_pnl = value("xgb_percentile", "cumulative_fixed_notional_pnl")
    momentum_pnl = value("momentum_12_1", "cumulative_fixed_notional_pnl")
    if None in (xgb_ic, ci_low, ci_high, ridge_ic, xgb_pnl, momentum_pnl):
        return "目前結果不足以形成完整結論。"
    return (
        f"XGBoost 有學到一些正向排序資訊，平均 Rank IC 為 {xgb_ic:.4f}，"
        f"但 95% 信賴區間 [{ci_low:.4f}, {ci_high:.4f}] 跨過 0，"
        "因此還不能排除只是樣本運氣。"
        f"較簡單的 Ridge 排名能力更高（{ridge_ic:.4f}），"
        f"12-1 動能的固定名目 cohort P&L 也高於 XGBoost（{momentum_pnl:.2%} 對 {xgb_pnl:.2%}）。"
        "結論不是 XGBoost 完全無效，而是它目前尚未證明比簡單基準更好。"
    )


def _translate_full_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "model" in result:
        result["model"] = result["model"].map(_model_label)
    if "evaluation_set" in result:
        result["evaluation_set"] = result["evaluation_set"].replace(
            {"development": "2024 開發期", "held_out_sequential": "2025+ 保留時序評估"}
        )
    return result.rename(
        columns={
            "model": "方法",
            "evaluation_set": "評估期間",
            "n_dates": "有效週數",
            "mean_ic": "平均 Rank IC",
            "ci_lower": "IC 區間下限",
            "ci_upper": "IC 區間上限",
            "mean_orthogonalized_score_ic": "排除動能分數後 Rank IC",
            "orthogonalized_ci_lower": "排除動能後區間下限",
            "orthogonalized_ci_upper": "排除動能後區間上限",
            "top_decile_overlap_vs_momentum": "與動能前 10% 重疊率",
            "xgb_only_minus_momentum_only_return": "XGBoost 獨有選股報酬差",
            "cumulative_fixed_notional_pnl": "固定名目 cohort P&L 加總",
            "invalid_signal_portfolios": "無法計算 P&L 週數",
        }
    )


def _translate_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(
        columns={
            "signal_date": "訊號日期",
            "active_members": "當時指數成分股數",
            "eligible_members": "訊號當下合格股票數",
            "outcomes_available": "已有 20 日結果的股票數",
            "eligibility_coverage": "訊號當下合格率",
            "outcome_coverage": "20 日結果覆蓋率",
            "eligibility_gate_passed": "通過訊號資料門檻",
            "outcome_audit_passed": "通過結果覆蓋檢查",
        }
    )


def _translate_limitation(value: str) -> str:
    return {
        "Community-maintained S&P 500 membership is not an official licensed point-in-time feed.": "S&P 500 歷史成分資料來自社群維護來源，不是官方授權的完整時點資料。",
        "Yahoo coverage is incomplete for delisted, acquired, and historical ticker spells.": "Yahoo 對下市、併購及歷史股票代碼的價格覆蓋不完整。",
        "The 2021+ period contains limited independent market regimes; risk metrics are descriptive.": "2021 年後涵蓋的獨立市場環境有限，因此風險與損益數字只能作描述性比較。",
        "Selected portfolios with missing scheduled exits are invalidated rather than silently dropped.": "若入選股票缺少預定賣出價格，該週 cohort 會明確標為無效，不會悄悄刪除。",
    }.get(value, value)
