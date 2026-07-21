from __future__ import annotations

import json

import pandas as pd

from leakage_aware_ranking.notebook import write_research_notebook
from leakage_aware_ranking.config import ResearchConfig
from leakage_aware_ranking.pipeline import (
    _account_reference,
    _top_decile_comparison,
    add_spy_forward_return,
    build_exclusion_report,
    build_coverage_report,
    public_config_payload,
)
from leakage_aware_ranking.report import write_html_report


def test_spy_forward_return_uses_exact_scheduled_opens() -> None:
    sessions = pd.bdate_range("2025-01-02", periods=25)
    spy = pd.DataFrame(
        {
            "open": range(100, 125),
            "high": range(101, 126),
            "low": range(99, 124),
            "close": range(100, 125),
            "volume": [1_000_000] * 25,
        },
        index=sessions,
    )
    frame = pd.DataFrame(
        {"entry_date": [sessions[1]], "exit_date": [sessions[21]]}
    )
    result = add_spy_forward_return(frame, spy)
    assert result.loc[0, "spy_forward_return_20d"] == 121 / 101 - 1


def test_reference_accounting_charges_each_side() -> None:
    frame = pd.DataFrame(
        {
            "signal_date": [pd.Timestamp("2025-01-03")] * 2,
            "forward_return_20d": [0.10, 0.0],
        }
    )
    result = _account_reference(frame, "forward_return_20d", cost_bps=10)
    gross = 0.05
    expected = 0.25 * gross - 0.25 * 0.001 - 0.25 * (1 + gross) * 0.001
    assert result.loc[0, "net_total_capital_pnl"] == expected


def test_exclusions_and_nonoverlap_diagnostics_are_explicit() -> None:
    audited = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2025-01-03"] * 3),
            "eligible": [False, True, True],
            "exclusion_reason": ["missing_price_history", None, None],
            "outcome_available": [False, False, True],
            "outcome_exclusion_reason": [None, "missing_scheduled_exit_open", None],
        }
    )
    exclusions = build_exclusion_report(audited)
    assert set(exclusions["stage"]) == {"eligibility", "outcome"}

    comparison = pd.DataFrame(
        {
            "signal_date": ["2025-01-03"] * 10,
            "ticker": [f"T{i}" for i in range(10)],
            "model": list(range(10)),
            "momentum": list(reversed(range(10))),
            "forward_return_20d": [value / 100 for value in range(10)],
        }
    )
    overlap, gap = _top_decile_comparison(comparison, "model", "momentum")
    assert overlap == 0.0
    assert gap == 0.09


def test_outcome_coverage_cannot_fail_signal_time_eligibility_gate(tmp_path) -> None:
    signal_date = pd.Timestamp("2025-01-03")
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "start_date": [pd.Timestamp("2020-01-01")] * 2,
            "end_date": [pd.NaT, pd.NaT],
        }
    )
    dataset = pd.DataFrame(
        {
            "signal_date": [signal_date] * 2,
            "ticker": ["A", "B"],
            "outcome_available": [False, False],
        }
    )
    config = ResearchConfig(
        membership_path=tmp_path / "membership.csv",
        ohlcv_cache_dir=tmp_path,
        minimum_eligibility_coverage=0.9,
        minimum_outcome_coverage=0.95,
    )

    report = build_coverage_report(
        dataset, intervals, pd.DatetimeIndex([signal_date]), config
    )

    assert bool(report.loc[0, "eligibility_gate_passed"])
    assert not bool(report.loc[0, "outcome_audit_passed"])


def test_report_and_notebook_artifacts_are_self_contained(tmp_path) -> None:
    report = write_html_report(
        tmp_path / "report.html",
        summary={"signal_dates": 2, "conclusion": "Negative results remain valid."},
        model_metrics=pd.DataFrame({"model": ["xgb"], "mean_ic": [0.01]}),
        coverage=pd.DataFrame({"signal_date": ["2025-01-03"], "gate_passed": [True]}),
        limitations=["Coverage-restricted."],
    )
    text = report.read_text(encoding="utf-8")
    assert "Negative results remain valid" in text
    assert "Coverage-restricted" in text

    notebook = write_research_notebook(tmp_path / "walkthrough.ipynb")
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert len(payload["cells"]) >= 6


def test_public_config_payload_removes_machine_specific_paths(tmp_path) -> None:
    config = ResearchConfig(
        membership_path=tmp_path / "membership.csv",
        ohlcv_cache_dir=tmp_path / "private-cache",
    )

    payload = public_config_payload(config)

    assert payload["membership_path"] == "membership.csv"
    assert payload["ohlcv_cache_dir"] == "<local-ohlcv-cache>"
    assert str(tmp_path) not in str(payload)
