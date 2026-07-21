from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def write_research_notebook(path: Path) -> Path:
    """Create an explanatory notebook that reads pipeline artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Leakage-Aware Cross-Sectional Ranking\n\n"
            "This notebook is a guided inspection layer. Core data, model, and portfolio logic lives in tested package modules."
        ),
        nbf.v4.new_markdown_cell(
            "## Research contract\n\n"
            "Features are cut off at signal-date close, entry is next-session open, and exit is the twentieth-session open after entry. "
            "The primary question is whether XGBoost adds reliable ranking information beyond momentum, not whether an equity curve looks attractive."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n\n"
            "OUTPUT = Path('../outputs/latest')\n"
            "summary = json.loads((OUTPUT / 'summary.json').read_text())\n"
            "metrics = pd.read_csv(OUTPUT / 'model_metrics.csv')\n"
            "coverage = pd.read_csv(OUTPUT / 'coverage.csv')\n"
            "summary"
        ),
        nbf.v4.new_markdown_cell("## Coverage before performance\nA model result is not interpreted until universe and outcome coverage are visible."),
        nbf.v4.new_code_cell("coverage"),
        nbf.v4.new_markdown_cell("## Signal quality and fair baselines\nRank IC is computed within each date before aggregation through time."),
        nbf.v4.new_code_cell("metrics"),
        nbf.v4.new_markdown_cell(
            "## Interview checkpoint\n\n"
            "Explain one sample end to end: membership, feature cutoff, entry, label, prediction, fixed cohort weight, costs, and exit. "
            "Then explain why a negative XGBoost result can still be a valid research outcome."
        ),
    ]
    nbf.write(nb, path)
    return path
