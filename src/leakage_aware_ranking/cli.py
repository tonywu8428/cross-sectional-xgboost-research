from __future__ import annotations

import argparse
from pathlib import Path

from .config import ResearchConfig
from .pipeline import run_research


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="larank",
        description="Leakage-aware cross-sectional XGBoost research pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run the frozen v1 workflow on a local cache.")
    run.add_argument("--membership", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, default=Path("outputs/latest"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        artifacts = run_research(
            ResearchConfig(
                membership_path=args.membership,
                ohlcv_cache_dir=args.cache_dir,
            ),
            args.output_dir,
        )
        for name, path in artifacts.items():
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()
