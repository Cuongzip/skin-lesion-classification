"""CLI entrypoint for `python -m src.evaluation.error_analysis`."""

from __future__ import annotations

from src.evaluation.error_analysis.analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
