"""CLI entry point to rebuild, verify, swap, preview, and pack the ISIC 2019 320x320 raw dataset."""

from __future__ import annotations

from src.data.build_isic320_raw import main

if __name__ == "__main__":
    raise SystemExit(main())
