"""Run a single CoreX profiler or binary inspection tool on RMSNorm."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _diagnose import main

    main("corex")
