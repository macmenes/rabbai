"""Entry point for `python -m rabbai` — runs the web UI.

The terminal interface is `python -m rabbai.cli` (or just `rabbi`).
"""

import sys

from . import main

if __name__ == "__main__":
    sys.exit(main() or 0)
