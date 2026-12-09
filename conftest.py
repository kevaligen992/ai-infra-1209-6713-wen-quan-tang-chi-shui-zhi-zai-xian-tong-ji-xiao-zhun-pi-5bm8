"""Pytest bootstrap: make the src-layout package importable without PYTHONPATH.

The documented invocation is ``PYTHONPATH=src python3 -m unittest discover``; this
conftest additionally lets plain ``pytest`` run from the repository root resolve the
package. It is harmless when PYTHONPATH is already configured.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
