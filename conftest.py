"""Root conftest.py — adds the workspace root to sys.path so rfq_agent is importable."""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
