"""World Cup 2026 JEPA football world-model scaffold."""

import sys

if sys.version_info < (3, 11):
    raise RuntimeError(
        "worldcup-jepa requires Python 3.11 or newer. "
        "Use the project virtual environment and run commands as `python -m ...` "
        "if your shell is picking up a system interpreter."
    )

__all__ = ["__version__"]

__version__ = "0.1.0"
