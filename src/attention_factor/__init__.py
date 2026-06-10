"""Wikipedia attention factor: an alternative-data equity strategy.

Public attention to a company — proxied by monthly Wikipedia pageviews — is used
as a cross-sectional signal. See the module docstrings for methodology.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import backtest, metrics, signal, universe  # noqa: F401
