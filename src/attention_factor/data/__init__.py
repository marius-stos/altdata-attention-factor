"""Data loaders: prices (yfinance) and Wikipedia pageviews (Wikimedia REST API)."""

from __future__ import annotations

from .prices import load_prices, monthly_returns  # noqa: F401
from .wikipedia import load_pageviews  # noqa: F401
