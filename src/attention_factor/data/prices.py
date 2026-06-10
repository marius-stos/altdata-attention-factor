"""Price loader: monthly total-return prices from Yahoo Finance via yfinance.

``auto_adjust=True`` gives split- and dividend-adjusted closes, so month-over-
month percentage changes are total returns. Results are cached to a single
parquet/CSV so the backtest is reproducible offline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: str | Path = "data/prices",
) -> pd.DataFrame:
    """Return a wide DataFrame of monthly adjusted closes (index=month-start).

    Cached to ``cache_dir/prices.csv``; delete it to force a refetch.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "prices.csv"

    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.dropna(how="all").sort_index()
    # Normalise the monthly index to month-start to match the pageviews index.
    close.index = close.index.to_period("M").to_timestamp()
    close.to_csv(cache)
    return close


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Month-over-month total returns from adjusted closes."""
    return prices.pct_change()
