"""Attention factor construction.

The signal is an *abnormal attention index* (AAI) inspired by the Abnormal
Search Volume Index of Da, Engelberg & Gao (2011, "In Search of Attention"),
applied to Wikipedia pageviews instead of Google search:

    L_t   = log(pageviews_t)
    AAI_t = L_t - median(L_{t-lookback .. t-1})

i.e. how far this month's (log) attention sits above its own recent baseline.
The baseline uses only *strictly prior* months, so the signal at month-end t is
computable from information available at t — no look-ahead.

Cross-sectionally we z-score AAI each month, giving a comparable "attention
surprise" score across names. The economic prior (Da et al.) is that abnormal
retail attention pushes prices temporarily above fundamentals, so high-attention
names subsequently *under*-perform — a contrarian factor. The backtest applies
that sign explicitly via its ``direction`` argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def abnormal_attention(
    views: pd.DataFrame,
    lookback: int = 12,
    min_history: int = 6,
) -> pd.DataFrame:
    """Abnormal attention index per ticker (no look-ahead).

    Parameters
    ----------
    views : monthly pageviews, columns=tickers, index=month-start.
    lookback : window (months) for the attention baseline.
    min_history : minimum prior months required to emit a value.
    """
    log_views = np.log(views.clip(lower=1.0))
    baseline = log_views.shift(1).rolling(lookback, min_periods=min_history).median()
    return log_views - baseline


def cross_sectional_zscore(df: pd.DataFrame, winsor: float = 3.0) -> pd.DataFrame:
    """Z-score each row across tickers, winsorising at ``±winsor`` sigma.

    Rows are de-meaned and scaled by their own cross-sectional std (population),
    ignoring NaNs. Months with fewer than 2 valid names yield all-NaN.
    """
    mu = df.mean(axis=1)
    sigma = df.std(axis=1, ddof=0)
    z = df.sub(mu, axis=0).div(sigma.replace(0.0, np.nan), axis=0)
    valid = df.notna().sum(axis=1) >= 2
    z = z.where(valid, other=np.nan)
    if winsor:
        z = z.clip(lower=-winsor, upper=winsor)
    return z


def attention_score(
    views: pd.DataFrame,
    lookback: int = 12,
    min_history: int = 6,
    winsor: float = 3.0,
) -> pd.DataFrame:
    """End-to-end factor score: cross-sectional z-score of abnormal attention.

    Positive score = more attention than this name's own recent norm, relative
    to peers this month.
    """
    aai = abnormal_attention(views, lookback=lookback, min_history=min_history)
    return cross_sectional_zscore(aai, winsor=winsor)
