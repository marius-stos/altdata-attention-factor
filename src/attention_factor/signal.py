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


def momentum_12_1(prices: pd.DataFrame) -> pd.DataFrame:
    """Classic 12-1 momentum: return from 12 months ago to 1 month ago.

    The most recent month is skipped to avoid contaminating momentum with
    short-term reversal. Computable at month-end t with no look-ahead.
    """
    return prices.shift(1) / prices.shift(12) - 1.0


def neutralize(score: pd.DataFrame, control: pd.DataFrame, winsor: float = 3.0) -> pd.DataFrame:
    """Cross-sectionally orthogonalise ``score`` against a ``control`` factor.

    Each month we regress the score on the control across names (with an
    implicit intercept) and keep the residual, then re-z-score it. The result is
    the part of the attention signal that is *not* explained by the control —
    e.g. residual attention after removing momentum. No look-ahead: every month
    uses only that month's cross-section.
    """
    control = control.reindex(columns=score.columns)
    rows: dict[pd.Timestamp, pd.Series] = {}
    for t in score.index:
        s = score.loc[t]
        c = control.loc[t] if t in control.index else pd.Series(np.nan, index=score.columns)
        mask = s.notna() & c.notna()
        out = pd.Series(np.nan, index=score.columns)
        if mask.sum() >= 4:
            sd = s[mask] - s[mask].mean()
            cd = c[mask] - c[mask].mean()
            var = float((cd**2).sum())
            beta = float((cd * sd).sum() / var) if var > 0 else 0.0
            out[mask] = sd - beta * cd
        rows[t] = out
    resid = pd.DataFrame(rows).T.reindex(columns=score.columns)
    return cross_sectional_zscore(resid, winsor=winsor)
