"""Performance metrics for monthly return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12


def equity_curve(returns: pd.Series, start_value: float = 1.0) -> pd.Series:
    """Compounded equity curve from a return series."""
    return start_value * (1.0 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    eq = equity_curve(returns)
    return float((eq / eq.cummax() - 1.0).min())


def sharpe(returns: pd.Series, rf_annual: float = 0.0) -> float:
    """Annualised Sharpe ratio (monthly data, zero rf by default)."""
    excess = returns - rf_annual / PERIODS_PER_YEAR
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(PERIODS_PER_YEAR))


def sortino(returns: pd.Series, rf_annual: float = 0.0) -> float:
    """Annualised Sortino ratio (downside deviation in the denominator)."""
    excess = returns - rf_annual / PERIODS_PER_YEAR
    downside = excess[excess < 0].std(ddof=1)
    if downside == 0 or np.isnan(downside):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(PERIODS_PER_YEAR))


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    eq = equity_curve(returns)
    years = len(returns) / PERIODS_PER_YEAR
    if years <= 0 or eq.iloc[-1] <= 0:
        return float("nan")
    return float(eq.iloc[-1] ** (1.0 / years) - 1.0)


def t_stat(returns: pd.Series) -> float:
    """t-statistic of the mean monthly return (is the edge distinguishable from 0?)."""
    n = returns.notna().sum()
    sd = returns.std(ddof=1)
    if n < 2 or sd == 0 or np.isnan(sd):
        return float("nan")
    return float(returns.mean() / (sd / np.sqrt(n)))


def summary(returns: pd.Series, turnover: pd.Series | None = None) -> dict:
    """Bundle the headline statistics for a monthly return series."""
    ann_vol = float(returns.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))
    mdd = max_drawdown(returns)
    cg = cagr(returns)
    out = {
        "n_months": int(returns.notna().sum()),
        "total_return": float((1.0 + returns).prod() - 1.0),
        "cagr": cg,
        "ann_vol": ann_vol,
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": mdd,
        "calmar": float(cg / abs(mdd)) if mdd < 0 else float("nan"),
        "hit_rate": float((returns > 0).mean()),
        "t_stat": t_stat(returns),
    }
    if turnover is not None:
        out["avg_monthly_turnover"] = float(turnover.mean())
    return out
