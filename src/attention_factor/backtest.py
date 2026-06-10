"""Cross-sectional long/short backtest of the attention factor.

Each month-end we rank the universe by the attention score, go long one tail and
short the other (dollar-neutral, equal-weighted), hold for one month, and
rebalance. Weights are normalised so the long leg sums to +1 and the short leg
to -1; the monthly strategy return is then the long-short *spread*

    r_t = sum_i w_{t-1,i} * ret_{t,i}

i.e. weights set at the end of month t-1 earn month-t returns — no look-ahead.
Transaction costs are charged on traded notional at each rebalance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    panel: pd.DataFrame          # per-month: gross/net/cost/turnover/n_long/n_short/benchmark
    weights: pd.DataFrame        # signal-month target weights (tickers in columns)
    params: dict

    @property
    def net(self) -> pd.Series:
        return self.panel["net"]

    @property
    def benchmark(self) -> pd.Series:
        return self.panel["benchmark"]


def _month_weights(
    scores_row: pd.Series,
    tradable: pd.Series,
    quantile: float,
    direction: int,
) -> pd.Series:
    """Target weights for one month: long/short the tails of the score."""
    s = scores_row.dropna()
    s = s[tradable.reindex(s.index, fill_value=False)]
    w = pd.Series(0.0, index=scores_row.index)
    if len(s) < 4:  # need enough names to form two non-trivial tails
        return w
    eff = direction * s
    k = max(1, int(round(len(eff) * quantile)))
    ranked = eff.sort_values()
    short_names = ranked.index[:k]
    long_names = ranked.index[-k:]
    w[long_names] = 1.0 / k
    w[short_names] = -1.0 / k
    return w


def _rolling_beta(strat: pd.Series, bench: pd.Series, window: int) -> pd.Series:
    """Trailing OLS beta of ``strat`` on ``bench`` (shifted to use only past data)."""
    cov = strat.rolling(window).cov(bench)
    var = bench.rolling(window).var()
    return (cov / var).shift(1)


def run_backtest(
    score: pd.DataFrame,
    returns: pd.DataFrame,
    quantile: float = 0.2,
    direction: int = -1,
    cost_bps: float = 10.0,
    beta_window: int = 24,
) -> BacktestResult:
    """Run the long/short backtest.

    Parameters
    ----------
    score : monthly factor scores (columns=tickers), aligned to ``returns``.
    returns : monthly total returns (columns=tickers).
    quantile : tail fraction for each leg (0.2 = quintiles).
    direction : +1 momentum-of-attention, -1 contrarian (default, per Da et al.).
    cost_bps : one-way transaction cost in basis points of traded notional.
    beta_window : trailing months to estimate the market beta hedge.
    """
    cols = returns.columns
    score = score.reindex(columns=cols)
    next_ret_exists = returns.shift(-1).notna()  # is month-(t+1) return available at t?

    weights = pd.DataFrame(0.0, index=returns.index, columns=cols)
    for t in score.index:
        if t not in next_ret_exists.index:
            continue
        weights.loc[t] = _month_weights(
            score.loc[t], next_ret_exists.loc[t], quantile, direction
        )

    held = weights.shift(1)                       # weights earning this month's return
    ret_filled = returns.fillna(0.0)              # zero-weight names never contribute
    gross = (held * ret_filled).sum(axis=1)

    traded = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = (cost_bps / 1e4) * traded
    cost_realized = cost.shift(1).fillna(0.0)     # cost hits the month the trade is held
    net = gross - cost_realized

    n_long = (weights > 0).sum(axis=1).shift(1)
    n_short = (weights < 0).sum(axis=1).shift(1)
    turnover = traded.shift(1).fillna(0.0)
    benchmark = returns.mean(axis=1)              # equal-weight long-only universe

    # Market-beta hedge: remove the strategy's trailing exposure to the universe
    # benchmark, isolating the attention alpha from any unintended beta tilt.
    beta = _rolling_beta(net, benchmark, beta_window)
    net_hedged = net - beta.fillna(0.0) * benchmark

    panel = pd.DataFrame(
        {
            "gross": gross,
            "net": net,
            "net_hedged": net_hedged,
            "beta": beta,
            "cost": cost_realized,
            "turnover": turnover,
            "n_long": n_long,
            "n_short": n_short,
            "benchmark": benchmark,
        }
    )
    # Keep only months where the strategy is actually invested.
    invested = held.abs().sum(axis=1) > 0
    panel = panel[invested].dropna(subset=["net"])

    params = dict(
        quantile=quantile, direction=direction, cost_bps=cost_bps, beta_window=beta_window
    )
    return BacktestResult(panel=panel, weights=weights, params=params)
