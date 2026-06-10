import numpy as np
import pandas as pd

from attention_factor.backtest import run_backtest


def _panel(n_tickers=12, n_months=36, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    cols = [f"T{i}" for i in range(n_tickers)]
    score = pd.DataFrame(rng.standard_normal((n_months, n_tickers)), index=idx, columns=cols)
    return score, idx, cols


def test_weights_are_dollar_neutral():
    score, *_ = _panel()
    returns = -0.1 * score.shift(1)  # arbitrary; only NaN pattern matters for weights
    res = run_backtest(score, returns, quantile=0.2, direction=-1)
    invested = res.weights.abs().sum(axis=1) > 0
    sums = res.weights[invested].sum(axis=1)
    assert np.allclose(sums.values, 0.0, atol=1e-12)


def test_no_lookahead_weights_ignore_return_values():
    score, *_ = _panel()
    r1 = -0.1 * score.shift(1)
    r2 = r1 * 5.0  # same NaN pattern, different values
    w1 = run_backtest(score, r1, direction=-1).weights
    w2 = run_backtest(score, r2, direction=-1).weights
    pd.testing.assert_frame_equal(w1, w2)


def test_contrarian_beats_momentum_when_attention_mean_reverts():
    # Engineer returns that are the negative of last month's score: high-attention
    # names fall, low-attention names rise. Contrarian (-1) should profit; the
    # momentum sign (+1) should lose.
    score, *_ = _panel(seed=42)
    returns = -0.1 * score.shift(1)
    contrarian = run_backtest(score, returns, direction=-1, cost_bps=0).net.mean()
    momentum = run_backtest(score, returns, direction=1, cost_bps=0).net.mean()
    assert contrarian > 0 > momentum


def test_costs_reduce_returns():
    score, *_ = _panel()
    returns = -0.1 * score.shift(1)
    free = run_backtest(score, returns, direction=-1, cost_bps=0).net.sum()
    costly = run_backtest(score, returns, direction=-1, cost_bps=50).net.sum()
    assert costly < free
