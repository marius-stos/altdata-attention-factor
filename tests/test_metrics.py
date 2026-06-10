import numpy as np
import pandas as pd

from attention_factor import metrics


def _series(vals):
    idx = pd.date_range("2020-01-01", periods=len(vals), freq="MS")
    return pd.Series(vals, index=idx, dtype=float)


def test_equity_curve_compounds():
    r = _series([0.1, 0.1, -0.5])
    eq = metrics.equity_curve(r, start_value=100.0)
    assert np.isclose(eq.iloc[-1], 100 * 1.1 * 1.1 * 0.5)


def test_max_drawdown_is_negative_and_correct():
    r = _series([0.5, -0.5, 0.0])  # 1.5 then 0.75 -> -50% from peak
    assert np.isclose(metrics.max_drawdown(r), -0.5)


def test_sharpe_sign_and_zero_vol():
    assert np.isnan(metrics.sharpe(_series([0.0] * 12)))  # exactly zero variance -> nan
    assert metrics.sharpe(_series([0.02, 0.01, 0.03, 0.015])) > 0  # positive mean -> positive
    assert metrics.sharpe(_series([-0.02, -0.01, -0.03, -0.015])) < 0


def test_cagr_matches_total_growth():
    r = _series([0.0] * 12)
    assert np.isclose(metrics.cagr(r), 0.0)
    r2 = _series([0.05] * 12)  # one year
    assert np.isclose(metrics.cagr(r2), (1.05 ** 12) - 1, rtol=1e-6)


def test_summary_keys():
    s = metrics.summary(_series([0.01, -0.02, 0.03, 0.0, 0.02]))
    for k in ("sharpe", "cagr", "max_drawdown", "hit_rate", "t_stat", "ann_vol"):
        assert k in s
