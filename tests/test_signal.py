import numpy as np
import pandas as pd

from attention_factor import signal


def _frame(data):
    idx = pd.date_range("2018-01-01", periods=len(next(iter(data.values()))), freq="MS")
    return pd.DataFrame(data, index=idx)


def test_abnormal_attention_no_lookahead():
    # The baseline uses only strictly-prior months, so the AAI at time t must not
    # change when a *future* value changes.
    base = {"A": list(range(1, 25))}
    f1 = _frame({"A": [float(x) for x in base["A"]]})
    f2 = f1.copy()
    f2.iloc[-1, 0] = 9999.0  # perturb only the last month
    aai1 = signal.abnormal_attention(f1, lookback=6, min_history=3)
    aai2 = signal.abnormal_attention(f2, lookback=6, min_history=3)
    # All but the last row are identical (future change doesn't leak backwards).
    pd.testing.assert_series_equal(aai1["A"].iloc[:-1], aai2["A"].iloc[:-1])


def test_abnormal_attention_warmup_is_nan():
    f = _frame({"A": [10.0] * 12, "B": [20.0] * 12})
    aai = signal.abnormal_attention(f, lookback=6, min_history=4)
    assert aai.iloc[0].isna().all()  # no prior history at t0


def test_cross_sectional_zscore_standardised():
    f = _frame({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [5.0, 6.0], "D": [7.0, 8.0]})
    z = signal.cross_sectional_zscore(f, winsor=0)
    assert np.allclose(z.mean(axis=1).values, 0.0, atol=1e-12)
    assert np.allclose(z.std(axis=1, ddof=0).values, 1.0, atol=1e-9)


def test_zscore_requires_two_names():
    f = _frame({"A": [1.0, np.nan], "B": [np.nan, np.nan]})
    z = signal.cross_sectional_zscore(f)
    assert z.iloc[0].isna().all()  # only one valid name -> all NaN
