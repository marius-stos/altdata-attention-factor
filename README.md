# altdata-attention-factor

A small, reproducible **alternative-data equity research framework**. It tests a
single hypothesis end-to-end, with real data and an honest P&L:

> **Does public attention to a company — proxied by monthly Wikipedia
> pageviews — predict its stock's cross-sectional return?**

The pipeline pulls free data (Yahoo Finance prices + the Wikimedia pageviews
API), builds an *abnormal attention* factor, runs a dollar-neutral long/short
backtest with transaction costs and a market-beta hedge, and writes a full
performance report. No API keys, no paid data.

## The idea

Da, Engelberg & Gao (2011, *In Search of Attention*) show that retail attention
spikes push prices temporarily above fundamentals, so high-attention names tend
to **underperform** afterwards. We rebuild that signal from Wikipedia instead of
Google search and test it as a monthly, low-turnover factor:

```
L_t   = log(pageviews_t)
AAI_t = L_t − median(L_{t−12 .. t−1})        # abnormal attention, no look-ahead
score = cross-sectional z-score of AAI each month
```

Each month we go **long the lowest-attention quintile, short the highest**
(`direction = −1`, contrarian), equal-weighted and dollar-neutral, hold one
month, rebalance.

## Results (honest)

57 large-cap US names, **2016-02 → 2025-05** (112 months), 10 bps/side costs,
$1,000,000 per side. Reproduce with `python scripts/run_backtest.py`.

| Metric | Strategy (net) | Beta-hedged | Benchmark (EW long-only) |
|---|---|---|---|
| CAGR | 3.53% | 4.50% | 19.39% |
| Ann. volatility | 15.07% | 15.8% | 16.32% |
| Sharpe | 0.31 | 0.36 | 1.17 |
| Max drawdown | −54.1% | −49.2% | −25.0% |
| Hit rate | 54.5% | — | 72.3% |
| **t-stat (monthly)** | **0.93** | **1.09** | 3.59 |
| Final P&L (on $1M) | **+$382,853** | — | — |

![Equity curve](reports/equity_curve.png)

**What this actually says.** The factor *does* generate a positive cumulative
P&L (+38% / +$383k), but it is **not statistically significant** (t ≈ 0.9, well
below the ~2 bar) and it badly trails simply owning the universe. Beta-hedging
barely moves the needle, so the weakness is not a market tilt — it is a **style
tilt**. By construction the strategy is *short the hot names*, so it behaves like
a short-momentum / anti-bubble sleeve:

| Year | Strategy | Benchmark | |
|---|---|---|---|
| 2016–2020 | losing every year | strong bull | bleeds in the growth melt-up |
| 2022 | **+8.1%** | −16.0% | pays off when high-flyers crash |
| 2025 (YTD) | **+16.9%** | +3.0% | same pattern |

That is a genuine, interpretable finding — and exactly the kind of result a
rigorous backtest should surface rather than hide. The point of this repo is the
**framework and the methodology**, not a cherry-picked Sharpe.

## Methodology notes (why the P&L is trustworthy)

- **No look-ahead.** The attention baseline uses only strictly prior months;
  weights set at month-end *t* earn month *t+1* returns. Guarded by unit tests
  (`tests/test_signal.py`, `tests/test_backtest.py`).
- **Total-return prices.** `yfinance auto_adjust=True` → split/dividend-adjusted.
- **Transaction costs** charged on traded notional at every rebalance.
- **Beta hedge** estimated on a trailing 24-month window (ex-ante only).
- **Reproducible.** All data is cached under `data/` on first run.
- **Not overfit.** A single, pre-specified configuration is reported — no
  parameter sweep was run to maximise the headline number.

## Install & run

```bash
pip install -r requirements.txt          # pandas, numpy, yfinance, requests, matplotlib
python scripts/run_backtest.py           # fetches data (cached), writes reports/
pytest -q                                # 13 tests
```

Useful flags:

```bash
python scripts/run_backtest.py \
  --start 2015-07-01 --end 2025-06-01 \
  --capital 1000000 --quantile 0.2 \
  --direction -1 \      # -1 contrarian (default), +1 momentum-of-attention
  --cost-bps 10 --lookback 12
```

Outputs land in `reports/`: `equity_curve.png`, `metrics.json`,
`monthly_returns.csv`, `summary.md`.

## Project layout

```
src/attention_factor/
  universe.py        # 57 tickers -> exact Wikipedia article mapping
  data/prices.py     # monthly adjusted closes (yfinance), cached
  data/wikipedia.py  # monthly pageviews (Wikimedia REST API), cached, rate-limit aware
  signal.py          # abnormal-attention index + cross-sectional z-score
  backtest.py        # dollar-neutral L/S engine, costs, beta hedge
  metrics.py         # Sharpe/Sortino/CAGR/drawdown/Calmar/t-stat
  report.py          # equity curve, metrics.json, summary.md
scripts/run_backtest.py
tests/               # 13 unit tests (metrics, signal no-look-ahead, backtest mechanics)
```

## Limitations & next steps

- **Universe is survivorship-tilted** (today's large caps); a point-in-time
  membership list would remove the bias.
- The signal is **not momentum/sector-neutralised** — orthogonalising attention
  against a 12-1 momentum factor is the obvious next test to see if any
  *residual* attention alpha survives.
- Wikipedia traffic mixes investor and general-public interest; desktop-vs-mobile
  splits or edit activity may carry cleaner signal.
- Monthly horizon may be too slow for an attention effect documented at weekly
  frequency.

## References & data

- Da, Engelberg, Gao (2011), *In Search of Attention*, **Journal of Finance**.
- Moat et al. (2013), *Quantifying Wikipedia Usage Patterns Before Stock Market
  Moves*, **Scientific Reports**.
- Prices: [Yahoo Finance](https://finance.yahoo.com) via `yfinance`.
- Attention: [Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/).

## Disclaimer

Research and educational use only. Not investment advice. Past (back-tested)
performance does not guarantee future results.

## License

MIT — see [LICENSE](LICENSE).
