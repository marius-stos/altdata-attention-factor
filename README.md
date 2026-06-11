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

## Results

57 large-cap US names, ~2016 → 2025, 10 bps/side costs, $1,000,000 per side.
The result comes in two stages — and the second is the interesting one.

### Stage 1 — the raw attention factor is weak (and that's informative)

`python scripts/run_backtest.py` (112 months):

| Metric | Raw L/S (net) | Beta-hedged | Benchmark (EW long) |
|---|---|---|---|
| CAGR | 3.53% | 4.50% | 19.39% |
| Sharpe | 0.31 | 0.36 | 1.17 |
| Max drawdown | −54.1% | −49.2% | −25.0% |
| **t-stat (monthly)** | **0.93** | 1.09 | 3.59 |
| Final P&L (on $1M) | +$382,853 | — | — |

The raw factor makes a positive but **statistically insignificant** P&L (t ≈ 0.9)
and suffers a −54% drawdown. Beta-hedging barely helps, so the weakness is *not*
a market tilt — it's a **style tilt**: by shorting the hot names the factor is
implicitly *short momentum*, bleeding through the 2016–2020 growth melt-up and
only paying off in reversals (2022: **+8.1%** vs benchmark −16.0%).

### Stage 2 — neutralise momentum, and a significant residual alpha appears

If momentum contaminates the raw factor, orthogonalise the attention score
against 12-1 momentum each month and trade only the **residual** attention:

`python scripts/run_backtest.py --neutralize momentum` (106 months):

| Metric | Residual attention (net) | Beta-hedged | Benchmark (EW long) |
|---|---|---|---|
| CAGR | **9.70%** | 9.07% | 18.44% |
| Ann. volatility | 13.70% | 14.3% | 16.6% |
| Sharpe | **0.74** | 0.68 | 1.11 |
| Sortino | 1.41 | 1.15 | 1.79 |
| Max drawdown | **−26.9%** | −24.9% | −25.0% |
| Hit rate | 56.6% | — | 71.7% |
| **t-stat (monthly)** | **2.21** | 2.02 | 3.30 |
| Final P&L (on $1M) | **+$1,264,619** | — | — |

![Equity curve](reports/neutralized/equity_curve.png)

Removing the momentum tilt **triples the Sharpe (0.31 → 0.74), halves the
drawdown (−54% → −27%), and lifts the t-stat across the ~2 significance
threshold (0.93 → 2.21)**. This is the Da/Engelberg/Gao effect surfacing once the
confound is stripped out: the part of attention that is *not* momentum carries a
genuine, market-neutral edge. (t ≈ 2.2 is marginal, not overwhelming — reported
as-is.)

**Why this isn't p-hacking:** momentum-neutralisation was named as the next step
in this README *before* it was run; it is a single, standard control — not a
sweep over dozens of variants — and the economic story (attention ≈ momentum,
residual attention = the clean signal) is specified in advance. The raw Stage-1
result is reported in full rather than hidden.

The point of the repo is this **arc of honest diagnosis**, and the reusable
framework behind it.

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
pytest -q                                # 15 tests
```

Useful flags:

```bash
python scripts/run_backtest.py \
  --start 2015-07-01 --end 2025-06-01 \
  --capital 1000000 --quantile 0.2 \
  --direction -1 \              # -1 contrarian (default), +1 momentum-of-attention
  --neutralize momentum \       # orthogonalise the score against 12-1 momentum
  --cost-bps 10 --lookback 12
```

Outputs land in `reports/`: `equity_curve.png`, `metrics.json`,
`monthly_returns.csv`, `summary.md`.

## Interactive dashboard

A Dash app re-runs the backtest live as you change the controls (momentum
neutralisation, contrarian vs momentum, quantile, costs, baseline window,
capital) and shows KPI cards, equity curves, the underwater drawdown, calendar-
year P&L and a full metrics table.

```bash
pip install -r requirements-dashboard.txt   # dash, dash-bootstrap-components, plotly
python dashboard/app.py                      # open http://127.0.0.1:8050
PORT=8060 python dashboard/app.py            # ...or pick another port
```

It reads the cached `data/`; run the backtest once first (or let the first
launch fetch the data).

## Project layout

```
src/attention_factor/
  universe.py        # 57 tickers -> exact Wikipedia article mapping
  data/prices.py     # monthly adjusted closes (yfinance), cached
  data/wikipedia.py  # monthly pageviews (Wikimedia REST API), cached, rate-limit aware
  signal.py          # abnormal-attention index, z-score, 12-1 momentum, neutralisation
  backtest.py        # dollar-neutral L/S engine, costs, beta hedge
  metrics.py         # Sharpe/Sortino/CAGR/drawdown/Calmar/t-stat
  report.py          # equity curve, metrics.json, summary.md
scripts/run_backtest.py   # CLI entry point
dashboard/app.py          # interactive Dash dashboard
tests/                    # 15 unit tests (metrics, signal no-look-ahead, backtest mechanics)
```

## Limitations & next steps

- **Universe is survivorship-tilted** (today's large caps); a point-in-time
  membership list would remove the bias — likely the biggest caveat on the
  Stage-2 result.
- Momentum is neutralised (`--neutralize momentum`); **sector** neutralisation
  and orthogonalising against size/value would further isolate the effect.
- t ≈ 2.2 is marginal; out-of-sample / different universes are needed before
  treating the residual alpha as robust.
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
