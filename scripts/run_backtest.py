#!/usr/bin/env python3
"""Run the Wikipedia attention factor backtest end-to-end.

Fetches (and caches) monthly prices and Wikipedia pageviews for the universe,
builds the attention score, runs the long/short backtest, and writes a report.

Example
-------
    python scripts/run_backtest.py --start 2015-07-01 --end 2025-06-01 \
        --capital 1000000 --quantile 0.2 --cost-bps 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attention_factor import signal, universe  # noqa: E402
from attention_factor.backtest import run_backtest  # noqa: E402
from attention_factor.data import load_pageviews, load_prices, monthly_returns  # noqa: E402
from attention_factor.report import write_reports  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2015-07-01")
    p.add_argument("--end", default="2025-06-01")
    p.add_argument("--capital", type=float, default=1_000_000.0,
                   help="Notional per side (long = short).")
    p.add_argument("--quantile", type=float, default=0.2,
                   help="Tail fraction per leg (0.2 = quintiles).")
    p.add_argument("--direction", type=int, choices=(-1, 1), default=-1,
                   help="-1 contrarian (default), +1 momentum-of-attention.")
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--lookback", type=int, default=12,
                   help="Attention-baseline window in months.")
    p.add_argument("--neutralize", choices=("none", "momentum"), default="none",
                   help="Orthogonalise the attention score against 12-1 momentum.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="reports")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)

    tickers = universe.tickers()
    articles = {t: universe.article(t) for t in tickers}

    print(f"[1/4] Loading prices for {len(tickers)} tickers ...")
    prices = load_prices(tickers, args.start, args.end, cache_dir=data_dir / "prices")
    rets = monthly_returns(prices)

    print(f"[2/4] Loading Wikipedia pageviews for {len(articles)} articles ...")
    views = load_pageviews(articles, args.start, args.end, cache_dir=data_dir / "wiki")

    # Align both panels to a common ticker set and monthly index.
    common = sorted(set(rets.columns) & set(views.columns))
    idx = rets.index.union(views.index)
    rets = rets.reindex(index=idx, columns=common)
    views = views.reindex(index=idx, columns=common)
    print(f"      aligned universe: {len(common)} tickers, {len(idx)} months")

    print("[3/4] Building attention score and running backtest ...")
    score = signal.attention_score(views, lookback=args.lookback)
    if args.neutralize == "momentum":
        mom = signal.momentum_12_1(prices.reindex(index=idx, columns=common))
        score = signal.neutralize(score, mom)
        print("      score orthogonalised against 12-1 momentum")
    result = run_backtest(
        score, rets,
        quantile=args.quantile,
        direction=args.direction,
        cost_bps=args.cost_bps,
    )

    print("[4/4] Writing reports ...")
    payload = write_reports(result, capital=args.capital, out_dir=args.out_dir)

    s = payload["strategy_net"]
    h = payload["strategy_beta_hedged"]
    print("\n=== Attention L/S (net of costs) ===")
    print(f"  Period       : {payload['period']['start']} -> {payload['period']['end']} "
          f"({s['n_months']} months)")
    print(f"  Final P&L    : {payload['final_pnl']:,.0f}  on {payload['capital']:,.0f} capital")
    print(f"  CAGR         : {s['cagr'] * 100:.2f}%")
    print(f"  Ann. vol     : {s['ann_vol'] * 100:.2f}%")
    print(f"  Sharpe       : {s['sharpe']:.2f}   (beta-hedged: {h['sharpe']:.2f})")
    print(f"  Max drawdown : {s['max_drawdown'] * 100:.2f}%   "
          f"(beta-hedged: {h['max_drawdown'] * 100:.2f}%)")
    print(f"  t-stat       : {s['t_stat']:.2f}   (beta-hedged: {h['t_stat']:.2f})")
    print(f"\nReports written to: {Path(args.out_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
