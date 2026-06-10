"""Reporting: equity-curve plot, metrics JSON, and a Markdown summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import metrics  # noqa: E402
from .backtest import BacktestResult  # noqa: E402


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def write_reports(result: BacktestResult, capital: float, out_dir: str | Path) -> dict:
    """Write equity_curve.png, metrics.json, monthly_returns.csv and summary.md.

    Returns the metrics dict (strategy + benchmark) for printing.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net = result.net
    gross = result.panel["gross"]
    hedged = result.panel["net_hedged"]
    bench = result.benchmark

    strat_stats = metrics.summary(net, turnover=result.panel["turnover"])
    hedged_stats = metrics.summary(hedged)
    bench_stats = metrics.summary(bench)
    gross_stats = metrics.summary(gross)

    eq_strat = metrics.equity_curve(net, start_value=capital)
    eq_hedged = metrics.equity_curve(hedged, start_value=capital)
    eq_bench = metrics.equity_curve(bench, start_value=capital)
    final_pnl = float(eq_strat.iloc[-1] - capital)

    # --- equity curve plot ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(eq_strat.index, eq_strat.values, label="Attention L/S (net)", lw=1.8)
    ax.plot(eq_hedged.index, eq_hedged.values, label="Attention L/S (beta-hedged)", lw=1.8)
    ax.plot(
        eq_bench.index,
        eq_bench.values,
        label="Universe equal-weight (long-only)",
        lw=1.4,
        alpha=0.8,
    )
    ax.set_title("Wikipedia Attention Factor — growth of capital")
    ax.set_ylabel(f"Portfolio value (start = {capital:,.0f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "equity_curve.png", dpi=130)
    plt.close(fig)

    # --- machine-readable outputs ---
    payload = {
        "params": result.params,
        "capital": capital,
        "period": {
            "start": str(net.index[0].date()),
            "end": str(net.index[-1].date()),
        },
        "final_pnl": final_pnl,
        "final_value": float(eq_strat.iloc[-1]),
        "strategy_net": strat_stats,
        "strategy_gross": gross_stats,
        "strategy_beta_hedged": hedged_stats,
        "benchmark": bench_stats,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))

    panel_out = result.panel.copy()
    panel_out["equity"] = eq_strat
    panel_out.to_csv(out_dir / "monthly_returns.csv")

    # --- human-readable summary ---
    p = result.params
    lines = [
        "# Backtest summary — Wikipedia Attention Factor",
        "",
        f"- **Period:** {payload['period']['start']} → {payload['period']['end']} "
        f"({strat_stats['n_months']} months)",
        f"- **Construction:** dollar-neutral long/short, "
        f"{'contrarian' if p['direction'] < 0 else 'momentum'} attention, "
        f"top/bottom {int(p['quantile'] * 100)}%, monthly rebalance, "
        f"{p['cost_bps']:.0f} bps cost/side",
        f"- **Capital (per side):** {capital:,.0f}",
        f"- **Final P&L (net):** {final_pnl:,.0f}  "
        f"(ending value {payload['final_value']:,.0f})",
        "",
        "| Metric | Strategy (net) | Beta-hedged | Benchmark (EW long) |",
        "|---|---|---|---|",
        f"| Total return | {_fmt_pct(strat_stats['total_return'])} "
        f"| {_fmt_pct(hedged_stats['total_return'])} | {_fmt_pct(bench_stats['total_return'])} |",
        f"| CAGR | {_fmt_pct(strat_stats['cagr'])} | {_fmt_pct(hedged_stats['cagr'])} "
        f"| {_fmt_pct(bench_stats['cagr'])} |",
        f"| Ann. volatility | {_fmt_pct(strat_stats['ann_vol'])} "
        f"| {_fmt_pct(hedged_stats['ann_vol'])} | {_fmt_pct(bench_stats['ann_vol'])} |",
        f"| Sharpe | {strat_stats['sharpe']:.2f} | {hedged_stats['sharpe']:.2f} "
        f"| {bench_stats['sharpe']:.2f} |",
        f"| Sortino | {strat_stats['sortino']:.2f} | {hedged_stats['sortino']:.2f} "
        f"| {bench_stats['sortino']:.2f} |",
        f"| Max drawdown | {_fmt_pct(strat_stats['max_drawdown'])} "
        f"| {_fmt_pct(hedged_stats['max_drawdown'])} | {_fmt_pct(bench_stats['max_drawdown'])} |",
        f"| Calmar | {strat_stats['calmar']:.2f} | {hedged_stats['calmar']:.2f} "
        f"| {bench_stats['calmar']:.2f} |",
        f"| Hit rate | {_fmt_pct(strat_stats['hit_rate'])} "
        f"| {_fmt_pct(hedged_stats['hit_rate'])} | {_fmt_pct(bench_stats['hit_rate'])} |",
        f"| t-stat (monthly) | {strat_stats['t_stat']:.2f} | {hedged_stats['t_stat']:.2f} "
        f"| {bench_stats['t_stat']:.2f} |",
        f"| Avg monthly turnover | {strat_stats['avg_monthly_turnover']:.2f} | — | — |",
        "",
        "![Equity curve](equity_curve.png)",
        "",
        "_Net of transaction costs. Gross Sharpe: "
        f"{gross_stats['sharpe']:.2f}. Generated by `scripts/run_backtest.py`._",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines))

    return payload
