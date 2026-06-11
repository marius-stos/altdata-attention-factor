#!/usr/bin/env python3
"""Interactive Dash dashboard for the Wikipedia attention factor.

Loads the cached price / pageview panels once, then re-runs the backtest live as
you change the controls (momentum neutralisation, direction, quantile, costs,
capital). Shows KPI cards, equity curves, the underwater drawdown, calendar-year
P&L, and a full metrics table.

Run:
    python dashboard/app.py        # then open http://127.0.0.1:8050

First launch will fetch + cache data if `data/` is empty (a few minutes); after
that it is instant. You can also pre-populate the cache with
`python scripts/run_backtest.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attention_factor import metrics, signal, universe  # noqa: E402
from attention_factor.backtest import run_backtest  # noqa: E402
from attention_factor.data import load_pageviews, load_prices, monthly_returns  # noqa: E402

START, END = "2015-07-01", "2025-06-01"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# --------------------------------------------------------------------------- #
# Load data once at startup (cached on disk).
# --------------------------------------------------------------------------- #
print("Loading cached data (prices + Wikipedia pageviews) ...")
_tickers = universe.tickers()
_articles = {t: universe.article(t) for t in _tickers}
_prices = load_prices(_tickers, START, END, cache_dir=DATA_DIR / "prices")
_views = load_pageviews(_articles, START, END, cache_dir=DATA_DIR / "wiki")

_common = sorted(set(_prices.columns) & set(_views.columns))
_idx = _prices.index.union(_views.index)
PRICES = _prices.reindex(index=_idx, columns=_common)
RETS = monthly_returns(PRICES)
VIEWS = _views.reindex(index=_idx, columns=_common)
print(f"Ready: {len(_common)} tickers, {len(_idx)} months.")


def compute(neutralize: str, direction: int, quantile: float, cost_bps: float, lookback: int):
    """Run the pipeline for the given controls and return the BacktestResult."""
    score = signal.attention_score(VIEWS, lookback=lookback)
    if neutralize == "momentum":
        score = signal.neutralize(score, signal.momentum_12_1(PRICES))
    return run_backtest(score, RETS, quantile=quantile, direction=direction, cost_bps=cost_bps)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
TEMPLATE = "plotly_dark"


def fig_equity(panel: pd.DataFrame, capital: float) -> go.Figure:
    fig = go.Figure()
    for col, label, width in [
        ("net", "Attention L/S (net)", 2.4),
        ("net_hedged", "Beta-hedged", 1.8),
        ("benchmark", "Universe EW (long-only)", 1.6),
    ]:
        eq = metrics.equity_curve(panel[col], start_value=capital)
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=label, line=dict(width=width)))
    fig.update_layout(
        template=TEMPLATE, title="Growth of capital",
        yaxis_title=f"Value (start {capital:,.0f})", margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=-0.18), height=380,
    )
    return fig


def fig_drawdown(panel: pd.DataFrame) -> go.Figure:
    eq = metrics.equity_curve(panel["net"])
    dd = eq / eq.cummax() - 1.0
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values * 100, fill="tozeroy",
                               line=dict(color="#e15759", width=1)))
    fig.update_layout(template=TEMPLATE, title="Drawdown (net)", yaxis_title="%",
                      margin=dict(l=10, r=10, t=40, b=10), height=260)
    return fig


def fig_yearly(panel: pd.DataFrame) -> go.Figure:
    yearly = panel[["net", "benchmark"]].groupby(panel.index.year).apply(
        lambda x: (1 + x).prod() - 1.0) * 100
    fig = go.Figure()
    fig.add_bar(x=yearly.index, y=yearly["net"], name="Strategy (net)")
    fig.add_bar(x=yearly.index, y=yearly["benchmark"], name="Benchmark")
    fig.update_layout(template=TEMPLATE, title="Calendar-year return", barmode="group",
                      yaxis_title="%", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.2), height=300)
    return fig


def kpi_card(title: str, value: str, color: str = "light") -> dbc.Card:
    return dbc.Card(dbc.CardBody([
        html.Div(title, className="text-muted small"),
        html.Div(value, className=f"h4 mb-0 text-{color}"),
    ]), className="text-center")


def metrics_table(panel: pd.DataFrame) -> dbc.Table:
    net = metrics.summary(panel["net"], turnover=panel["turnover"])
    hed = metrics.summary(panel["net_hedged"])
    ben = metrics.summary(panel["benchmark"])
    rows = [
        ("CAGR", "cagr", True), ("Ann. vol", "ann_vol", True), ("Sharpe", "sharpe", False),
        ("Sortino", "sortino", False), ("Max drawdown", "max_drawdown", True),
        ("Calmar", "calmar", False), ("Hit rate", "hit_rate", True), ("t-stat", "t_stat", False),
    ]
    body = []
    for label, key, pct in rows:
        fmt = (lambda v: f"{v * 100:.2f}%") if pct else (lambda v: f"{v:.2f}")
        body.append(html.Tr([html.Td(label), html.Td(fmt(net[key])),
                             html.Td(fmt(hed[key])), html.Td(fmt(ben[key]))]))
    header = html.Thead(html.Tr([html.Th("Metric"), html.Th("Net"),
                                 html.Th("Hedged"), html.Th("Benchmark")]))
    return dbc.Table([header, html.Tbody(body)], bordered=False, hover=True,
                     striped=True, size="sm", className="mb-0")


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY],
                title="Attention Factor Dashboard")

controls = dbc.Card(dbc.CardBody([
    html.H5("Controls", className="mb-3"),
    dbc.Label("Signal"),
    dbc.RadioItems(id="neutralize", value="momentum",
                   options=[{"label": " Raw attention", "value": "none"},
                            {"label": " Residual (− momentum)", "value": "momentum"}]),
    html.Hr(),
    dbc.Label("Direction"),
    dbc.RadioItems(id="direction", value=-1,
                   options=[{"label": " Contrarian (−1)", "value": -1},
                            {"label": " Momentum-of-attention (+1)", "value": 1}]),
    html.Hr(),
    dbc.Label("Tail quantile per leg"),
    dcc.Slider(id="quantile", min=0.1, max=0.4, step=0.05, value=0.2,
               marks={0.1: "10%", 0.2: "20%", 0.3: "30%", 0.4: "40%"}),
    html.Br(),
    dbc.Label("Transaction cost (bps/side)"),
    dcc.Slider(id="cost", min=0, max=30, step=5, value=10,
               marks={0: "0", 10: "10", 20: "20", 30: "30"}),
    html.Br(),
    dbc.Label("Attention baseline (months)"),
    dcc.Slider(id="lookback", min=6, max=18, step=3, value=12,
               marks={6: "6", 12: "12", 18: "18"}),
    html.Br(),
    dbc.Label("Capital per side"),
    dbc.Input(id="capital", type="number", value=1_000_000, step=100_000),
]), className="mb-3")

app.layout = dbc.Container([
    html.H3("📈 Wikipedia Attention Factor", className="mt-3"),
    html.P("Does public attention (Wikipedia pageviews) predict cross-sectional "
           "stock returns? Adjust the controls to re-run the backtest live.",
           className="text-muted"),
    dbc.Row([
        dbc.Col(controls, lg=3),
        dbc.Col([
            dbc.Row(id="kpis", className="g-2 mb-3"),
            dbc.Row([
                dbc.Col(dcc.Graph(id="equity"), lg=12),
            ]),
            dbc.Row([
                dbc.Col(dcc.Graph(id="drawdown"), lg=6),
                dbc.Col(dcc.Graph(id="yearly"), lg=6),
            ]),
            dbc.Card(dbc.CardBody([html.H5("Metrics", className="mb-2"),
                                   html.Div(id="table")]), className="mt-2"),
        ], lg=9),
    ]),
    html.Footer(html.Small("Research/educational use only — not investment advice.",
                           className="text-muted"), className="my-3"),
], fluid=True)


@app.callback(
    Output("kpis", "children"), Output("equity", "figure"), Output("drawdown", "figure"),
    Output("yearly", "figure"), Output("table", "children"),
    Input("neutralize", "value"), Input("direction", "value"), Input("quantile", "value"),
    Input("cost", "value"), Input("lookback", "value"), Input("capital", "value"),
)
def update(neutralize, direction, quantile, cost, lookback, capital):
    capital = float(capital or 1_000_000)
    res = compute(neutralize, int(direction), float(quantile), float(cost), int(lookback))
    panel = res.panel
    s = metrics.summary(panel["net"])
    final_pnl = metrics.equity_curve(panel["net"], capital).iloc[-1] - capital
    sig_color = "success" if s["t_stat"] >= 2 else ("warning" if s["t_stat"] >= 1 else "danger")
    kpis = [
        dbc.Col(kpi_card("Final P&L", f"{final_pnl:,.0f}",
                         "success" if final_pnl > 0 else "danger")),
        dbc.Col(kpi_card("CAGR", f"{s['cagr'] * 100:.1f}%")),
        dbc.Col(kpi_card("Sharpe", f"{s['sharpe']:.2f}")),
        dbc.Col(kpi_card("Max DD", f"{s['max_drawdown'] * 100:.0f}%", "danger")),
        dbc.Col(kpi_card("t-stat", f"{s['t_stat']:.2f}", sig_color)),
    ]
    return (kpis, fig_equity(panel, capital), fig_drawdown(panel),
            fig_yearly(panel), metrics_table(panel))


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 8050))
    print(f"Dashboard on http://127.0.0.1:{port}")
    app.run(debug=False, port=port)
