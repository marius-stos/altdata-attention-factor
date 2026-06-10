"""Wikipedia pageviews loader (alternative-data source).

Uses the Wikimedia REST pageviews API, which is free and key-less:
https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/...

Monthly pageviews for a company's article are a proxy for public / investor
*attention*. Data starts 2015-07. We cache each article's series to disk so the
backtest is reproducible and we stay polite to the API.
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/all-agents/{article}/monthly/{start}/{end}"
)
# A descriptive UA is required by Wikimedia; rate limits are otherwise generous.
HEADERS = {"User-Agent": "altdata-attention-factor/1.0 (research; github.com/marius-stos)"}

# Pageviews API has no data before this month.
MIN_START = "2015-07-01"


def _fetch_one(
    article: str,
    start: str,
    end: str,
    session: requests.Session,
    max_retries: int = 5,
) -> pd.Series | None:
    """Fetch the monthly pageview series for a single article.

    Returns a Series indexed by month-start Timestamp, or ``None`` if the
    article does not exist (HTTP 404) so the caller can drop it. Retries with
    exponential backoff on rate limiting (HTTP 429) and transient 5xx errors.
    """
    url = API.format(
        article=quote(article, safe=""),
        start=pd.Timestamp(start).strftime("%Y%m%d00"),
        end=pd.Timestamp(end).strftime("%Y%m%d00"),
    )
    for attempt in range(max_retries):
        resp = session.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = float(resp.headers.get("Retry-After", 2.0 * (2 ** attempt)))
            time.sleep(min(wait, 30.0))
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()  # exhausted retries -> surface the error
    items = resp.json().get("items", [])
    if not items:
        return None
    idx = [pd.Timestamp(it["timestamp"][:8]) for it in items]
    vals = [it["views"] for it in items]
    return pd.Series(vals, index=pd.DatetimeIndex(idx), name=article, dtype="float64")


def load_pageviews(
    articles: dict[str, str],
    start: str,
    end: str,
    cache_dir: str | Path = "data/wiki",
    pause: float = 0.6,
) -> pd.DataFrame:
    """Load monthly pageviews for ``{ticker: article}`` into a wide DataFrame.

    Columns are tickers, index is month-start. Per-article CSV caches live in
    ``cache_dir``; delete them to force a refetch. Articles that 404 are skipped
    and reported, so a bad title never breaks the run.
    """
    start = max(pd.Timestamp(start), pd.Timestamp(MIN_START)).strftime("%Y-%m-%d")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    series: dict[str, pd.Series] = {}
    missing: list[str] = []
    with requests.Session() as session:
        for ticker, art in articles.items():
            cache = cache_dir / f"{ticker}.csv"
            if cache.exists():
                s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
                series[ticker] = s
                continue
            s = _fetch_one(art, start, end, session)
            time.sleep(pause)
            if s is None:
                missing.append(f"{ticker} ({art})")
                continue
            s.to_frame(ticker).to_csv(cache)
            series[ticker] = s

    if missing:
        print(f"[wikipedia] dropped {len(missing)} article(s) with no data: {', '.join(missing)}")

    df = pd.DataFrame(series).sort_index()
    df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    return df
