"""Investment universe: ticker -> Wikipedia article mapping.

The factor needs, for every stock, the exact English-Wikipedia article that
represents the *company* (not a product or brand). Titles are URL-decoded form;
the Wikipedia client handles percent-encoding. Entries whose article 404s are
dropped automatically by the data layer, so a slightly wrong title degrades the
universe gracefully rather than crashing the backtest.

The list is ~55 large/mega-cap US names with unambiguous company articles, which
keeps the ticker<->article mapping clean and the names liquid enough that the
implied transaction costs in the backtest are realistic.
"""

from __future__ import annotations

# ticker: (display name, exact en.wikipedia article title)
UNIVERSE: dict[str, tuple[str, str]] = {
    # --- Technology / Internet ---
    "AAPL": ("Apple", "Apple Inc."),
    "MSFT": ("Microsoft", "Microsoft"),
    "AMZN": ("Amazon", "Amazon (company)"),
    "GOOGL": ("Alphabet", "Alphabet Inc."),
    "META": ("Meta Platforms", "Meta Platforms"),
    "NVDA": ("Nvidia", "Nvidia"),
    "TSLA": ("Tesla", "Tesla, Inc."),
    "NFLX": ("Netflix", "Netflix"),
    "AMD": ("AMD", "AMD"),
    "INTC": ("Intel", "Intel"),
    "CSCO": ("Cisco", "Cisco"),
    "ORCL": ("Oracle", "Oracle Corporation"),
    "IBM": ("IBM", "IBM"),
    "CRM": ("Salesforce", "Salesforce"),
    "ADBE": ("Adobe", "Adobe Inc."),
    "QCOM": ("Qualcomm", "Qualcomm"),
    "TXN": ("Texas Instruments", "Texas Instruments"),
    "AVGO": ("Broadcom", "Broadcom"),
    "PYPL": ("PayPal", "PayPal"),
    "UBER": ("Uber", "Uber"),
    # --- Financials ---
    "JPM": ("JPMorgan Chase", "JPMorgan Chase"),
    "BAC": ("Bank of America", "Bank of America"),
    "WFC": ("Wells Fargo", "Wells Fargo"),
    "GS": ("Goldman Sachs", "Goldman Sachs"),
    "MS": ("Morgan Stanley", "Morgan Stanley"),
    "V": ("Visa", "Visa Inc."),
    "MA": ("Mastercard", "Mastercard"),
    "AXP": ("American Express", "American Express"),
    "BRK-B": ("Berkshire Hathaway", "Berkshire Hathaway"),
    # --- Healthcare ---
    "JNJ": ("Johnson & Johnson", "Johnson & Johnson"),
    "PFE": ("Pfizer", "Pfizer"),
    "MRK": ("Merck & Co.", "Merck & Co."),
    "ABBV": ("AbbVie", "AbbVie"),
    "LLY": ("Eli Lilly", "Eli Lilly and Company"),
    "UNH": ("UnitedHealth", "UnitedHealth Group"),
    # --- Consumer staples ---
    "KO": ("Coca-Cola", "The Coca-Cola Company"),
    "PEP": ("PepsiCo", "PepsiCo"),
    "PG": ("Procter & Gamble", "Procter & Gamble"),
    "WMT": ("Walmart", "Walmart"),
    "COST": ("Costco", "Costco"),
    # --- Consumer discretionary ---
    "HD": ("Home Depot", "The Home Depot"),
    "MCD": ("McDonald's", "McDonald's"),
    "SBUX": ("Starbucks", "Starbucks"),
    "NKE": ("Nike", "Nike, Inc."),
    "DIS": ("Disney", "The Walt Disney Company"),
    # --- Communication / Telecom ---
    "CMCSA": ("Comcast", "Comcast"),
    "T": ("AT&T", "AT&T"),
    "VZ": ("Verizon", "Verizon"),
    # --- Energy ---
    "XOM": ("ExxonMobil", "ExxonMobil"),
    "CVX": ("Chevron", "Chevron Corporation"),
    # --- Industrials ---
    "BA": ("Boeing", "Boeing"),
    "CAT": ("Caterpillar", "Caterpillar Inc."),
    "GE": ("General Electric", "General Electric"),
    "F": ("Ford", "Ford Motor Company"),
    "GM": ("General Motors", "General Motors"),
    "MMM": ("3M", "3M"),
    "HON": ("Honeywell", "Honeywell"),
}


def tickers() -> list[str]:
    """Return the list of tickers in the universe."""
    return list(UNIVERSE.keys())


def article(ticker: str) -> str:
    """Return the Wikipedia article title for a ticker."""
    return UNIVERSE[ticker][1]


def name(ticker: str) -> str:
    """Return the human-readable name for a ticker."""
    return UNIVERSE[ticker][0]
