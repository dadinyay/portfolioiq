"""
Benchmark comparison utilities — S&P 500 vs portfolio.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def get_sp500_metrics(period: str = "1y") -> dict:
    """Fetch S&P 500 performance metrics for the given period."""
    try:
        spy = yf.Ticker("^GSPC")
        hist = spy.history(period=period)
        if hist.empty:
            return {}
        prices = hist["Close"]
        returns = prices.pct_change().dropna()

        total_return = float((prices.iloc[-1] / prices.iloc[0]) - 1)
        n = len(returns)
        ann_return = float((1 + total_return) ** (252.0 / n) - 1) if n > 0 else 0.0
        volatility = float(returns.std() * np.sqrt(252))

        roll_max = prices.cummax()
        drawdown = (prices - roll_max) / roll_max
        max_dd = float(drawdown.min())

        return {
            "total_return": round(total_return * 100, 2),
            "annualized_return": round(ann_return * 100, 2),
            "volatility": round(volatility * 100, 2),
            "max_drawdown": round(max_dd * 100, 2),
            "current_price": round(float(prices.iloc[-1]), 2),
            "period": period,
        }
    except Exception as e:
        return {"error": str(e)}


def get_sector_etf_performance() -> dict:
    """Fetch YTD performance for major SPDR sector ETFs."""
    sector_etfs = {
        "Technology": "XLK",
        "Healthcare": "XLV",
        "Financials": "XLF",
        "Consumer Disc.": "XLY",
        "Industrials": "XLI",
        "Communication": "XLC",
        "Consumer Staples": "XLP",
        "Energy": "XLE",
        "Utilities": "XLU",
        "Materials": "XLB",
        "Real Estate": "XLRE",
    }
    results = {}
    try:
        tickers_list = list(sector_etfs.values())
        data = yf.download(tickers_list, period="ytd", auto_adjust=True, progress=False, threads=True)
        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            prices = data
        for sector, etf in sector_etfs.items():
            if etf in prices.columns:
                series = prices[etf].dropna()
                if len(series) >= 2:
                    ret = float((series.iloc[-1] / series.iloc[0]) - 1)
                    results[sector] = round(ret * 100, 2)
    except Exception:
        pass
    return results
