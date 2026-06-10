# Portfolio Analyzer

Institutional-grade portfolio analytics powered by live market data via yfinance.

## Setup

```bash
cd portfolio_analyzer
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open http://localhost:5002

## Features

- Live prices via yfinance (no API key required)
- Portfolio vs S&P 500 benchmark (1M / 3M / 6M / 1Y)
- Sharpe ratio, beta, alpha, max drawdown, VaR
- Correlation matrix with high-correlation warnings
- Sector and geographic allocation charts
- Rebalancing recommendations (5% drift threshold)
- Risk score 1–10 (LOW / MODERATE / HIGH / AGGRESSIVE)

## Sample Portfolio

AAPL 50 shares · MSFT 30 · JPM 40 · JNJ 25 · GOOGL 10

Click **Load Sample** in the UI to populate it automatically.
