"""
Portfolio analytics engine — calculates all metrics for a set of stock positions.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

RISK_FREE_RATE = None  # fetched dynamically from ^TNX


def _get_risk_free_rate() -> float:
    """Fetch current 10-year treasury yield from yfinance."""
    try:
        tnx = yf.Ticker("^TNX")
        hist = tnx.history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return 0.043  # fallback ~4.3%


def _fetch_price_history(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers."""
    all_tickers = list(set(tickers + ["^GSPC"]))
    data = yf.download(all_tickers, period=period, auto_adjust=True, progress=False, threads=True)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
    prices = prices.dropna(how="all")
    return prices


def _safe_scalar(val):
    """Convert numpy scalar to Python float."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _annualized_return(returns_series: pd.Series) -> float:
    """Compound annualized return from a daily-return series."""
    n = len(returns_series)
    if n < 2:
        return 0.0
    cum = (1 + returns_series).prod()
    years = n / 252.0
    return float(cum ** (1.0 / years) - 1)


def _max_drawdown(price_series: pd.Series) -> float:
    """Maximum peak-to-trough drawdown."""
    roll_max = price_series.cummax()
    drawdown = (price_series - roll_max) / roll_max
    return float(drawdown.min())


def _sharpe_ratio(returns: pd.Series, rf_annual: float) -> float:
    rf_daily = (1 + rf_annual) ** (1 / 252) - 1
    excess = returns - rf_daily
    if returns.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(252))


def _beta_alpha(portfolio_returns: pd.Series, market_returns: pd.Series, rf_annual: float) -> tuple[float, float]:
    df = pd.concat([portfolio_returns, market_returns], axis=1).dropna()
    if len(df) < 20:
        return 1.0, 0.0
    df.columns = ["port", "mkt"]
    cov_matrix = np.cov(df["port"], df["mkt"])
    beta = float(cov_matrix[0, 1] / cov_matrix[1, 1])
    rf_daily = (1 + rf_annual) ** (1 / 252) - 1
    alpha_daily = float(df["port"].mean() - (rf_daily + beta * (df["mkt"].mean() - rf_daily)))
    alpha_annual = float((1 + alpha_daily) ** 252 - 1)
    return beta, alpha_annual


def _var_95(returns: pd.Series, portfolio_value: float) -> float:
    """Value at Risk at 95% confidence (1-day, parametric)."""
    if len(returns) < 10:
        return 0.0
    mean = returns.mean()
    std = returns.std()
    z = 1.645
    return float(abs((mean - z * std) * portfolio_value))


def _risk_score(volatility: float, beta: float, max_weight: float) -> int:
    """1–10 risk score: combines annualised vol, beta, and concentration."""
    vol_score = min(10, volatility / 0.04)          # 40% vol = 10
    beta_score = min(10, abs(beta) / 0.2)           # beta 2.0 = 10
    conc_score = min(10, max_weight / 0.1)           # 100% in one = 10
    raw = vol_score * 0.5 + beta_score * 0.3 + conc_score * 0.2
    return max(1, min(10, round(raw)))


def _risk_label(score: int) -> str:
    if score <= 3:
        return "LOW"
    if score <= 5:
        return "MODERATE"
    if score <= 7:
        return "HIGH"
    return "AGGRESSIVE"


def _period_return(prices: pd.DataFrame, ticker: str, days: int) -> float | None:
    col = ticker
    if col not in prices.columns:
        return None
    series = prices[col].dropna()
    if len(series) < days:
        return None
    start_price = series.iloc[-days]
    end_price = series.iloc[-1]
    if start_price == 0:
        return None
    return float((end_price - start_price) / start_price)


def analyze_portfolio(positions: list[dict]) -> dict:
    """
    Main entry point.

    positions: [{"ticker": "AAPL", "shares": 50, "purchase_price": 150.0}, ...]
    Returns full analytics dict.
    """
    tickers = [p["ticker"].upper() for p in positions]

    # ── fetch info & current prices ─────────────────────────────────────────
    ticker_objs = {t: yf.Ticker(t) for t in tickers}
    info_map = {}
    current_prices = {}
    errors = []

    for t, obj in ticker_objs.items():
        try:
            info = obj.info
            price = (
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or info.get("previousClose")
            )
            if price is None:
                hist = obj.history(period="2d")
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
            if price is None:
                errors.append({"ticker": t, "error": "Could not retrieve price"})
                continue
            current_prices[t] = float(price)
            info_map[t] = info
        except Exception as e:
            errors.append({"ticker": t, "error": str(e)})

    valid_tickers = [t for t in tickers if t in current_prices]
    if not valid_tickers:
        return {"error": "No valid tickers found", "errors": errors}

    # ── position values ──────────────────────────────────────────────────────
    holdings = []
    total_value = 0.0

    for p in positions:
        t = p["ticker"].upper()
        if t not in current_prices:
            continue
        shares = float(p.get("shares", 0))
        purchase_price = p.get("purchase_price")
        price = current_prices[t]
        market_value = shares * price
        total_value += market_value

        gain_loss_pct = None
        gain_loss_dollar = None
        if purchase_price:
            pp = float(purchase_price)
            cost_basis = shares * pp
            gain_loss_dollar = market_value - cost_basis
            gain_loss_pct = (price - pp) / pp if pp != 0 else 0.0

        info = info_map.get(t, {})
        holdings.append({
            "ticker": t,
            "company_name": info.get("longName") or info.get("shortName") or t,
            "shares": shares,
            "current_price": price,
            "market_value": market_value,
            "purchase_price": purchase_price,
            "gain_loss_pct": gain_loss_pct,
            "gain_loss_dollar": gain_loss_dollar,
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "country": info.get("country", "US"),
        })

    if total_value == 0:
        return {"error": "Total portfolio value is zero", "errors": errors}

    for h in holdings:
        h["weight"] = h["market_value"] / total_value

    # ── total gain/loss ──────────────────────────────────────────────────────
    total_cost = sum(
        float(p.get("purchase_price", 0) or 0) * float(p.get("shares", 0))
        for p in positions if p["ticker"].upper() in current_prices
    )
    total_gain_dollar = (total_value - total_cost) if total_cost > 0 else None
    total_gain_pct = (total_gain_dollar / total_cost) if total_cost > 0 else None

    # ── price history for all analytics ─────────────────────────────────────
    rf_rate = _get_risk_free_rate()
    prices_1y = _fetch_price_history(valid_tickers, period="1y")
    prices_3y = _fetch_price_history(valid_tickers, period="3y")

    weights = {h["ticker"]: h["weight"] for h in holdings}

    def _portfolio_returns(prices_df: pd.DataFrame) -> pd.Series:
        available = [t for t in valid_tickers if t in prices_df.columns]
        if not available:
            return pd.Series(dtype=float)
        daily_ret = prices_df[available].pct_change().dropna()
        w_arr = np.array([weights.get(t, 0) for t in available])
        w_arr = w_arr / w_arr.sum() if w_arr.sum() > 0 else w_arr
        return daily_ret.dot(w_arr)

    port_returns_1y = _portfolio_returns(prices_1y)
    mkt_returns_1y = prices_1y["^GSPC"].pct_change().dropna() if "^GSPC" in prices_1y else pd.Series(dtype=float)

    # ── core metrics ─────────────────────────────────────────────────────────
    ann_return = _annualized_return(port_returns_1y)
    volatility = float(port_returns_1y.std() * np.sqrt(252)) if len(port_returns_1y) > 1 else 0.0
    sharpe = _sharpe_ratio(port_returns_1y, rf_rate)

    beta, alpha = (1.0, 0.0)
    if not mkt_returns_1y.empty and len(port_returns_1y) > 20:
        beta, alpha = _beta_alpha(port_returns_1y, mkt_returns_1y, rf_rate)

    # reconstruct portfolio price index for drawdown
    port_price_idx = (1 + port_returns_1y).cumprod()
    max_dd = _max_drawdown(port_price_idx)

    max_weight = max(h["weight"] for h in holdings)
    risk_score = _risk_score(volatility, beta, max_weight)

    # ── benchmark period returns ─────────────────────────────────────────────
    period_map = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}
    benchmark_comparison = {}
    for label, days in period_map.items():
        port_r = None
        mkt_r = None
        if len(port_returns_1y) >= days:
            subset = port_returns_1y.iloc[-days:]
            port_r = float((1 + subset).prod() - 1)
        if not mkt_returns_1y.empty and len(mkt_returns_1y) >= days:
            subset_m = mkt_returns_1y.iloc[-days:]
            mkt_r = float((1 + subset_m).prod() - 1)
        benchmark_comparison[label] = {
            "portfolio": port_r,
            "sp500": mkt_r,
            "outperforming": (port_r > mkt_r) if (port_r is not None and mkt_r is not None) else None,
        }

    # ── correlation matrix ───────────────────────────────────────────────────
    correlation_matrix = {}
    avail = [t for t in valid_tickers if t in prices_1y.columns]
    if len(avail) > 1:
        ret_df = prices_1y[avail].pct_change().dropna()
        corr_df = ret_df.corr().round(3)
        correlation_matrix = corr_df.to_dict()

    # ── sector & geographic allocation ──────────────────────────────────────
    sector_alloc: dict[str, float] = {}
    geo_alloc: dict[str, float] = {"US": 0.0, "International": 0.0}

    for h in holdings:
        sector = h["sector"] or "Unknown"
        sector_alloc[sector] = sector_alloc.get(sector, 0.0) + h["weight"]
        country = (h.get("country") or "US").upper()
        if country in ("US", "USA", "UNITED STATES"):
            geo_alloc["US"] += h["weight"]
        else:
            geo_alloc["International"] += h["weight"]

    # ── rebalancing recommendations ──────────────────────────────────────────
    equal_weight = 1.0 / len(holdings)
    rebalancing = []
    for h in holdings:
        target = equal_weight
        current_w = h["weight"]
        drift = current_w - target
        if abs(drift) > 0.05:
            dollar_change = drift * total_value
            rebalancing.append({
                "ticker": h["ticker"],
                "current_weight": current_w,
                "target_weight": target,
                "drift": drift,
                "action": "SELL" if drift > 0 else "BUY",
                "dollar_amount": abs(dollar_change),
            })

    # ── Value at Risk ────────────────────────────────────────────────────────
    var_95 = _var_95(port_returns_1y, total_value)

    # ── chart data (daily portfolio vs S&P for 1Y) ───────────────────────────
    chart_data = []
    if not port_returns_1y.empty and not mkt_returns_1y.empty:
        combined = pd.DataFrame({
            "portfolio": (1 + port_returns_1y).cumprod() - 1,
            "sp500": (1 + mkt_returns_1y).cumprod() - 1,
        }).dropna()
        # Downsample to ~100 points for the chart
        step = max(1, len(combined) // 100)
        for idx, row in combined.iloc[::step].iterrows():
            chart_data.append({
                "date": idx.strftime("%Y-%m-%d"),
                "portfolio": round(float(row["portfolio"]) * 100, 2),
                "sp500": round(float(row["sp500"]) * 100, 2),
            })

    # ── assemble result ──────────────────────────────────────────────────────
    return {
        "total_value": round(total_value, 2),
        "total_cost": round(total_cost, 2) if total_cost else None,
        "total_gain_dollar": round(total_gain_dollar, 2) if total_gain_dollar is not None else None,
        "total_gain_pct": round(total_gain_pct * 100, 2) if total_gain_pct is not None else None,
        "risk_score": risk_score,
        "risk_label": _risk_label(risk_score),
        "annualized_return": round(ann_return * 100, 2),
        "volatility": round(volatility * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "beta": round(beta, 3),
        "alpha": round(alpha * 100, 2),
        "max_drawdown": round(max_dd * 100, 2),
        "var_95": round(var_95, 2),
        "risk_free_rate": round(rf_rate * 100, 2),
        "benchmark_comparison": benchmark_comparison,
        "holdings": holdings,
        "correlation_matrix": correlation_matrix,
        "sector_allocation": sector_alloc,
        "geographic_allocation": geo_alloc,
        "rebalancing": rebalancing,
        "chart_data": chart_data,
        "errors": errors,
        "analysis_timestamp": datetime.utcnow().isoformat() + "Z",
    }
