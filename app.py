"""
Portfolio Analyzer — Flask backend on port 5002.
"""

import ssl_patch  # must be first — patches curl_cffi before yfinance loads

import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import yfinance as yf

from services.portfolio import analyze_portfolio
from services.benchmark import get_sp500_metrics, get_sector_etf_performance

load_dotenv()

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

PORT = int(os.getenv("PORT", 5002))


# ── static ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ── health ───────────────────────────────────────────────────────────────────

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "service": "Portfolio Analyzer", "port": PORT})


# ── quote lookup ─────────────────────────────────────────────────────────────

@app.route("/api/quote/<ticker>")
def quote(ticker: str):
    ticker = ticker.upper().strip()
    try:
        obj = yf.Ticker(ticker)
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
            return jsonify({"error": f"Ticker '{ticker}' not found or no price data available"}), 404

        return jsonify({
            "ticker": ticker,
            "price": round(float(price), 4),
            "name": info.get("longName") or info.get("shortName") or ticker,
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "market_cap": info.get("marketCap"),
            "currency": info.get("currency", "USD"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── portfolio analysis ───────────────────────────────────────────────────────

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    positions = data.get("positions", [])
    if not positions:
        return jsonify({"error": "No positions provided"}), 400

    if len(positions) > 20:
        return jsonify({"error": "Maximum 20 positions allowed"}), 400

    # validate each position
    cleaned = []
    for i, pos in enumerate(positions):
        ticker = str(pos.get("ticker", "")).strip().upper()
        if not ticker:
            return jsonify({"error": f"Position {i+1}: ticker is required"}), 400
        try:
            shares = float(pos.get("shares", 0))
        except (ValueError, TypeError):
            return jsonify({"error": f"Position {i+1}: invalid shares value"}), 400
        if shares <= 0:
            return jsonify({"error": f"Position {i+1}: shares must be > 0"}), 400
        purchase_price = pos.get("purchase_price")
        if purchase_price is not None:
            try:
                purchase_price = float(purchase_price)
                if purchase_price < 0:
                    purchase_price = None
            except (ValueError, TypeError):
                purchase_price = None
        cleaned.append({"ticker": ticker, "shares": shares, "purchase_price": purchase_price})

    try:
        result = analyze_portfolio(cleaned)
        if "error" in result and len(result) == 2:  # fatal error only
            return jsonify(result), 422
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


# ── benchmark ────────────────────────────────────────────────────────────────

@app.route("/api/benchmark")
def benchmark():
    period = request.args.get("period", "1y")
    allowed = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}
    if period not in allowed:
        period = "1y"
    sp500 = get_sp500_metrics(period)
    sectors = get_sector_etf_performance()
    return jsonify({"sp500": sp500, "sector_performance": sectors})


if __name__ == "__main__":
    print(f"  Portfolio Analyzer running on http://localhost:{PORT}")
    app.run(debug=True, port=PORT, use_reloader=False)
