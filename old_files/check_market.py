import os
import requests
import time
import numpy as np
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DELTA_API_KEY", "")
API_SECRET = os.getenv("DELTA_API_SECRET", "")
BASE_URL = "https://api.india.delta.exchange" # Default to production for check

def get_candles(symbol, resolution, limit=100):
    now = int(time.time())
    res_map = {"5m": 300, "1h": 3600, "4h": 14400}
    start = now - (limit * res_map[resolution])
    url = f"{BASE_URL}/v2/history/candles?symbol={symbol}&resolution={resolution}&start={start}&end={now}"
    resp = requests.get(url)
    if resp.status_code == 200:
        return resp.json().get("result", [])
    return []

def analyze():
    symbol = "BTCUSD"
    print(f"Analyzing {symbol} Market Structure...\n")

    # 1. Check 4h candles (Macro Regime)
    candles_4h = get_candles(symbol, "4h", limit=50)
    if not candles_4h:
        print("Could not fetch 4h candles.")
        return

    closes_4h = [float(c['close']) for c in candles_4h]
    high_4h = max(closes_4h)
    low_4h = min(closes_4h)
    range_pct_4h = (high_4h - low_4h) / low_4h * 100
    
    print(f"[4H Macro View - Last 8 days]")
    print(f"  Range: ${low_4h:.2f} - ${high_4h:.2f}")
    print(f"  Volatility (Range %): {range_pct_4h:.2f}%")
    
    # 2. Check 1h candles (Local Trend)
    candles_1h = get_candles(symbol, "1h", limit=50)
    closes_1h = [float(c['close']) for c in candles_1h]
    current_price = closes_1h[-1]
    price_50h_ago = closes_1h[0]
    trend_1h = (current_price - price_50h_ago) / price_50h_ago * 100

    print(f"\n[1H Local View - Last 50 hours]")
    print(f"  Current Price: ${current_price:.2f}")
    print(f"  Change over 50h: {trend_1h:+.2f}%")

    # 3. Check 5m candles (Immediate Precision)
    candles_5m = get_candles(symbol, "5m", limit=50)
    closes_5m = [float(c['close']) for c in candles_5m]
    high_5m = max(closes_5m)
    low_5m = min(closes_5m)
    range_pct_5m = (high_5m - low_5m) / low_5m * 100
    
    print(f"\n[5M Immediate View - Last 4 hours]")
    print(f"  Range: ${low_5m:.2f} - ${high_5m:.2f}")
    print(f"  Volatility (Range %): {range_pct_5m:.2f}%")

    # 4. Standard Deviation (Bollinger Band-like check)
    std_5m = np.std(closes_5m)
    avg_5m = np.mean(closes_5m)
    
    print(f"\n[Summary]")
    if abs(trend_1h) < 0.5 and range_pct_5m < 0.5:
        print("  Status: 📉 HEAVILY SIDEWAYS (Compression)")
    elif abs(trend_1h) < 1.0:
        print("  Status: ↔️ SIDEWAYS / RANGE-BOUND")
    elif trend_1h > 1.0:
        print("  Status: 📈 BULLISH TREND")
    else:
        print("  Status: 📉 BEARISH TREND")

    if range_pct_5m < 0.2:
        print("  Alert: Very low volatility detected. Potential breakout soon.")

if __name__ == "__main__":
    analyze()
