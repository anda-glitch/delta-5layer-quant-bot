import os
import json
import time
import logging
from typing import Dict, Any
from config import load_config
from delta_api import DeltaExchangeAPI

# Setup basic logging to see API Handshakes
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("test_api")

def run_test_suite():
    """Run all three core features: History, Market Read, and Trading Ability."""
    
    # Load configuration from .env
    config = load_config()
    api = DeltaExchangeAPI(config.base_url, config.api_key, config.api_secret)
    
    print("\n" + "="*50)
    print("🚀 DELTA EXCHANGE API DIAGNOSTIC SUITE")
    print("="*50)
    print(f"Target: {config.base_url}")
    print(f"Symbol: {config.symbol} (Product ID: {config.product_id})")
    print("="*50 + "\n")

    # ─── FEATURE 1: Historical Data ──────────────────────────────────
    print("📊 [TEST 1] Fetching Historical Data (5m Candles)...")
    hist_resp = api.get_candles(config.symbol, "5m", int(time.time()) - 3600*2, int(time.time()))
    if hist_resp.get("success") and hist_resp.get("result"):
        candles = hist_resp["result"]
        print(f"✅ SUCCESS: Received {len(candles)} candles.")
        last_c = candles[-1]
        # Handle both list and dict formats
        if isinstance(last_c, dict):
            print(f"   Last Price: ${float(last_c.get('c', 0)):,.2f}")
        else:
            print(f"   Last Price: ${float(last_c[4]):,.2f}")
    else:
        print(f"❌ FAILED: {hist_resp.get('error', 'Unknown error')}")
    print("-" * 50)

    # ─── FEATURE 2: Fetch Data Read (Market Data) ─────────────────────
    print("👀 [TEST 2] Fetching Live Market Data (Ticker & Orderbook)...")
    
    # 2a. Ticker
    ticker_resp = api._request("GET", f"/tickers/{config.symbol}") # Using low-level for symbol text
    if ticker_resp.get("success") and ticker_resp.get("result"):
        t = ticker_resp["result"]
        print(f"✅ Ticker Found: Symbol={t['symbol']}, Mark Price=${float(t['mark_price']):,.2f}")
    else:
        # Fallback to ID-based for India
        ticker_resp = api._request("GET", f"/tickers/{config.product_id}")
        if ticker_resp.get("success") and ticker_resp.get("result"):
            t = ticker_resp["result"]
            print(f"✅ Ticker Found (ID): Mark Price=${float(t['mark_price']):,.2f}")
        else:
            print(f"❌ Ticker Failed: {ticker_resp.get('error')}")

    # 2b. Orderbook
    book_resp = api.get_orderbook(config.product_id)
    if book_resp.get("success") and book_resp.get("result"):
        b = book_resp["result"]
        best_bid = b["buy"][0]["price"]
        best_ask = b["sell"][0]["price"]
        print(f"✅ Orderbook Found: Bid={best_bid} / Ask={best_ask}")
    else:
        print(f"❌ Orderbook Failed: {book_resp.get('error')}")
    print("-" * 50)

    # ─── FEATURE 3: Trading Ability (Place/Cancel) ───────────────────
    if api.dry_run:
        print("⚠️ [TEST 3] Trading Ability: SKIPPED (Dry-Run mode)")
    else:
        print("⚔️ [TEST 3] Trading Ability (Safe Limit Order Test)...")
        # Place safe limit order far below market ($10,000)
        test_price = "10000.0"
        order_resp = api.place_order(
            product_id=config.product_id,
            size=1,
            side="buy",
            order_type="limit_order",
            limit_price=test_price,
            time_in_force="gtc"
        )
        
        if order_resp.get("success") and order_resp.get("result"):
            order_id = order_resp["result"]["id"]
            print(f"✅ ORDER PLACED: ID={order_id} @ ${test_price}")
            
            # Immediate Cancel
            print(f"🔄 Cancelling order {order_id}...")
            cancel_resp = api.cancel_order(order_id, config.product_id)
            if cancel_resp.get("success"):
                print("✅ CANCEL SUCCESSFUL.")
            else:
                print(f"❌ CANCEL FAILED: {cancel_resp.get('error')}")
        else:
            print(f"❌ PLACE ORDER FAILED: {order_resp.get('error')}")

    print("\n" + "="*50)
    print("🏁 DIAGNOSTIC COMPLETE")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_test_suite()
