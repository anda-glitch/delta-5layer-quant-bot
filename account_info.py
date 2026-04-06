"""
Delta Exchange — Account Info & Permissions Checker

Shows:
  • Wallet balances (all assets)
  • API key permissions (read-only vs trading)
  • Open positions
  • Active orders
  • Account profile info
"""

import hashlib
import hmac
import json
import time
import requests
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("DELTA_API_KEY", "")
API_SECRET = os.getenv("DELTA_API_SECRET", "")
ENV = os.getenv("DELTA_ENV", "testnet").lower()

if ENV == "production":
    BASE_URL = "https://api.india.delta.exchange"
elif ENV == "global":
    BASE_URL = "https://api.delta.exchange"
else:
    BASE_URL = "https://cdn-ind.testnet.deltaex.org"


def sign(method, path, query="", body=""):
    """Generate auth headers."""
    ts = str(int(time.time()))
    sig = hmac.new(
        API_SECRET.encode(), (method + ts + path + query + body).encode(), hashlib.sha256
    ).hexdigest()
    return {"api-key": API_KEY, "timestamp": ts, "signature": sig,
            "Content-Type": "application/json", "Accept": "application/json"}


def api(method, path, params=None, data=None, auth=True):
    """Make API call."""
    qs = ""
    payload = ""
    if params:
        qs = "?" + "&".join(f"{k}={v}" for k, v in params.items())
    if data:
        payload = json.dumps(data, separators=(",", ":"))

    headers = sign(method, f"/v2{path}", qs, payload) if auth else {
        "Content-Type": "application/json"}

    url = f"{BASE_URL}/v2{path}" + (qs if params else "")
    resp = requests.request(method, url, headers=headers,
                            data=payload if data else None, timeout=10)
    return resp.json()


def hr(title=""):
    w = 60
    if title:
        pad = (w - len(title) - 2) // 2
        print(f"\n{'━' * pad} {title} {'━' * pad}")
    else:
        print("━" * w)


# ═══════════════════════════════════════════════════════════════
print()
print("╔════════════════════════════════════════════════════════╗")
print("║       DELTA EXCHANGE — ACCOUNT INFO & PERMISSIONS     ║")
print("╚════════════════════════════════════════════════════════╝")
print(f"  Environment : {ENV.upper()}")
print(f"  Base URL    : {BASE_URL}")
print(f"  API Key     : {API_KEY[:8]}...{API_KEY[-4:]}")

# ─── 1. WALLET BALANCES ─────────────────────────────────────
hr("💰 WALLET BALANCES")
resp = api("GET", "/wallet/balances")
if resp.get("success"):
    wallets = resp["result"]
    has_funds = False
    total_usd = 0.0

    print(f"  {'Asset':<10} {'Balance':>15} {'Available':>15} {'Locked':>12}")
    print(f"  {'─'*10} {'─'*15} {'─'*15} {'─'*12}")

    for w in wallets:
        sym = w.get("asset_symbol", "?")
        bal = float(w.get("balance", 0))
        avail = float(w.get("available_balance", 0))
        locked = bal - avail

        if bal > 0:
            has_funds = True
            marker = " ◀" if avail > 0 else ""
            print(f"  {sym:<10} {bal:>15.6f} {avail:>15.6f} {locked:>12.6f}{marker}")
            if sym in ("USD", "USDT"):
                total_usd += bal
        else:
            print(f"  {sym:<10} {'0':>15} {'0':>15} {'0':>12}")

    print()
    if has_funds:
        print(f"  💵 Total USD-equivalent: ${total_usd:.4f}")
    else:
        print("  ⚠️  No funds in any wallet!")
else:
    print(f"  ❌ Failed: {resp.get('error', {})}")

# ─── 2. TRADING PERMISSION CHECK ────────────────────────────
hr("🔑 API KEY PERMISSIONS")

# Test READ — get positions (should work for read-only keys)
read_ok = False
resp = api("GET", "/positions/margined")
if resp.get("success"):
    read_ok = True
    print("  ✅ READ permission  — Can fetch positions, balances, orders")
else:
    err = resp.get("error", {})
    if "permission" in str(err).lower() or "forbidden" in str(err).lower():
        print("  ❌ READ permission  — Denied")
    else:
        print(f"  ⚠️  READ check unclear: {err}")

# Test TRADE — try placing a tiny limit order far from market, then cancel it
trade_ok = False
print("\n  Testing TRADE permission (placing + cancelling a test order)...")

# Get current price first
ticker = api("GET", "/products/BTCUSD", auth=False)
current_price = 50000
if ticker.get("success"):
    mark = ticker["result"].get("mark_price")
    if mark:
        current_price = float(mark)

# Place a limit buy at 50% below market (will never fill)
test_price = str(int(current_price * 0.5))
test_order = {
    "product_id": int(os.getenv("PRODUCT_ID", "27")),
    "size": 1,
    "side": "buy",
    "order_type": "limit_order",
    "limit_price": test_price,
    "time_in_force": "gtc",
    "client_order_id": f"perm_test_{int(time.time())}",
}

resp = api("POST", "/orders", data=test_order)
if resp.get("success"):
    trade_ok = True
    order_id = resp["result"].get("id")
    print(f"  ✅ TRADE permission — Can place orders (test order #{order_id})")

    # Cancel the test order immediately
    cancel = api("DELETE", "/orders", data={
        "id": order_id,
        "product_id": test_order["product_id"]
    })
    if cancel.get("success"):
        print(f"  ✅ Test order cancelled successfully")
    else:
        print(f"  ⚠️  Could not cancel test order: {cancel.get('error', {})}")
        print(f"     Please cancel order #{order_id} manually!")
else:
    err = resp.get("error", {})
    err_code = err.get("code", "") if isinstance(err, dict) else str(err)

    if "permission" in str(err).lower() or "forbidden" in str(err).lower():
        print(f"  ❌ TRADE permission — READ-ONLY key (cannot place orders)")
    elif "insufficient" in str(err).lower() or "margin" in str(err).lower():
        trade_ok = True
        print(f"  ✅ TRADE permission — Has trading rights (rejected for insufficient margin, not permissions)")
    else:
        print(f"  ⚠️  TRADE check unclear: {err}")

print()
print("  ┌─────────────────────────────────────────┐")
print(f"  │  READ access:   {'✅ YES' if read_ok else '❌ NO':>10}               │")
print(f"  │  TRADE access:  {'✅ YES' if trade_ok else '❌ NO':>10}               │")
print("  └─────────────────────────────────────────┘")

# ─── 3. OPEN POSITIONS ──────────────────────────────────────
hr("📊 OPEN POSITIONS")
resp = api("GET", "/positions/margined")
if resp.get("success"):
    positions = resp.get("result", [])
    open_pos = [p for p in positions if int(p.get("size", 0)) != 0]

    if open_pos:
        for p in open_pos:
            sym = p.get("product", {}).get("symbol", p.get("product_id", "?"))
            size = p.get("size", 0)
            side = "LONG" if int(size) > 0 else "SHORT"
            entry = p.get("entry_price", "?")
            margin = p.get("margin", "?")
            pnl = p.get("realized_pnl", "0")
            upnl = p.get("unrealized_pnl", "0")
            liq = p.get("liquidation_price", "?")

            print(f"  {sym} | {side} {abs(int(size))} contracts")
            print(f"    Entry: ${entry}  |  Margin: ${margin}")
            print(f"    Unrealized PnL: ${upnl}  |  Realized PnL: ${pnl}")
            print(f"    Liquidation: ${liq}")
            print()
    else:
        print("  No open positions")
else:
    print(f"  ❌ Failed: {resp.get('error', {})}")

# ─── 4. ACTIVE ORDERS ───────────────────────────────────────
hr("📋 ACTIVE ORDERS")
resp = api("GET", "/orders", params={"state": "open"})
if resp.get("success"):
    orders = resp.get("result", [])
    if orders:
        print(f"  Found {len(orders)} active order(s):\n")
        for o in orders[:10]:
            oid = o.get("id", "?")
            sym = o.get("product", {}).get("symbol", o.get("product_id", "?"))
            side = o.get("side", "?").upper()
            otype = o.get("order_type", "?")
            size = o.get("size", "?")
            price = o.get("limit_price", o.get("stop_price", "market"))
            state = o.get("state", "?")
            print(f"  #{oid} | {sym} | {side} {size} @ {price} ({otype}) — {state}")
    else:
        print("  No active orders")
else:
    print(f"  ❌ Failed: {resp.get('error', {})}")

# ─── 5. MARGIN & LEVERAGE INFO ──────────────────────────────
hr("⚙️  PRODUCT & LEVERAGE")
product_id = int(os.getenv("PRODUCT_ID", "27"))
resp = api("GET", f"/products/BTCUSD", auth=False)
if resp.get("success"):
    p = resp["result"]
    print(f"  Symbol          : {p.get('symbol')}")
    print(f"  Product ID      : {p.get('id')}")
    print(f"  Contract Value  : {p.get('contract_value')} BTC")
    print(f"  Tick Size       : {p.get('tick_size')}")
    print(f"  Mark Price      : ${float(p.get('mark_price', 0)):,.2f}")
    print(f"  Spot Price      : ${float(p.get('spot_price', 0)):,.2f}")
    print(f"  Max Leverage    : {p.get('max_leverage_notional', '?')}x")
    print(f"  Maintenance Mrg : {p.get('maintenance_margin', '?')}")

# Check current leverage
resp = api("GET", "/orders/leverage", params={"product_id": str(product_id)})
if resp.get("success"):
    lev = resp.get("result", {})
    print(f"  Your Leverage   : {lev.get('leverage', '?')}x")
else:
    print(f"  Your Leverage   : (could not fetch)")

# ─── SUMMARY ────────────────────────────────────────────────
hr("SUMMARY")
print(f"  💰 Available trading funds: ${total_usd:.4f}")
print(f"  🔑 Read: {'✅' if read_ok else '❌'}  |  Trade: {'✅' if trade_ok else '❌'}")
if total_usd < 1:
    print("  ⚠️  Balance is very low — fund your account for trading!")
print()
