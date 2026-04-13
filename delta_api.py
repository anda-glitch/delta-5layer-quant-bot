"""
Delta Exchange REST API Client.
Handles authentication, request signing, and all API interactions.
"""

import hashlib
import hmac
import json
import time
import requests
import logging
from typing import Optional, Dict, Any, List

logger = logging.getLogger("delta_bot.api")


class DeltaExchangeAPI:
    """Low-level Delta Exchange REST API client with HMAC authentication."""

    def __init__(self, base_url: str, api_key: str = "", api_secret: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.api_secret = api_secret
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "python-delta-bot/1.0",
        })
        self.dry_run = not (api_key and api_secret)
        self.time_offset = 0
        if not self.dry_run:
            self._sync_time()
        
        if self.dry_run:
            logger.warning("API credentials not set — running in DRY-RUN mode")

    # ─── Authentication ──────────────────────────────────────────────

    def _sync_time(self):
        """Calculate offset between local clock and server clock."""
        try:
            # Using public products endpoint to get server time from headers
            resp = requests.get(f"{self.base_url}/v2/products", timeout=5)
            server_date = resp.headers.get("Date")
            if server_date:
                # Parse GMT string: Sat, 11 Apr 2026 09:19:40 GMT
                from email.utils import parsedate_to_datetime
                server_dt = parsedate_to_datetime(server_date)
                server_ts = int(server_dt.timestamp())
                local_ts = int(time.time())
                self.time_offset = server_ts - local_ts
                logger.info(f"🕒 Clock sync: Offset {self.time_offset}s (Server: {server_ts}, Local: {local_ts})")
        except Exception as e:
            logger.warning(f"Clock sync failed: {e}. Using local time.")

    def _generate_signature(self, method: str, path: str, query_string: str = "", payload: str = "") -> Dict[str, str]:
        """Generate HMAC-SHA256 signature with clock-drift adjustment."""
        timestamp = str(int(time.time() + self.time_offset))
        signature_data = method + timestamp + path + query_string + payload
        signature = hmac.new(
            bytes(self.api_secret, "utf-8"),
            bytes(signature_data, "utf-8"),
            hashlib.sha256,
        ).hexdigest()

        return {
            "api-key": self.api_key,
            "timestamp": timestamp,
            "signature": signature,
        }

    # ─── Core Request Methods ────────────────────────────────────────

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
        auth: bool = False,
    ) -> Dict[str, Any]:
        """Make an API request with optional authentication."""
        url = f"{self.base_url}/v2{path}"
        query_string = ""
        payload = ""

        if params:
            query_string = "?" + "&".join(f"{k}={v}" for k, v in params.items())
        if data:
            payload = json.dumps(data, separators=(",", ":"))

        headers = {}
        if auth:
            if self.dry_run:
                logger.info(f"[DRY-RUN] {method} {path} — skipped (no credentials)")
                return {"success": True, "result": None, "_dry_run": True}
            headers = self._generate_signature(method, f"/v2{path}", query_string, payload)

        try:
            response = self.session.request(
                method=method,
                url=url + (query_string if params else ""),
                data=payload if data else None,
                headers=headers,
                timeout=(5, 30),
            )

            if response.status_code == 429:
                retry_after = response.headers.get("X-RATE-LIMIT-RESET", "5000")
                wait_ms = int(retry_after)
                logger.warning(f"Rate limited — waiting {wait_ms}ms")
                time.sleep(wait_ms / 1000)
                return self._request(method, path, params, data, auth)

            if not response.text.strip():
                # For endpoints that return empty success responses (like set_leverage in some cases)
                return {"success": True, "result": None}

            try:
                result = response.json()
            except json.JSONDecodeError:
                if response.status_code == 404:
                    return {"success": False, "error": {"code": "not_found", "message": "Endpoint not found"}}
                logger.error(f"Malformed JSON response: {response.text}")
                return {"success": False, "error": {"code": "malformed_json", "message": response.text}}

            if not result.get("success", False):
                error = result.get("error", {})
                
                # AUTO-CORRECTION: Handle clock drift / expired signature
                if error.get("code") == "expired_signature" and not getattr(self, "_retrying", False):
                    server_time = error.get("context", {}).get("server_time")
                    if server_time:
                        old_offset = self.time_offset
                        self.time_offset = int(server_time) - int(time.time())
                        logger.warning(f"⏰ Signature expired! Auto-correcting clock drift: {old_offset}s -> {self.time_offset}s. Retrying...")
                        
                        # Mark so we don't recursive loop
                        self._retrying = True
                        try:
                            return self._request(method, path, params, data, auth)
                        finally:
                            self._retrying = False
                
                logger.error(f"API Error: {error}")

            return result

        except requests.exceptions.Timeout:
            logger.error(f"Request timeout: {method} {path}")
            return {"success": False, "error": {"code": "timeout"}}
        except requests.exceptions.ConnectionError:
            logger.error(f"Connection error: {method} {path}")
            return {"success": False, "error": {"code": "connection_error"}}
        except Exception as e:
            logger.error(f"Request failed: {e}")
            return {"success": False, "error": {"code": "unknown", "message": str(e)}}

    # ─── Public Market Data ──────────────────────────────────────────

    def get_product(self, symbol: str) -> Dict[str, Any]:
        """Get product details by symbol."""
        return self._request("GET", f"/products/{symbol}")

    def get_ticker(self, symbol: str) -> Dict[str, Any]:
        """Get ticker data for a symbol."""
        return self._request("GET", f"/tickers/{symbol}")

    # Map user-friendly resolution to API format and seconds
    RESOLUTION_MAP = {
        "1": ("1m", 60), "3": ("3m", 180), "5": ("5m", 300),
        "15": ("15m", 900), "30": ("30m", 1800),
        "60": ("1h", 3600), "120": ("2h", 7200), "240": ("4h", 14400),
        "360": ("6h", 21600), "720": ("12h", 43200),
        "D": ("1d", 86400), "W": ("1w", 604800),
        # Also accept the API format directly
        "1m": ("1m", 60), "3m": ("3m", 180), "5m": ("5m", 300),
        "15m": ("15m", 900), "30m": ("30m", 1800),
        "1h": ("1h", 3600), "2h": ("2h", 7200), "4h": ("4h", 14400),
        "6h": ("6h", 21600), "12h": ("12h", 43200),
        "1d": ("1d", 86400), "1w": ("1w", 604800),
    }

    def get_candles(
        self,
        symbol: str,
        resolution: str = "5",
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Get historical OHLC candles.

        Args:
            symbol: e.g. "BTCUSD"
            resolution: "1", "5", "15", "30", "60" or "1m", "5m", "1h", "1d"
            start: Unix timestamp
            end: Unix timestamp
        """
        api_resolution, interval_secs = self.RESOLUTION_MAP.get(
            resolution, ("5m", 300)
        )

        now = int(time.time())
        if end is None:
            end = now
        if start is None:
            start = end - (interval_secs * 50)
        # India vs Global endpoint routing
        is_india = "india" in str(self.base_url)
        path = "/history/candles" if is_india else "/chart/history"
        
        params = {
            "symbol": symbol,
            "resolution": api_resolution,
        }
        if is_india:
            params.update({"start": str(start), "end": str(end)})
        else:
            params.update({"from": str(start), "to": str(end)})
            
        try:
            r = self._request("GET", path, params=params)
            # v4.2 Hard Residency Guard: If India returns very few candles, bridge to Global.
            # Lowered from 250 to 50 to support 1H timeframe (India returns ~50-100 bars for 1H).
            result_len = len(r.get("result", []))
            if r.get("success") and result_len >= 50: 
                return r
            elif r.get("success"):
                logger.warning(f"⚠️  [RESIDENCY GUARD] Regional cache shallow ({result_len} bars). Discarding and bridging to Global...")
        except Exception as e:
            logger.warning(f"Regional data fetch failed, bridging to Global: {e}")

        # Global Fallback Bridge (High Fidelity)
        try:
            # v4.2 Global Sync: Remap Indian strings to Global numeric resolutions
            global_res_map = {
                "1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30",
                "1h": "60", "2h": "120", "4h": "240", "1d": "1D"
            }
            # Use api_resolution for primary, but fallback to map if needed
            global_res = global_res_map.get(resolution, global_res_map.get(api_resolution, "5"))

            # Use Public V2 History endpoint on Global
            global_url = "https://api.delta.exchange/v2/history/candles"
            symbol_str = str(symbol)
            fallback_symbol = "BTCUSDT" if "BTC" in symbol_str else symbol_str
            
            # Global V2 uses 'start'/'end' just like India but has much deeper history
            global_params = {
                "symbol": fallback_symbol,
                "resolution": global_res,
                "start": str(start),
                "end": str(end)
            }
            
            resp = requests.get(global_url, params=global_params, timeout=10)
            if resp.status_code == 200:
                res = resp.json().get("result")
                if res and len(res) > 0:
                    logger.info(f"🌐 Global Bridge Success: Pulled {len(res)} bars for {symbol} (Res: {global_res})")
                    return {"success": True, "result": res}
        except Exception as e:
            logger.error(f"Global Bridge Failure: {e}")
            
        return {"success": False, "error": "All data sources exhausted"}

    def get_orderbook(self, product_id: int) -> Dict[str, Any]:
        """Get L2 orderbook."""
        return self._request("GET", f"/l2orderbook/{product_id}")

    def get_recent_trades(self, symbol: str) -> Dict[str, Any]:
        """Get recent trades for a symbol."""
        return self._request("GET", f"/trades/{symbol}")

    # ─── Authenticated: Account ──────────────────────────────────────

    def get_wallet_balances(self) -> Dict[str, Any]:
        """Get wallet balances."""
        return self._request("GET", "/wallet/balances", auth=True)

    def get_positions(self, product_id: Optional[int] = None) -> Dict[str, Any]:
        """Get open positions."""
        params = {}
        if product_id:
            params["product_id"] = str(product_id)
        return self._request("GET", "/positions/margined", params=params, auth=True)

    def get_orders(self, product_id: Optional[int] = None, state: str = "open") -> Dict[str, Any]:
        """Get all orders, optionally filtered by product and state."""
        params = {"state": state}
        if product_id:
            params["product_id"] = str(product_id)
        return self._request("GET", "/orders", params=params, auth=True)

    def get_position(self, product_id: int) -> Dict[str, Any]:
        """Get a specific position."""
        return self._request("GET", f"/positions", params={"product_id": str(product_id)}, auth=True)

    # ─── Authenticated: Orders ───────────────────────────────────────

    def place_order(
        self,
        product_id: int,
        size: int,
        side: str,
        order_type: str = "market_order",
        limit_price: Optional[str] = None,
        bracket_stop_loss_price: Optional[str] = None,
        bracket_stop_loss_limit_price: Optional[str] = None,
        bracket_take_profit_price: Optional[str] = None,
        bracket_take_profit_limit_price: Optional[str] = None,
        time_in_force: str = "gtc",
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Place a new order with optional bracket (TP/SL).

        Args:
            product_id: Product ID (27 for BTCUSD)
            size: Number of contracts
            side: "buy" or "sell"
            order_type: "market_order" or "limit_order"
            limit_price: Required for limit orders
            bracket_stop_loss_price: Stop loss trigger price
            bracket_stop_loss_limit_price: Stop loss limit price
            bracket_take_profit_price: Take profit trigger price
            bracket_take_profit_limit_price: Take profit limit price
            time_in_force: "gtc", "ioc", "fok"
            client_order_id: Custom order identifier
        """
        body = {
            "product_id": product_id,
            "size": size,
            "side": side,
            "order_type": order_type,
            "time_in_force": time_in_force,
        }

        if limit_price:
            body["limit_price"] = limit_price
        if bracket_stop_loss_price:
            body["bracket_stop_loss_price"] = bracket_stop_loss_price
        if bracket_stop_loss_limit_price:
            body["bracket_stop_loss_limit_price"] = bracket_stop_loss_limit_price
        if bracket_take_profit_price:
            body["bracket_take_profit_price"] = bracket_take_profit_price
        if bracket_take_profit_limit_price:
            body["bracket_take_profit_limit_price"] = bracket_take_profit_limit_price
        if client_order_id:
            body["client_order_id"] = client_order_id

        logger.info(f"Placing order: {side.upper()} {size} contracts @ {order_type}")
        result = self._request("POST", "/orders", data=body, auth=True)
        logger.info(f"Order response: {result}")
        return result

    def place_bracket_order(
        self,
        product_id: int,
        stop_loss_price: str,
        take_profit_price: str,
        stop_loss_limit_price: Optional[str] = None,
        take_profit_limit_price: Optional[str] = None,
        bracket_stop_trigger_method: str = "last_traded_price",
    ) -> Dict[str, Any]:
        """Place a bracket order on an existing position."""
        body = {
            "product_id": product_id,
            "bracket_stop_trigger_method": bracket_stop_trigger_method,
            "stop_loss_order": {
                "order_type": "market_order",
                "stop_price": stop_loss_price,
            },
            "take_profit_order": {
                "order_type": "market_order",
                "stop_price": take_profit_price,
            },
        }
        if stop_loss_limit_price:
            body["stop_loss_order"]["order_type"] = "limit_order"
            body["stop_loss_order"]["limit_price"] = stop_loss_limit_price
        if take_profit_limit_price:
            body["take_profit_order"]["order_type"] = "limit_order"
            body["take_profit_order"]["limit_price"] = take_profit_limit_price

        return self._request("POST", "/orders/bracket", data=body, auth=True)

    def cancel_order(self, order_id: int, product_id: int) -> Dict[str, Any]:
        """Cancel an order."""
        body = {"id": order_id, "product_id": product_id}
        return self._request("DELETE", "/orders", data=body, auth=True)

    def cancel_all_orders(self, product_id: Optional[int] = None) -> Dict[str, Any]:
        """Cancel all open orders."""
        body = {}
        if product_id:
            body["product_id"] = product_id
        return self._request("DELETE", "/orders/all", data=body, auth=True)

    def get_active_orders(self, product_id: Optional[int] = None) -> Dict[str, Any]:
        """Get active orders."""
        params = {}
        if product_id:
            params["product_id"] = str(product_id)
            params["state"] = "open"
        return self._request("GET", "/orders", params=params, auth=True)

    def get_order_history(self, product_id: Optional[int] = None, page_size: int = 20) -> Dict[str, Any]:
        """Get order history."""
        params = {"page_size": str(page_size)}
        if product_id:
            params["product_id"] = str(product_id)
        return self._request("GET", "/orders/history", params=params, auth=True)

    def get_fills(self, product_id: Optional[int] = None, page_size: int = 20) -> Dict[str, Any]:
        """Get recent fills."""
        params = {"page_size": str(page_size)}
        if product_id:
            params["product_id"] = str(product_id)
        return self._request("GET", "/fills/history", params=params, auth=True)

    def amend_order(self, order_id: int, product_id: int, **kwargs) -> Dict[str, Any]:
        """
        Amend an existing open order. Useful for trailing stops.
        
        Args:
            order_id: ID of the order to amend
            product_id: ID of the product
            kwargs: Fields to update (e.g., stop_loss_price, limit_price)
        """
        body = {
            "id": order_id,
            "product_id": product_id,
            **kwargs
        }
        logger.info(f"Amending order {order_id}: {kwargs}")
        return self._request("PUT", "/orders", data=body, auth=True)

    # ─── Leverage ────────────────────────────────────────────────────

    def set_leverage(self, product_id: int, leverage: str) -> Dict[str, Any]:
        """
        Set leverage for a product.

        Args:
            product_id: Product ID (27 for BTCUSD)
            leverage: Leverage value as string (e.g. "10", "20", "50")
        """
        body = {
            "product_id": product_id,
            "leverage": leverage,
        }
        logger.info(f"Setting leverage to {leverage}x for product {product_id}")
        return self._request("POST", "/orders/leverage", data=body, auth=True)

    def get_leverage(self, product_id: int) -> Dict[str, Any]:
        """Get current leverage for a product."""
        params = {"product_id": str(product_id)}
        return self._request("GET", "/orders/leverage", params=params, auth=True)
