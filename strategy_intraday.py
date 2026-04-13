"""
Intraday BTC Strategy — RSI Divergence + CVD
+EV Config: 41.7% WR, PF 1.83, Sharpe +1.17 on 1H timeframe
"""

import os
import threading
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from config import Config
from delta_api import DeltaExchangeAPI

logger = logging.getLogger("delta_bot.strategy_intraday")

class IntradayStrategy:
    def __init__(self, api: DeltaExchangeAPI, config: Config):
        self.api = api
        self.config = config
        self._lock = threading.Lock()

        # Trade state
        self.daily_trade_count: int = 0
        self.last_trade_day: str = ""
        self.current_position: Optional[str] = None
        self.entry_price: float = 0.0
        self.last_trade_bar: int = -999
        self.bar_counter: int = 0
        self.entry_time: Optional[datetime] = None
        self.pos_qty: int = 0

        # Risk state
        self._consecutive_losses: int = 0
        self._open_order_id: Optional[int] = None
        self._stop_loss: float = 0.0
        self._take_profit: float = 0.0
        self._risk_distance: float = 0.0   # 1R distance in price (for breakeven trigger)
        self._breakeven_triggered: bool = False  # True once SL moved to entry

        # Product info
        self.tick_size: float = 0.5
        self.contract_value: float = 0.001
        self.product_id: int = config.product_id

        # Strategy parameters — RSI Divergence + CVD (1H)
        self.rsi_period = 14
        self.rsi_os = 30.0            # Oversold threshold
        self.rsi_ob = 70.0            # Overbought threshold
        self.rsi_zone_width = 15.0    # RSI must be within OS/OB + this
        self.div_lookback = 10        # Bars to scan for divergence pivots
        self.cvd_lookback = 20        # CVD rolling window
        self.ema_trend = 50           # Trend EMA for direction context
        self.stop_atr = 1.5           # Tighter stops for divergence
        self.tp_rr = 4.0              # 4:1 RR — the winning config
        self.risk_per_trade = float(os.getenv("RISK_PER_TRADE", "0.01"))
        self.max_hold_bars = 168      # Hold for up to 1 week (168 hours)
        self.min_bars_between = 3
        self.adx_threshold = 0.0      # No ADX filter (divergence works in ranging)
        self.cooldown_after_loss = 2
        self.vol_threshold = 2.5
        self.vol_lookback = 50
        self.cooldown_minutes = int(os.getenv("COOLDOWN_MINUTES", "15"))
        self.last_close_time: Optional[datetime] = None

        # Data buffers (1H candles)
        self._1h_closes: List[float] = []
        self._1h_highs: List[float] = []
        self._1h_lows: List[float] = []
        self._1h_volumes: List[float] = []

        # RSI divergence state
        self._rsi_values: List[float] = []
        self._cvd_value: float = 0.0

        # State tracking
        self.cooldown_until: int = 0
        self.hold_bars: int = 0

        self.layer_state: Dict[str, Any] = {
            "price": 0.0,
            "rsi": 0.0,
            "cvd": 0.0,
            "ema_trend": 0.0,
            "atr": 0.0,
            "regime": "neutral",
            "api_connected": True,
            "last_sync": "Never",
            "action_status": "INITIALIZING",
            "action_reason": "Starting up...",
            "error": None,
            "divergence": "NONE",
        }

        logger.info(f"RSI Divergence + CVD Strategy initialized: {config.symbol}")

    def initialize(self) -> bool:
        try:
            # Fetch product info
            resp = self.api.get_product(self.config.symbol)
            if resp.get("success"):
                p = resp.get("result", {})
                self.tick_size = float(p.get("tick_size", 0.5))
                self.contract_value = float(p.get("contract_value", 0.001))
            else:
                return False

            # Set leverage
            lev_resp = self.api.set_leverage(self.config.product_id, str(self.config.leverage))
            if lev_resp.get("success"):
                logger.info(f"Leverage set to {self.config.leverage}x")
            else:
                logger.warning(f"Could not set leverage: {lev_resp.get('error')}")

            # Recover last trade close time for cooldown persistence
            try:
                hist_resp = self.api.get_orders(self.config.product_id, state="closed")
                if hist_resp.get("success"):
                    closed_orders = hist_resp.get("result", [])
                    if closed_orders:
                        # Find the most recent order that represents a trade closure
                        # Usually the last one in the list (or we sort by updated_at)
                        latest = sorted(closed_orders, key=lambda x: x.get('updated_at', ''), reverse=True)[0]
                        ts_str = latest.get('updated_at', '').replace('Z', '+00:00')
                        if ts_str:
                            self.last_close_time = datetime.fromisoformat(ts_str)
                            logger.info(f"Recovered last trade close time: {self.last_close_time}")
            except Exception as e:
                logger.warning(f"Could not recover trade history: {e}")

            return True
        except Exception as e:
            logger.error(f"Init error: {e}")
            return False

    def _calculate_atr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
        """Calculate ATR from OHLC arrays."""
        if len(close) < period + 1:
            return 0.0
        hl = high - low
        hc = np.abs(high[1:] - close[:-1])
        lc = np.abs(low[1:] - close[:-1])
        tr = np.maximum(hl[1:], np.maximum(hc, lc))
        return float(np.mean(tr[-period:]))

    def _calculate_rsi(self, closes: np.ndarray, period: int = 14) -> float:
        """Calculate RSI from close prices."""
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])
        if avg_loss < 1e-10:
            return 100.0
        rs = avg_gain / avg_loss
        return float(100 - (100 / (1 + rs)))

    def _calculate_cvd(self, closes: np.ndarray, opens: np.ndarray,
                       highs: np.ndarray, lows: np.ndarray,
                       volumes: np.ndarray, lookback: int = 20) -> float:
        """Calculate Cumulative Volume Delta (buying vs selling pressure)."""
        if len(closes) < lookback:
            return 0.0
        body = closes - opens
        body_ratio = body / (highs - lows + 1e-10)
        vol_delta = body_ratio * volumes
        return float(np.sum(vol_delta[-lookback:]))

    def _check_rsi_divergence(self, closes: np.ndarray, highs: np.ndarray,
                               lows: np.ndarray, rsi_vals: np.ndarray,
                               cvd: float) -> Optional[str]:
        """Check for RSI divergence.
        
        Bullish: Price lower-low + RSI higher-low → long
        Bearish: Price higher-high + RSI lower-high → short
        """
        lb = self.div_lookback
        if len(closes) < lb * 2 + 1 or len(rsi_vals) < lb * 2 + 1:
            return None

        cur_rsi = rsi_vals[-1]
        
        # Current window pivots
        price_low = np.min(lows[-lb:])
        price_high = np.max(highs[-lb:])
        rsi_low = np.min(rsi_vals[-lb:])
        rsi_high = np.max(rsi_vals[-lb:])
        
        # Previous window pivots
        prev_price_low = np.min(lows[-2*lb:-lb])
        prev_price_high = np.max(highs[-2*lb:-lb])
        prev_rsi_low = np.min(rsi_vals[-2*lb:-lb])
        prev_rsi_high = np.max(rsi_vals[-2*lb:-lb])

        # Bullish Divergence: price lower-low + RSI higher-low
        if (price_low < prev_price_low and
            rsi_low > prev_rsi_low and
            cur_rsi < self.rsi_os + self.rsi_zone_width and
            cvd > 0):  # CVD confirms buying pressure
            return "long"

        # Bearish Divergence: price higher-high + RSI lower-high
        if (price_high > prev_price_high and
            rsi_high < prev_rsi_high and
            cur_rsi > self.rsi_ob - self.rsi_zone_width and
            cvd < 0):  # CVD confirms selling pressure
            return "short"

        return None


    def _round_price(self, price: float) -> float:
        return round(price / self.tick_size) * self.tick_size

    def _close_position_market(self) -> Dict[str, Any]:
        """Close open position via a market order on opposite side."""
        try:
            pos_resp = self.api.get_positions(self.config.product_id)
            if not pos_resp.get("success"):
                return {"success": False, "error": "Could not fetch position"}
            pos = pos_resp.get("result", [])
            if not pos or abs(float(pos[0].get("size", 0))) == 0:
                return {"success": True, "result": "No position to close"}
            size = abs(int(float(pos[0].get("size", 0))))
            side = pos[0].get("side", "")
            close_side = "sell" if side == "buy" else "buy"
            return self.api.place_order(
                product_id=self.config.product_id,
                size=size,
                side=close_side,
                order_type="market_order"
            )
        except Exception as e:
            logger.error(f"Close position error: {e}")
            return {"success": False, "error": str(e)}

    def tick(self) -> Dict[str, Any]:
        """Main strategy execution — called every hour (1H candles)"""
        status = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": self.config.symbol,
            "action": "WAIT",
            "price": 0,
            "signal": "NONE",
            "error": None
        }

        try:
            with self._lock:
                # Reset daily trade count at start of new day
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                if self.last_trade_day != today:
                    self.daily_trade_count = 0
                    self.last_trade_day = today

                self.bar_counter += 1

                # Fetch 1H candles (300 hours of history)
                import time as _time
                _end = int(_time.time())
                _start = _end - (300 * 3600)  # 300 hours back
                candles_resp = self.api.get_candles(self.config.symbol, "1h", start=_start, end=_end)
                if not candles_resp.get("success"):
                    err = candles_resp.get("error", "No data")
                    status["error"] = err
                    self.layer_state["error"] = f"Market Data Error: {err}"
                    return status

                res = candles_resp.get("result", [])
                if not isinstance(res, list) or len(res) < 30:
                    status["error"] = "Insufficient candle data"
                    return status

                df = pd.DataFrame(res)
                required_cols = {'close', 'high', 'low', 'open', 'volume'}
                if not required_cols.issubset(df.columns):
                    status["error"] = f"Missing columns: {required_cols - set(df.columns)}"
                    return status

                self._1h_closes = df['close'].astype(float).tolist()
                self._1h_highs  = df['high'].astype(float).tolist()
                self._1h_lows   = df['low'].astype(float).tolist()
                self._1h_volumes = df['volume'].astype(float).tolist()
                opens = df['open'].astype(float).values

                cur_px = self._1h_closes[-1]
                status["price"] = cur_px

                # Sync position from exchange
                pos_resp = self.api.get_positions(self.config.product_id)
                if pos_resp.get("success"):
                    self.layer_state["api_connected"] = True
                    self.layer_state["error"] = None
                    pos = pos_resp.get("result", [])
                    if pos and abs(float(pos[0].get("size", 0))) > 0:
                        self.current_position = "long" if float(pos[0].get("size", 0)) > 0 else "short"
                        self.pos_qty = abs(int(float(pos[0].get("size", 0))))
                        self.entry_price = float(pos[0].get("entry_price", self.entry_price))
                        if self.entry_time is None:
                            self.entry_time = datetime.now(timezone.utc)
                        # Sync SL/TP from open orders if they are currently 0
                        if self._stop_loss == 0 or self._take_profit == 0:
                            orders_resp = self.api.get_orders(self.config.product_id)
                            if orders_resp.get("success"):
                                for o in orders_resp.get("result", []):
                                    if o.get("bracket_order") == "stop_loss_order" or o.get("order_type") == "stop_market":
                                        self._stop_loss = float(o.get("stop_price") or o.get("limit_price") or 0)
                                    elif o.get("bracket_order") == "take_profit_order" or o.get("order_type") == "take_profit_market":
                                        self._take_profit = float(o.get("stop_price") or o.get("limit_price") or 0)
                    else:
                        if self.current_position is not None:
                            logger.info("Position closed — applying cooldown")
                            self.cooldown_until = self.cooldown_after_loss
                            self.last_close_time = datetime.now(timezone.utc)
                            self._consecutive_losses += 1
                        self.current_position = None
                        self.hold_bars = 0
                        self._stop_loss = 0.0
                        self._take_profit = 0.0
                        self._risk_distance = 0.0
                        self._breakeven_triggered = False
                else:
                    self.layer_state["api_connected"] = False
                    err_code = pos_resp.get("error", {}).get("code") if isinstance(pos_resp.get("error"), dict) else pos_resp.get("error")
                    if err_code == "ip_not_whitelisted_for_api_key":
                        self.layer_state["error"] = "IP BLOCKED — Whitelist required"
                        self.layer_state["action_status"] = "IP BLOCKED"
                        self.layer_state["action_reason"] = "Your IP changed. Update Delta API settings."
                        status["action"] = "IP BLOCKED"
                    else:
                        self.layer_state["error"] = f"Private API Error: {err_code}"
                        self.layer_state["action_status"] = "API ERROR"
                        self.layer_state["action_reason"] = str(err_code)
                    status["error"] = self.layer_state["error"]

                # ── Compute Indicators ──
                c = np.array(self._1h_closes[-300:])
                h = np.array(self._1h_highs[-300:])
                l = np.array(self._1h_lows[-300:])
                v = np.array(self._1h_volumes[-300:])
                o = opens[-300:] if len(opens) >= 300 else opens

                # ATR
                atr = self._calculate_atr(h, l, c, 14)

                # RSI
                rsi = self._calculate_rsi(c, self.rsi_period)

                # RSI series for pivot detection
                rsi_series = []
                for j in range(max(0, len(c) - 60), len(c)):
                    rsi_series.append(self._calculate_rsi(c[:j+1], self.rsi_period))
                rsi_arr = np.array(rsi_series)

                # CVD
                cvd = self._calculate_cvd(c, o, h, l, v, self.cvd_lookback)

                # Trend EMA
                closes_s = pd.Series(self._1h_closes)
                ema_trend = float(closes_s.ewm(span=self.ema_trend, adjust=False).mean().iloc[-1])

                # Check for divergence
                div_signal = self._check_rsi_divergence(c, h, l, rsi_arr, cvd)
                div_label = "BULL DIV" if div_signal == "long" else ("BEAR DIV" if div_signal == "short" else "NONE")

                regime = "bullish" if cur_px > ema_trend else "bearish"

                self.layer_state.update({
                    "price": cur_px,
                    "rsi": rsi,
                    "cvd": cvd,
                    "ema_trend": ema_trend,
                    "atr": atr,
                    "regime": regime,
                    "divergence": div_label,
                    "last_sync": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    "action_status": "ANALYZING",
                    "action_reason": "",
                    "hold_bars": self.hold_bars
                })

                # --- Position management ---
                if self.current_position:
                    if self.entry_time is None:
                        self.entry_time = datetime.now(timezone.utc)
                    
                    elapsed = datetime.now(timezone.utc) - self.entry_time
                    self.hold_bars = int(elapsed.total_seconds() / 3600)  # 1H bars
                    
                    # --- Breakeven Trailing Stop ("Free Ride" Trigger) ---
                    if not self._breakeven_triggered and self._risk_distance > 0:
                        if self.current_position == "long":
                            profit_dist = cur_px - self.entry_price
                        else:
                            profit_dist = self.entry_price - cur_px
                        
                        if profit_dist >= self._risk_distance:
                            new_sl = self._round_price(self.entry_price)
                            logger.info(f"🛡️ FREE RIDE: Moving SL to breakeven ${new_sl:.0f} (was ${self._stop_loss:.0f})")
                            try:
                                bracket_resp = self.api.place_bracket_order(
                                    product_id=self.config.product_id,
                                    stop_loss_price=str(new_sl),
                                    take_profit_price=str(self._round_price(self._take_profit)),
                                )
                                if bracket_resp.get("success"):
                                    self._stop_loss = new_sl
                                    self._breakeven_triggered = True
                                    logger.info("✅ Breakeven stop set successfully")
                                else:
                                    logger.warning(f"Breakeven stop failed: {bracket_resp.get('error')}")
                            except Exception as e:
                                logger.error(f"Breakeven stop error: {e}")
                    
                    pos_type = self.current_position.upper()
                    be_tag = " [FREE RIDE]" if self._breakeven_triggered else ""
                    self.layer_state["hold_bars"] = self.hold_bars
                    self.layer_state["action_status"] = f"HOLD {pos_type}{be_tag}"
                    self.layer_state["action_reason"] = f"Held {self.hold_bars}/{self.max_hold_bars}h | SL ${self._stop_loss:,.0f} | TP ${self._take_profit:,.0f}"
                    status["action"] = f"HOLD {pos_type}"

                    if self.hold_bars >= self.max_hold_bars:
                        self.layer_state["action_status"] = "EXITING"
                        self.layer_state["action_reason"] = f"Max hold time reached ({self.max_hold_bars} hours)"
                        result = self._close_position_market()
                        status["action"] = "MAX HOLD EXIT"
                        if result.get("success"):
                            self.current_position = None
                            self.hold_bars = 0
                            self._stop_loss = 0.0
                            self._take_profit = 0.0
                            self._risk_distance = 0.0
                            self._breakeven_triggered = False
                            self.entry_time = None
                            self.last_close_time = datetime.now(timezone.utc)
                            self.cooldown_until = self.cooldown_after_loss
                        else:
                            logger.error(f"Max hold exit failed: {result.get('error')}")
                    return status

                # --- Cooldown ---
                if self.last_close_time:
                    elapsed_min = (datetime.now(timezone.utc) - self.last_close_time).total_seconds() / 60
                    if elapsed_min < self.cooldown_minutes:
                        rem = int(self.cooldown_minutes - elapsed_min)
                        status["action"] = f"COOLDOWN ({rem}m)"
                        self.layer_state["action_status"] = "COOLDOWN"
                        self.layer_state["action_reason"] = f"Waiting {rem} more minutes"
                        return status

                if self.cooldown_until > 0:
                    self.cooldown_until -= 1
                    status["action"] = f"COOLDOWN ({self.cooldown_until})"
                    self.layer_state["action_status"] = "COOLDOWN"
                    self.layer_state["action_reason"] = f"Waiting {self.cooldown_until} more bars"
                    return status

                # --- Minimum Balance Protection ---
                if self.config.trading_capital < 0.75:
                    status["action"] = "HALTED"
                    self.layer_state["action_status"] = "HALTED"
                    self.layer_state["action_reason"] = f"Balance too low to trade (${self.config.trading_capital:.2f})"
                    return status

                # --- Daily trade limit (max 4) ---
                if self.daily_trade_count >= self.config.max_daily_trades:
                    status["action"] = "DAILY LIMIT"
                    self.layer_state["action_status"] = "WAITING"
                    self.layer_state["action_reason"] = f"Daily limit ({self.daily_trade_count}/{self.config.max_daily_trades})"
                    return status

                # --- Min bars between trades ---
                bars_since_last = self.bar_counter - self.last_trade_bar
                if bars_since_last < self.min_bars_between:
                    status["action"] = "WAIT"
                    self.layer_state["action_status"] = "WAITING"
                    self.layer_state["action_reason"] = f"Too soon ({bars_since_last}/{self.min_bars_between}h)"
                    return status

                # ══════════════════════════════════════════
                # ENTRY: RSI Divergence + CVD Confirmation
                # ══════════════════════════════════════════
                if div_signal is None:
                    self.layer_state["action_status"] = "SCANNING"
                    self.layer_state["action_reason"] = f"RSI {rsi:.0f} | CVD {cvd:+.0f} | No Divergence"
                else:
                    entry_side = "buy" if div_signal == "long" else "sell"
                    trigger = "RSI_DIV_BULL" if div_signal == "long" else "RSI_DIV_BEAR"
                    logger.info(f"🎯 DIVERGENCE DETECTED: {trigger} | RSI: {rsi:.1f} | CVD: {cvd:+.0f}")

                    mark_px = self._get_mark_price(cur_px)
                    stop_dist = self.stop_atr * atr
                    if div_signal == "long":
                        stop_loss = mark_px - stop_dist
                        take_profit = mark_px + self.tp_rr * stop_dist
                    else:
                        stop_loss = mark_px + stop_dist
                        take_profit = mark_px - self.tp_rr * stop_dist

                    qty = self._calculate_position_size(mark_px, stop_dist)
                    if qty > 0:
                        self._execute_entry(entry_side, qty, stop_loss, take_profit, mark_px)
                        status["action"] = f"ENTRY {trigger}"
                        self.layer_state["action_status"] = f"ENTRY {trigger}"
                        self.layer_state["action_reason"] = f"RSI {rsi:.0f} | CVD {cvd:+.0f} | {qty} contracts"

                return status

        except Exception as e:
            logger.error(f"Tick error: {e}", exc_info=True)
            status["error"] = str(e)
            return status

    def _get_mark_price(self, default_px: float) -> float:
        """Fetch live mark price for accurate SL/TP"""
        try:
            ticker_resp = self.api.get_ticker(self.config.symbol)
            if ticker_resp.get("success") and ticker_resp.get("result"):
                return float(
                    ticker_resp["result"].get("mark_price")
                    or ticker_resp["result"].get("close")
                    or default_px
                )
        except Exception:
            pass
        return default_px

    def _calculate_position_size(self, mark_px: float, stop_dist: float) -> int:
        """Fixed-Dollar ATR-Normalized Position Sizing.
        
        Calculates exactly how many contracts so that a full stop_dist loss
        equals exactly (capital * risk_pct) dollars. This makes the standard
        deviation of losses near-zero regardless of market volatility.
        
        Formula: qty = fixed_risk_usd / (stop_dist * contract_value)
        Example: $2.30 * 15% = $0.345 risk. If ATR stop = $1000,
                 qty = 0.345 / (1000 * 0.001) = 0.345 contracts → 1 contract
        """
        if stop_dist < 1e-6:
            return 0
        fixed_risk_usd = self.config.trading_capital * self.risk_per_trade
        qty = int(fixed_risk_usd / (stop_dist * self.contract_value))
        qty = max(1, qty)  # Minimum 1 contract
        
        # Store the risk distance for breakeven trigger
        self._risk_distance = stop_dist
        
        logger.info(f"Position Size: {qty} contracts | Risk: ${fixed_risk_usd:.2f} | Stop Dist: ${stop_dist:.0f} | ATR-Norm: {stop_dist * self.contract_value:.4f}/ct")
        return qty

    def _execute_entry(self, side: str, qty: int, sl: float, tp: float, mark_px: float):
        """Execute entry using post_only limit order (maker fee: 0.02% vs 0.05% taker)"""
        sl_price = str(self._round_price(sl))
        tp_price = str(self._round_price(tp))
        
        # Place limit order at mark price for maker rebate
        # Use a small offset to ensure we join the book (post_only)
        if side == "buy":
            limit_px = str(self._round_price(mark_px - 0.5))  # Bid slightly below mark
        else:
            limit_px = str(self._round_price(mark_px + 0.5))  # Ask slightly above mark
        
        pos_type = "LONG" if side == "buy" else "SHORT"
        self.layer_state["action_status"] = f"ENTERING {pos_type}"
        self.layer_state["action_reason"] = f"{pos_type} {qty}ct LIMIT @ ${limit_px} | SL ${sl_price} | TP ${tp_price}"

        order = self.api.place_order(
            product_id=self.config.product_id,
            size=qty,
            side=side,
            order_type="limit_order",
            limit_price=limit_px,
            time_in_force="gtc",
            bracket_stop_loss_price=sl_price,
            bracket_stop_loss_limit_price=sl_price,
            bracket_take_profit_price=tp_price,
            bracket_take_profit_limit_price=tp_price
        )
        if order.get("success"):
            self.current_position = "long" if side == "buy" else "short"
            self.pos_qty = qty
            self.entry_time = datetime.now(timezone.utc)
            self.hold_bars = 0
            self._stop_loss = float(sl_price)
            self._take_profit = float(tp_price)
            self.entry_price = mark_px
            self.daily_trade_count += 1
            self.last_trade_bar = self.bar_counter
            self._consecutive_losses = 0
            self.layer_state["action_status"] = f"HOLD {pos_type}"
            self.layer_state["action_reason"] = f"Opened at ${mark_px:,.2f} | SL ${sl_price} | TP ${tp_price}"
        else:
            err = order.get("error", "Unknown error")
            self.layer_state["action_status"] = "ERROR"
            self.layer_state["action_reason"] = f"Order failed: {err}"

    def position_sync(self):
        """Sync position state from API — called from dashboard thread every 10s"""
        try:
            with self._lock:
                pos_resp = self.api.get_positions(self.config.product_id)
                if pos_resp.get("success"):
                    pos = pos_resp.get("result", [])
                    if pos and abs(float(pos[0].get("size", 0))) > 0:
                        self.current_position = "long" if float(pos[0].get("size", 0)) > 0 else "short"
                        self.entry_price = float(pos[0].get("entry_price", self.entry_price) or self.entry_price)
                        
                        # Sync SL/TP from active bracket orders
                        orders_resp = self.api.get_active_orders(self.config.product_id)
                        if orders_resp.get("success"):
                            orders = orders_resp.get("result", [])
                            for o in orders:
                                o_type = o.get("order_type", "")
                                if "bracket_stop_loss" in o_type or "stop_market" in o_type:
                                    self._stop_loss = float(o.get("stop_price", o.get("price", self._stop_loss)))
                                elif "bracket_take_profit" in o_type or "limit" == o_type:
                                    self._take_profit = float(o.get("price", self._take_profit))
                        
                        pos_type = self.current_position.upper()
                        self.layer_state["action_status"] = f"HOLD {pos_type}"
                        self.layer_state["action_reason"] = f"Held {self.hold_bars}/{self.max_hold_bars} | SL ${self._stop_loss:,.0f} | TP ${self._take_profit:,.0f}"
                    else:
                        if self.current_position is not None:
                            logger.info("External close detected via position sync")
                            self.cooldown_until = self.cooldown_after_loss
                        self.current_position = None
                        self.hold_bars = 0
                        self.entry_price = 0.0
                        self._stop_loss = 0.0
                        self._take_profit = 0.0
                        if self.cooldown_until > 0:
                            self.layer_state["action_status"] = "COOLDOWN"
                            self.layer_state["action_reason"] = f"Cooldown {self.cooldown_until} bars"
                        else:
                            self.layer_state["action_status"] = "WAITING"
                            self.layer_state["action_reason"] = "Scanning signals"
                else:
                    logger.warning("Position sync API failed")
        except Exception as e:
            logger.error(f"Position sync error: {e}")

    def ratchet_stops(self):
        pass
