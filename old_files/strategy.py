"""
BTC Multi-Layer Quant Strategy — v8.0 Clean Trend
Simplified baseline: 34/180 EMA Crossover + ADX Gate
"""

import json
import os
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from config import Config
from delta_api import DeltaExchangeAPI
from layers import (
    KalmanPriceFilter,
    MonteCarloSizer,
    ADXIndicator,
    composite_score,
)

logger = logging.getLogger("delta_bot.strategy")

class MomentumStrategy:
    def __init__(self, api: DeltaExchangeAPI, config: Config):
        self.api = api
        self.config = config

        # ── Trade state ──
        self.last_trade_time: float = 0
        self.daily_trade_count: int = 0
        self.last_trade_day: str = ""
        self.current_position: Optional[str] = None   
        self.daily_pnl: float = 0.0
        self.entry_price: float = 0.0                 

        # ── Risk state ──
        self._consecutive_losses: int = 0
        self._last_loss_time: float = 0
        self._open_order_id: Optional[int] = None     
        self._stop_dist: float = 0.0
        self._high_watermark: float = 0.0
        self._trade_history: List[Dict] = []

        # ── Product info ──
        self.tick_size: float = 0.5
        self.contract_value: float = 0.001
        self.product_id: int = config.product_id

        # ── Layer instances ──
        self.kalman = KalmanPriceFilter()
        self.adx = ADXIndicator()
        self.sizer = MonteCarloSizer(
            win_rate=0.36, # V8.0 Baseline
            reward_risk=3.0,
            max_risk_pct=config.max_risk_pct,
            target_vol=config.target_vol,
            kelly_fraction=config.kelly_fraction,
        )

        # ── Data buffers ──
        self._1h_closes: List[float] = []
        self._1h_highs: List[float] = []
        self._1h_lows: List[float] = []
        self._5m_closes: List[float] = []
        self._5m_highs: List[float] = []
        self._5m_lows: List[float] = []
        self._5m_volumes: List[float] = []

        # ── V8.0 Controls ──
        self.cooldown_until: int = 0
        self.hold_bars: int = 0
        self.max_hold_bars: int = 24
        self.adx_threshold: float = 24.0

        # Dashboard layer state
        self.layer_state: Dict[str, Any] = {
            "trend_power": 0.0,
            "ema_fast": 0.0,
            "ema_slow": 0.0,
            "adx_val": 0.0,
            "current_regime": "trend",
            "api_connected": True,
            "last_sync": "Never",
            "error": None
        }

        logger.info(f"Strategy v8.0 Clean Trend initialized: {config.symbol}")

    def initialize(self) -> bool:
        try:
            resp = self.api.get_product(self.config.symbol)
            if resp.get("success"):
                p = resp.get("result", {})
                self.tick_size = float(p.get("tick_size", 0.5))
                self.contract_value = float(p.get("contract_value", 0.001))
                return True
            return False
        except Exception as e:
            logger.error(f"Init error: {e}")
            return False

    def tick(self) -> Dict[str, Any]:
        """Main strategy execution called every 5m/candle_interval."""
        status = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": self.config.symbol,
            "action": "WAIT",
            "price": 0,
            "signal": "NONE",
            "error": None
        }

        try:
            # Update buffers
            candles_resp = self.api.get_candles(self.config.symbol, self.config.candle_resolution, 500)
            if not candles_resp.get("success"):
                err = candles_resp.get("error", "No data")
                status["error"] = err
                self.layer_state["error"] = f"Market Data Error: {err}"
                # Note: We don't set api_connected=False here because Market Data is public and 
                # might fail for other reasons (network), while private API might still be fine.
                return status

            res = candles_resp.get("result", [])
            if not isinstance(res, list):
                status["error"] = f"Unexpected result type: {type(res)}"
                return status

            df_5m = pd.DataFrame(res)
            self._5m_closes = df_5m['close'].tolist()
            self._5m_highs = df_5m['high'].tolist()
            self._5m_lows = df_5m['low'].tolist()
            self._5m_volumes = df_5m['volume'].tolist()

            # Resample to 1h for trend logic
            df_5m.index = pd.to_datetime(df_5m['time'], unit='s')
            df_1h = df_5m.resample('1h').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
            self._1h_closes = df_1h['close'].tolist()
            
            cur_px = self._5m_closes[-1]
            status["price"] = cur_px

            # Check for open position via API (Private Endpoint)
            pos_resp = self.api.get_positions(self.config.product_id)
            if pos_resp.get("success"):
                self.layer_state["api_connected"] = True
                self.layer_state["error"] = None
                pos = pos_resp.get("result", [])
                if pos and abs(float(pos[0].get("size", 0))) > 0:
                    self.current_position = "long" if float(pos[0].get("size", 0)) > 0 else "short"
                else:
                    self.current_position = None
                    self.hold_bars = 0
            else:
                self.layer_state["api_connected"] = False
                err_code = pos_resp.get("error", {}).get("code") if isinstance(pos_resp.get("error"), dict) else pos_resp.get("error")
                self.layer_state["error"] = f"Private API Error: {err_code}"
                status["error"] = self.layer_state["error"]

            # --- V8.0 Simplified Trend Logic ---
            # 1. EMA Crossover (34/180) on 1h Closes
            if len(self._1h_closes) < 180:
                status["action"] = f"WARMING UP (1h: {len(self._1h_closes)}/180)"
                return status
            
            c_1h = pd.Series(self._1h_closes)
            ema_fast_s = c_1h.ewm(span=34, adjust=False).mean()
            ema_slow_s = c_1h.ewm(span=180, adjust=False).mean()
            
            fast = ema_fast_s.iloc[-1]
            slow = ema_slow_s.iloc[-1]
            fast_prev = ema_fast_s.iloc[-4] # 3-bar slope
            slope_up = fast > fast_prev
            slope_down = fast < fast_prev

            # 2. ADX Power Gate (24.0) on 5m
            h_5m, l_5m, c_5m = np.array(self._5m_highs), np.array(self._5m_lows), np.array(self._5m_closes)
            adx_v = self.adx.calculate(h_5m[-300:], l_5m[-300:], c_5m[-300:])
            
            self.layer_state.update({
                "ema_fast": fast,
                "ema_slow": slow,
                "adx_val": adx_v,
                "trend_power": adx_v / 50.0,
                "last_sync": datetime.now(timezone.utc).strftime("%H:%M:%S")
            })

            # 3. Position Management
            if self.current_position:
                self.hold_bars += 1
                if self.hold_bars >= self.max_hold_bars:
                    status["action"] = "MAX HOLD EXIT"
                    self.api.close_position(self.config.product_id)
                    return status

            if self.cooldown_until > 0:
                self.cooldown_until -= 1
                status["action"] = f"COOLDOWN ({self.cooldown_until})"
                return status

            # 4. Signal Generation
            e_l = (fast > slow) and slope_up and (adx_v >= self.adx_threshold)
            e_s = (fast < slow) and slope_down and (adx_v >= self.adx_threshold)
            
            if not (e_l or e_s):
                status["action"] = "NO TREND"
                return status

            # 5. Execution Strategy (V8 Baseline)
            kp, vel = self.kalman.update(cur_px)
            atr = self.kalman.compute_atr(h_5m[-20:], l_5m[-20:], c_5m[-20:], 14)
            side = "buy" if e_l else "sell"
            
            sl_mult = 1.6
            rr_mult = 3.0
            sl, tp = self.kalman.compute_stops(cur_px, kp, atr, side, multiplier=sl_mult, reward_risk_ratio=rr_mult)
            
            # Risk Sizing
            # V8.0 uses 2% risk of equity per trade
            risk_amt = self.config.trading_capital * 0.02
            stop_dist = abs(cur_px - sl)
            # qty in contracts (0.001 BTC each)
            qty = int(risk_amt / (stop_dist * 0.001 + 1e-12))
            
            if qty > 0:
                order = self.api.place_bracket_order(
                    product_id=self.config.product_id,
                    side=side,
                    order_type="market",
                    qty=qty,
                    limit_price=None,
                    stop_loss=sl,
                    take_profit=tp
                )
                if order.get("success"):
                    status["action"] = side.upper()
                    status["signal"] = "LONG" if e_l else "SHORT"
                    status["size"] = qty
                    self.hold_bars = 0
                else:
                    status["error"] = order.get("error", "Order failed")
            
            return status

        except Exception as e:
            logger.error(f"Tick error: {e}", exc_info=True)
            status["error"] = str(e)
            return status

    def position_sync(self):
        """Called by heartbeat to ensure stop loss tracking matches reality."""
        pass

    def ratchet_stops(self):
        """V8.0 uses static bracket stops as per backtest, ratcheting is disabled."""
        pass