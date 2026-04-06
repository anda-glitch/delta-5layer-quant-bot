"""
BTC Multi-Layer Quant Strategy

5-layer signal pipeline (from btc_quant_strategy.pdf):
  Layer 1: HMM Regime Classifier  (4h candles → bull/bear/sideways)
  Layer 2: GARCH Vol Gate          (5m candles → vol filter)
  Layer 3: Order Flow Imbalance    (L2 book + trades → entry trigger)
  Layer 4: Kalman Filter           (mid-price → adaptive SL/TP)
  Layer 5: Monte Carlo Sizing      (Kelly + vol → position size)

Composite score S must exceed threshold before trade execution.
"""

import time
import logging
import numpy as np
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Tuple, List

from config import Config
from delta_api import DeltaExchangeAPI
from layers import (
    HMMRegimeClassifier,
    GARCHVolGate,
    OrderFlowAnalyzer,
    KalmanPriceFilter,
    MonteCarloSizer,
    composite_score,
)

logger = logging.getLogger("delta_bot.strategy")


class MomentumStrategy:
    """
    5-Layer Quant Strategy for BTCUSD on Delta Exchange India.

    Class name kept as MomentumStrategy for import compatibility with bot.py.
    Internal logic implements the full multi-layer pipeline.
    """

    def __init__(self, api: DeltaExchangeAPI, config: Config):
        self.api = api
        self.config = config

        # State tracking
        self.last_trade_time: float = 0
        self.daily_trade_count: int = 0
        self.last_trade_day: str = ""
        self.current_position: Optional[str] = None
        self.daily_pnl: float = 0.0

        # Product info
        self.tick_size: float = 0.5
        self.contract_value: float = 0.001
        self.product_id: int = config.product_id

        # ── Layer instances ──
        self.hmm = HMMRegimeClassifier(
            min_confidence=config.hmm_confidence_min
        )
        self.garch = GARCHVolGate(target_vol=config.target_vol)
        self.ofi = OrderFlowAnalyzer(ofi_threshold=config.ofi_threshold)
        self.kalman = KalmanPriceFilter()
        self.sizer = MonteCarloSizer(
            win_rate=config.win_rate,
            reward_risk=config.reward_risk,
            max_risk_pct=config.max_risk_pct,
            target_vol=config.target_vol,
        )

        # Layer state cache (for dashboard)
        self.layer_state = {
            "regime": "unknown",
            "regime_dir": 0,
            "hmm_conf": 0.0,
            "sigma_daily": 0.0,
            "vol_pct": 0.0,
            "vol_mult": 1.0,
            "norm_ofi": 0.0,
            "cvd": 0.0,
            "kalman_price": 0.0,
            "kalman_velocity": 0.0,
            "composite": 0.0,
        }

        # Data buffers for refitting
        self._4h_closes: List[float] = []
        self._4h_volumes: List[float] = []
        self._5m_closes: List[float] = []
        self._5m_highs: List[float] = []
        self._5m_lows: List[float] = []
        self._last_hmm_fit: float = 0
        self._last_garch_fit: float = 0

        logger.info(f"Strategy initialized: {config.symbol} 5-Layer Quant Strategy")
        logger.info(f"  HMM confidence min: {config.hmm_confidence_min}")
        logger.info(f"  OFI threshold: ±{config.ofi_threshold}")
        logger.info(f"  Composite threshold: {config.composite_threshold}")
        logger.info(f"  Leverage: {config.leverage}x")
        logger.info(f"  Max risk/trade: {config.max_risk_pct*100:.1f}%")
        logger.info(f"  Portfolio value: ₹{config.trading_capital:.2f}")

    # ─── Initialization ─────────────────────────────────────────────

    def initialize(self) -> bool:
        """Fetch product info, set leverage, load historical data, fit models."""
        try:
            # ── Product details ──
            resp = self.api.get_product(self.config.symbol)
            if resp.get("success"):
                product = resp.get("result", {})
                self.tick_size = float(product.get("tick_size", "0.5"))
                self.contract_value = float(product.get("contract_value", "0.001"))
                self.product_id = product.get("id", self.config.product_id)
                logger.info(f"Product loaded: {self.config.symbol} (ID: {self.product_id})")
                logger.info(f"  Tick size: {self.tick_size} | Contract value: {self.contract_value} BTC")
            else:
                logger.warning(f"Could not fetch product info: {resp}")

            # ── Set leverage ──
            leverage = str(self.config.leverage)
            resp = self.api.set_leverage(self.product_id, leverage)
            if resp.get("success"):
                logger.info(f"✅ Leverage set to {leverage}x")
            elif resp.get("_dry_run"):
                logger.info(f"[DRY-RUN] Would set leverage to {leverage}x")
            else:
                logger.warning(f"Could not set leverage: {resp}")

            # ── Load 4h candles for HMM (Layer 1) ──
            logger.info("Loading 4h candle data for HMM...")
            self._load_4h_data()
            if len(self._4h_closes) >= 50:
                self.hmm.fit(
                    np.array(self._4h_closes),
                    np.array(self._4h_volumes),
                )
                self._last_hmm_fit = time.time()
            else:
                logger.warning(f"Only {len(self._4h_closes)} 4h bars — HMM will use fallback")

            # ── Load 5m candles for GARCH (Layer 2) ──
            logger.info("Loading 5m candle data for GARCH...")
            self._load_5m_data()
            if len(self._5m_closes) >= 100:
                self.garch.analyze(np.array(self._5m_closes))
                self._last_garch_fit = time.time()
            else:
                logger.warning(f"Only {len(self._5m_closes)} 5m bars — GARCH will use fallback")

            logger.info("✅ Strategy initialization complete")
            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}", exc_info=True)
            return True  # Continue with defaults

    def _load_4h_data(self):
        """Fetch up to 500 bars of 4h OHLCV for HMM."""
        try:
            now = int(time.time())
            # 500 bars × 4h = 7,200,000 seconds ≈ 83 days
            start = now - (500 * 14400)
            resp = self.api.get_candles(
                symbol=self.config.symbol,
                resolution="4h",
                start=start,
                end=now,
            )
            if resp.get("success"):
                candles = resp.get("result", [])
                self._parse_candles_into_buffers(candles, mode="4h")
                logger.info(f"Loaded {len(self._4h_closes)} bars of 4h data")
            else:
                logger.warning(f"Failed to load 4h data: {resp}")
        except Exception as e:
            logger.error(f"Error loading 4h data: {e}")

    def _load_5m_data(self):
        """Fetch up to 1000 bars of 5m OHLCV for GARCH."""
        try:
            now = int(time.time())
            # 1000 bars × 5m = 5,000,000 seconds ≈ 3.5 days
            start = now - (1000 * 300)
            resp = self.api.get_candles(
                symbol=self.config.symbol,
                resolution="5m",
                start=start,
                end=now,
            )
            if resp.get("success"):
                candles = resp.get("result", [])
                self._parse_candles_into_buffers(candles, mode="5m")
                logger.info(f"Loaded {len(self._5m_closes)} bars of 5m data")
            else:
                logger.warning(f"Failed to load 5m data: {resp}")
        except Exception as e:
            logger.error(f"Error loading 5m data: {e}")

    def _parse_candles_into_buffers(self, candles: list, mode: str):
        """Parse candle data into price buffers."""
        closes = []
        volumes = []
        highs = []
        lows = []

        def get_time(c):
            if isinstance(c, dict):
                return c.get("time", c.get("t", 0))
            elif isinstance(c, list):
                return c[0]
            return 0

        candles.sort(key=get_time)

        for c in candles:
            if isinstance(c, dict):
                closes.append(float(c.get("close", c.get("c", 0))))
                volumes.append(float(c.get("volume", c.get("v", 0))))
                highs.append(float(c.get("high", c.get("h", 0))))
                lows.append(float(c.get("low", c.get("l", 0))))
            elif isinstance(c, list) and len(c) >= 6:
                closes.append(float(c[4]))
                volumes.append(float(c[5]))
                highs.append(float(c[2]))
                lows.append(float(c[3]))

        if mode == "4h":
            self._4h_closes = closes
            self._4h_volumes = volumes
        else:
            self._5m_closes = closes
            self._5m_highs = highs
            self._5m_lows = lows

    # ─── Candle Fetching ────────────────────────────────────────────

    def get_latest_candle(self) -> Optional[Dict[str, float]]:
        """Fetch the latest closed 5m candle."""
        try:
            now = int(time.time())
            _, interval_secs = DeltaExchangeAPI.RESOLUTION_MAP.get(
                self.config.candle_resolution, ("5m", 300)
            )
            start = now - (interval_secs * 10)

            resp = self.api.get_candles(
                symbol=self.config.symbol,
                resolution=self.config.candle_resolution,
                start=start,
                end=now,
            )

            if not resp.get("success"):
                logger.error(f"Failed to fetch candles: {resp}")
                return None

            candles = resp.get("result", [])
            if not candles:
                logger.warning("No candle data returned")
                return None

            def get_time(c):
                if isinstance(c, dict):
                    return c.get("time", c.get("t", 0))
                elif isinstance(c, list):
                    return c[0]
                return 0

            candles.sort(key=get_time)

            # Second-to-last = most recently CLOSED candle
            candle = candles[-2] if len(candles) >= 2 else candles[-1]

            if isinstance(candle, list) and len(candle) >= 6:
                parsed = {
                    "time": candle[0],
                    "open": float(candle[1]),
                    "high": float(candle[2]),
                    "low": float(candle[3]),
                    "close": float(candle[4]),
                    "volume": float(candle[5]),
                }
            elif isinstance(candle, dict):
                parsed = {
                    "time": candle.get("time", candle.get("t", 0)),
                    "open": float(candle.get("open", candle.get("o", 0))),
                    "high": float(candle.get("high", candle.get("h", 0))),
                    "low": float(candle.get("low", candle.get("l", 0))),
                    "close": float(candle.get("close", candle.get("c", 0))),
                    "volume": float(candle.get("volume", candle.get("v", 0))),
                }
            else:
                logger.error(f"Unexpected candle format: {candle}")
                return None

            # Append to 5m buffers for rolling GARCH
            self._5m_closes.append(parsed["close"])
            self._5m_highs.append(parsed["high"])
            self._5m_lows.append(parsed["low"])

            # Keep buffers bounded
            max_buf = 2000
            if len(self._5m_closes) > max_buf:
                self._5m_closes = self._5m_closes[-max_buf:]
                self._5m_highs = self._5m_highs[-max_buf:]
                self._5m_lows = self._5m_lows[-max_buf:]

            return parsed

        except Exception as e:
            logger.error(f"Error fetching candle: {e}")
            return None

    # ─── Price Helpers ──────────────────────────────────────────────

    def round_to_tick(self, price: float) -> str:
        """Round price to the nearest tick size."""
        rounded = round(price / self.tick_size) * self.tick_size
        if self.tick_size >= 1:
            return str(int(rounded))
        else:
            decimals = len(str(self.tick_size).split(".")[-1])
            return f"{rounded:.{decimals}f}"

    # ─── Risk Management ────────────────────────────────────────────

    def _reset_daily_counter(self):
        """Reset daily trade counter if it's a new day."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.last_trade_day:
            self.daily_trade_count = 0
            self.daily_pnl = 0.0
            self.last_trade_day = today

    def can_trade(self) -> Tuple[bool, str]:
        """Check if we're allowed to trade right now."""
        self._reset_daily_counter()

        # Cooldown check
        elapsed = time.time() - self.last_trade_time
        if elapsed < self.config.trade_cooldown:
            remaining = int(self.config.trade_cooldown - elapsed)
            return False, f"Cooldown: {remaining}s"

        # Daily limit
        if self.daily_trade_count >= self.config.max_daily_trades:
            return False, f"Daily limit ({self.config.max_daily_trades})"

        # Daily loss limit (PDF: halt if PnL < -6%)
        if self.daily_pnl < -self.config.daily_loss_limit * self.config.trading_capital:
            return False, f"Daily loss limit (-{self.config.daily_loss_limit*100:.0f}%)"

        # Check existing positions
        try:
            resp = self.api.get_positions(self.product_id)
            if resp.get("success") and resp.get("result"):
                positions = resp["result"]
                open_pos = [p for p in positions if int(p.get("size", 0)) != 0]
                if len(open_pos) >= self.config.max_positions:
                    return False, f"Max positions ({self.config.max_positions})"
        except Exception:
            pass

        return True, "OK"

    # ─── Model Refitting ────────────────────────────────────────────

    def _maybe_refit_hmm(self):
        """Re-fit HMM monthly (every 30 days)."""
        if time.time() - self._last_hmm_fit > 86400 * 30:
            logger.info("Re-fitting HMM (monthly cycle)...")
            self._load_4h_data()
            if len(self._4h_closes) >= 50:
                self.hmm.fit(
                    np.array(self._4h_closes),
                    np.array(self._4h_volumes),
                )
                self._last_hmm_fit = time.time()

    def _maybe_refit_garch(self):
        """Re-fit GARCH daily."""
        if time.time() - self._last_garch_fit > 86400:
            logger.info("Re-fitting GARCH (daily cycle)...")
            if len(self._5m_closes) >= 100:
                self.garch.analyze(np.array(self._5m_closes))
                self._last_garch_fit = time.time()

    # ─── Order Execution ────────────────────────────────────────────

    def execute_trade(
        self, side: str, price: float, stop: float, tp: float, size: int
    ) -> Dict[str, Any]:
        """Execute a trade with bracket SL/TP."""
        sl_str = self.round_to_tick(stop)
        tp_str = self.round_to_tick(tp)

        if side == "buy":
            logger.info(f"🟢 BUY {size} contracts @ ~${price:.2f}")
        else:
            logger.info(f"🔴 SELL {size} contracts @ ~${price:.2f}")
        logger.info(f"   TP: ${tp_str} | SL: ${sl_str}")

        result = self.api.place_order(
            product_id=self.product_id,
            size=size,
            side=side,
            order_type="market_order",
            bracket_take_profit_price=tp_str,
            bracket_stop_loss_price=sl_str,
            client_order_id=f"quant_{side}_{int(time.time())}",
        )

        if result.get("success"):
            self.current_position = "long" if side == "buy" else "short"
            self.last_trade_time = time.time()
            self.daily_trade_count += 1
            logger.info(f"✅ {side.upper()} order placed successfully")
        else:
            logger.error(f"❌ {side.upper()} order failed: {result}")

        return result

    # ─── Main Strategy Tick ─────────────────────────────────────────

    def tick(self) -> Dict[str, Any]:
        """
        Execute one strategy tick — the full 5-layer pipeline.
        Called every 5m candle close.
        """
        status = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "signal": "NONE",
            "action": "HOLD",
            "candle_move": 0.0,
            "price": 0.0,
            "error": None,
            # Layer details for dashboard
            "regime": "—",
            "hmm_conf": 0.0,
            "vol_pct": 0.0,
            "ofi_score": 0.0,
            "composite": 0.0,
        }

        try:
            # ── 0. Periodic model refitting ──
            self._maybe_refit_hmm()
            self._maybe_refit_garch()

            # ── 1. Fetch latest 5m candle ──
            candle = self.get_latest_candle()
            if not candle:
                status["error"] = "Failed to fetch candle data"
                return status

            current_price = candle["close"]
            candle_move = (candle["close"] - candle["open"]) / candle["open"] if candle["open"] else 0
            status["candle_move"] = candle_move
            status["price"] = current_price

            logger.info(
                f"Candle: O={candle['open']:.2f} H={candle['high']:.2f} "
                f"L={candle['low']:.2f} C={candle['close']:.2f} "
                f"| Move: {candle_move * 100:+.4f}%"
            )

            # ══════════════════════════════════════════════════════════
            # LAYER 1: HMM Regime
            # ══════════════════════════════════════════════════════════
            if self.hmm._fitted and len(self._4h_closes) >= 50:
                regime, regime_dir, hmm_conf = self.hmm.predict(
                    np.array(self._4h_closes),
                    np.array(self._4h_volumes),
                )
            else:
                # Fallback: use candle move direction as weak signal
                regime = "bull" if candle_move > 0 else "bear" if candle_move < 0 else "sideways"
                regime_dir = 1 if candle_move > 0 else -1 if candle_move < 0 else 0
                hmm_conf = 0.5  # Low confidence fallback

            status["regime"] = regime
            status["hmm_conf"] = hmm_conf
            self.layer_state["regime"] = regime
            self.layer_state["regime_dir"] = regime_dir
            self.layer_state["hmm_conf"] = hmm_conf
            logger.info(f"L1 HMM: regime={regime} dir={regime_dir} conf={hmm_conf:.3f}")

            # Gate: skip if HMM confidence too low
            if hmm_conf < self.config.hmm_confidence_min:
                status["action"] = "HOLD (low HMM conf)"
                logger.info(f"Skipping — HMM confidence {hmm_conf:.3f} < {self.config.hmm_confidence_min}")
                return status

            # ══════════════════════════════════════════════════════════
            # LAYER 2: GARCH Vol Gate
            # ══════════════════════════════════════════════════════════
            if len(self._5m_closes) >= 100:
                sigma_daily, vol_pct, vol_mult = self.garch.analyze(
                    np.array(self._5m_closes[-1000:])
                )
            else:
                sigma_daily = 0.01
                vol_pct = 0.5
                vol_mult = 1.0

            status["vol_pct"] = vol_pct
            self.layer_state["sigma_daily"] = sigma_daily
            self.layer_state["vol_pct"] = vol_pct
            self.layer_state["vol_mult"] = vol_mult
            logger.info(f"L2 GARCH: σ={sigma_daily:.4f} pct={vol_pct:.2f} mult={vol_mult}")

            # Gate: block if vol explosion
            if vol_mult == 0.0:
                status["action"] = "HOLD (vol spike)"
                logger.info("Skipping — vol explosion (>90th percentile)")
                return status

            # ══════════════════════════════════════════════════════════
            # LAYER 3: Order Flow Imbalance
            # ══════════════════════════════════════════════════════════
            norm_ofi = 0.0
            cvd = 0.0
            entry_long = False
            entry_short = False

            try:
                book_resp = self.api.get_orderbook(self.product_id)
                if book_resp.get("success") and book_resp.get("result"):
                    book = book_resp["result"]
                    trades_resp = self.api.get_recent_trades(self.config.symbol)
                    trades = trades_resp.get("result", []) if trades_resp.get("success") else []

                    norm_ofi, cvd, entry_long, entry_short = self.ofi.get_signal(book, trades)
                else:
                    logger.warning("Could not fetch orderbook for OFI")
            except Exception as e:
                logger.warning(f"OFI fetch error: {e}")

            # Align OFI direction with regime
            if entry_long and regime_dir != +1:
                entry_long = False
            if entry_short and regime_dir != -1:
                entry_short = False

            status["ofi_score"] = norm_ofi
            self.layer_state["norm_ofi"] = norm_ofi
            self.layer_state["cvd"] = cvd
            logger.info(f"L3 OFI: ofi={norm_ofi:.4f} cvd={cvd:.4f} long={entry_long} short={entry_short}")

            # ══════════════════════════════════════════════════════════
            # KALMAN + COMPOSITE (always computed for dashboard)
            # ══════════════════════════════════════════════════════════

            # Update Kalman filter on every tick
            try:
                book_result = self.api.get_orderbook(self.product_id)
                if book_result.get("success") and book_result.get("result"):
                    bids = book_result["result"].get("buy", [])
                    asks = book_result["result"].get("sell", [])
                    if bids and asks:
                        mid_price = (float(bids[0].get("price", current_price)) + 
                                     float(asks[0].get("price", current_price))) / 2
                    else:
                        mid_price = current_price
                else:
                    mid_price = current_price
            except Exception:
                mid_price = current_price

            kalman_price, velocity = self.kalman.update(mid_price)
            self.layer_state["kalman_price"] = kalman_price
            self.layer_state["kalman_velocity"] = velocity

            # Always compute composite score for dashboard visibility
            S = composite_score(
                hmm_conf=hmm_conf,
                regime_dir=regime_dir,
                norm_ofi=norm_ofi,
                kalman_velocity=velocity,
            )
            status["composite"] = S
            self.layer_state["composite"] = S
            logger.info(f"Composite score: S={S:.4f} (threshold={self.config.composite_threshold})")

            # ── OFI gate (checked AFTER composite for dashboard) ──
            if not (entry_long or entry_short):
                status["action"] = "HOLD (no OFI trigger)"
                logger.info("No OFI trigger — holding")
                return status

            # Gate: composite must exceed threshold and align with OFI
            if abs(S) < self.config.composite_threshold:
                status["action"] = "HOLD (composite below threshold)"
                logger.info(f"Composite |{S:.4f}| < {self.config.composite_threshold} — holding")
                return status

            if entry_long and S <= 0:
                status["action"] = "HOLD (composite opposes long)"
                logger.info("Composite score negative, opposing long signal — holding")
                return status
            if entry_short and S >= 0:
                status["action"] = "HOLD (composite opposes short)"
                logger.info("Composite score positive, opposing short signal — holding")
                return status

            # ══════════════════════════════════════════════════════════
            # LAYER 4: Kalman Stop/TP
            # ══════════════════════════════════════════════════════════
            atr_val = KalmanPriceFilter.compute_atr(
                np.array(self._5m_highs[-100:]),
                np.array(self._5m_lows[-100:]),
                np.array(self._5m_closes[-100:]),
                period=14,
            )

            side = "buy" if entry_long else "sell"
            stop, tp = self.kalman.compute_stops(current_price, kalman_price, atr_val, side)
            stop_dist = abs(current_price - stop)

            logger.info(f"L4 Kalman: price={kalman_price:.2f} vel={velocity:.4f} ATR={atr_val:.2f}")

            # ══════════════════════════════════════════════════════════
            # LAYER 5: Position Sizing
            # ══════════════════════════════════════════════════════════
            size = self.sizer.calculate_size(
                portfolio_value=self.config.trading_capital,
                sigma_daily=sigma_daily,
                vol_multiplier=vol_mult,
                stop_dist=stop_dist,
                btc_price=current_price,
            )
            logger.info(f"L5 Sizing: {size} contracts")

            # ══════════════════════════════════════════════════════════
            # RISK CHECK & EXECUTE
            # ══════════════════════════════════════════════════════════
            can, reason = self.can_trade()
            if not can:
                status["action"] = f"BLOCKED: {reason}"
                logger.info(f"Trade blocked: {reason}")
                return status

            if entry_long:
                status["signal"] = "LONG"
                status["action"] = "BUY"
                self.execute_trade(side="buy", price=current_price, stop=stop, tp=tp, size=size)
            elif entry_short:
                status["signal"] = "SHORT"
                status["action"] = "SHORT"
                self.execute_trade(side="sell", price=current_price, stop=stop, tp=tp, size=size)

        except Exception as e:
            status["error"] = str(e)
            logger.error(f"Strategy tick error: {e}", exc_info=True)

        return status
