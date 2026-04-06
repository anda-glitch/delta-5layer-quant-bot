"""
BTC Multi-Layer Quant Strategy — Layer Implementations

5 layers from btc_quant_strategy.pdf:
  Layer 1: HMM Regime Classifier (4h candles)
  Layer 2: GARCH(1,1) Volatility Gate (5m candles)
  Layer 3: Order Flow Imbalance Entry Trigger (L2 orderbook)
  Layer 4: Kalman Filter Price Estimate & Stop Placement
  Layer 5: Monte Carlo Position Sizing (Kelly + Vol Target)
"""

import logging
import numpy as np
from collections import deque
from typing import Optional, Tuple, Dict, List

# Monkey-patch statsmodels/arch incompatibility for Python 3.14
try:
    import statsmodels.tools.validation as v
    import inspect
    original_deprecate_kwarg = v.deprecate_kwarg
    sig = inspect.signature(original_deprecate_kwarg)
    if 'new_arg_name' in sig.parameters and sig.parameters['new_arg_name'].default is inspect.Parameter.empty:
        # If statsmodels expects new_arg_name but arch doesn't provide it
        def patched_deprecate_kwarg(value, old_arg_name, new_arg_name=None, **kwargs):
            if new_arg_name is None:
                new_arg_name = old_arg_name
            return original_deprecate_kwarg(value, old_arg_name, new_arg_name, **kwargs)
        v.deprecate_kwarg = patched_deprecate_kwarg
except Exception:
    pass

logger = logging.getLogger("delta_bot.layers")


# ═══════════════════════════════════════════════════════════════════════
# Layer 1: HMM Regime Classifier
# ═══════════════════════════════════════════════════════════════════════

class HMMRegimeClassifier:
    """
    3-state Gaussian HMM on 4h OHLCV data.
    States: bull (+1), bear (-1), sideways (0).
    Requires ~500 bars of 4h data (~83 days).
    """

    def __init__(self, n_components: int = 3, min_confidence: float = 0.65):
        self.n_components = n_components
        self.min_confidence = min_confidence
        self.model = None
        self.BULL = 0
        self.BEAR = 1
        self.SIDE = 2
        self._fitted = False
        # Scaler params saved at fit time for consistent prediction
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None

    def _build_features(self, closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
        """
        Build feature matrix: [log_return, rolling_volatility, normalized_volume].
        All features are z-score normalized to prevent volume from
        drowning out the price signal (volume std ~0.77 vs return std ~0.01).
        """
        # Feature 1: log-returns
        lr = np.diff(np.log(closes + 1e-9))
        # Pad the front with 0 so length matches
        lr = np.concatenate([[0.0], lr])

        # Feature 2: rolling volatility (20-bar window)
        window = min(20, len(lr) // 2)
        if window < 2:
            window = 2
        roll_vol = np.array([
            np.std(lr[max(0, i - window):i]) if i >= window else np.std(lr[:max(i, 1)])
            for i in range(1, len(lr) + 1)
        ])

        # Feature 3: normalized volume change (compressed with log1p)
        lv = np.diff(np.log(volumes + 1))
        lv = np.concatenate([[0.0], lv])

        # Clean NaN/Inf
        lr = np.nan_to_num(lr, nan=0.0, posinf=0.0, neginf=0.0)
        roll_vol = np.nan_to_num(roll_vol, nan=0.0, posinf=0.0, neginf=0.0)
        lv = np.nan_to_num(lv, nan=0.0, posinf=0.0, neginf=0.0)

        return np.column_stack([lr, roll_vol, lv])

    def _normalize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Z-score normalize features. Stores params on fit=True."""
        if fit:
            self._feat_mean = X.mean(axis=0)
            self._feat_std = X.std(axis=0) + 1e-9
        if self._feat_mean is not None and self._feat_std is not None:
            return (X - self._feat_mean) / self._feat_std
        return X

    def fit(self, closes: np.ndarray, volumes: np.ndarray) -> bool:
        """
        Fit 3-state Gaussian HMM on historical data.

        Args:
            closes: Array of close prices (4h candles, ~500 bars)
            volumes: Array of volumes (4h candles, ~500 bars)

        Returns:
            True if fit succeeded
        """
        try:
            from hmmlearn import hmm

            X_raw = self._build_features(closes, volumes)
            if len(X_raw) < 50:
                logger.warning(f"HMM: Insufficient data ({len(X_raw)} bars), need ≥50")
                return False

            # Z-score normalize so all features contribute equally
            X = self._normalize(X_raw, fit=True)

            self.model = hmm.GaussianHMM(
                n_components=self.n_components,
                covariance_type="diag",   # diagonal prevents degenerate alternation
                n_iter=300,
                random_state=42,
                tol=1e-4,
            )
            self.model.fit(X)

            # Map states to regime labels by sorting mean log-return
            # (column 0 = normalized log-return)
            means = self.model.means_[:, 0]
            self.BULL = int(np.argmax(means))
            self.BEAR = int(np.argmin(means))
            self.SIDE = list({0, 1, 2} - {self.BULL, self.BEAR})[0]

            # Validate: check states aren't degenerate
            states = self.model.predict(X)
            counts = [int((states == i).sum()) for i in range(3)]
            logger.info(
                f"HMM fitted on {len(X)} bars | "
                f"Bull=state{self.BULL}({counts[self.BULL]}) "
                f"Bear=state{self.BEAR}({counts[self.BEAR]}) "
                f"Side=state{self.SIDE}({counts[self.SIDE]})"
            )

            # Warn if any state has 0 bars
            if min(counts) == 0:
                logger.warning("HMM: One state has 0 bars — model may be under-fitted")

            self._fitted = True
            return True

        except Exception as e:
            logger.error(f"HMM fit failed: {e}")
            return False

    def predict(self, closes: np.ndarray, volumes: np.ndarray) -> Tuple[str, int, float]:
        """
        Predict current regime.

        Returns:
            (regime_name, regime_dir, confidence)
            regime_name: "bull", "bear", "sideways"
            regime_dir: +1, -1, 0
            confidence: posterior probability of current state
        """
        if not self._fitted or self.model is None:
            return "unknown", 0, 0.0

        try:
            X_raw = self._build_features(closes, volumes)
            X = self._normalize(X_raw)  # Use saved mean/std from fit
            states = self.model.predict(X)
            posteriors = self.model.predict_proba(X)
            current_state = states[-1]

            if current_state == self.BULL:
                return "bull", +1, float(posteriors[-1][self.BULL])
            elif current_state == self.BEAR:
                return "bear", -1, float(posteriors[-1][self.BEAR])
            else:
                return "sideways", 0, float(posteriors[-1][self.SIDE])

        except Exception as e:
            logger.error(f"HMM predict failed: {e}")
            return "unknown", 0, 0.0


# ═══════════════════════════════════════════════════════════════════════
# Layer 2: GARCH(1,1) Volatility Gate
# ═══════════════════════════════════════════════════════════════════════

class GARCHVolGate:
    """
    GARCH(1,1) on 5-min log-returns.
    Blocks trades during vol explosions, reduces size in high vol.
    """

    def __init__(self, target_vol: float = 0.02):
        self.target_vol = target_vol  # 2% daily vol target
        self._last_sigma_daily = 0.01
        self._last_vol_pct = 0.5
        self._last_vol_mult = 1.0

    @staticmethod
    def _garch11_numpy(returns: np.ndarray) -> np.ndarray:
        """
        Pure-numpy GARCH(1,1) conditional volatility estimation.
        Uses variance-targeting for omega and fixed (alpha=0.10, beta=0.85)
        which are typical stable BTC parameter estimates.
        Avoids the arch/statsmodels library incompatibility on Python 3.14.
        """
        T = len(returns)
        omega_target = np.var(returns)  # unconditional variance
        alpha, beta = 0.10, 0.85
        omega = omega_target * (1 - alpha - beta)

        sigma2 = np.zeros(T)
        sigma2[0] = omega_target  # initialize with sample variance

        for t in range(1, T):
            sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]

        return np.sqrt(sigma2)  # conditional std dev

    def analyze(self, closes: np.ndarray) -> Tuple[float, float, float]:
        """
        Fit GARCH(1,1) and return vol metrics.

        Uses a pure-numpy implementation to avoid arch/statsmodels
        library incompatibilities on Python 3.14.

        Args:
            closes: 5m close prices (ideally 1000+ bars)

        Returns:
            (sigma_daily, vol_percentile, vol_multiplier)
        """
        try:
            # Compute log-returns in percent
            log_rets = np.diff(np.log(closes + 1e-9)) * 100
            log_rets = np.nan_to_num(log_rets, nan=0.0, posinf=0.0, neginf=0.0)

            if len(log_rets) < 100:
                logger.warning(f"GARCH: Insufficient data ({len(log_rets)} bars)")
                return self._last_sigma_daily, self._last_vol_pct, self._last_vol_mult

            # Pure-numpy GARCH(1,1) conditional vol
            cond_vol = self._garch11_numpy(log_rets)
            sigma_bar = float(cond_vol[-1])

            # Convert to daily: 288 five-min bars per day
            sigma_daily = sigma_bar * np.sqrt(288) / 100  # % → decimal

            # Vol percentile ranking (over available data, up to 30 days = 8640 bars)
            lookback = min(len(cond_vol), 8640)
            recent_vol = cond_vol[-lookback:]
            vol_pct = float((cond_vol[-1] > recent_vol).mean())

            # Size multiplier based on vol percentile
            if vol_pct > 0.90:
                vol_multiplier = 0.0  # No trade — vol explosion
            elif vol_pct > 0.75:
                vol_multiplier = 0.5  # Half size
            elif vol_pct < 0.25:
                vol_multiplier = 1.2  # Quiet market — boost slightly
            else:
                vol_multiplier = 1.0

            self._last_sigma_daily = sigma_daily
            self._last_vol_pct = vol_pct
            self._last_vol_mult = vol_multiplier

            logger.info(
                f"GARCH: σ_daily={sigma_daily:.4f} vol_pct={vol_pct:.2f} "
                f"multiplier={vol_multiplier}"
            )
            return sigma_daily, vol_pct, vol_multiplier

        except Exception as e:
            logger.error(f"GARCH analysis failed: {e}")
            return self._last_sigma_daily, self._last_vol_pct, self._last_vol_mult


# ═══════════════════════════════════════════════════════════════════════
# Layer 3: Order Flow Imbalance Entry Trigger
# ═══════════════════════════════════════════════════════════════════════

class OrderFlowAnalyzer:
    """
    Computes Order Flow Imbalance (OFI) from L2 orderbook snapshots
    and Cumulative Volume Delta (CVD) from recent trades.
    """

    def __init__(self, ofi_threshold: float = 0.30, history_len: int = 60):
        self.ofi_threshold = ofi_threshold
        self.ofi_history = deque(maxlen=history_len)
        self.prev_book: Optional[Dict] = None

    def compute_ofi(self, book: Dict) -> float:
        """
        Compute raw OFI from current and previous orderbook snapshots.

        Args:
            book: {"buy": [{"price": ..., "size": ...}, ...],
                   "sell": [{"price": ..., "size": ...}, ...]}
        """
        if self.prev_book is None:
            self.prev_book = book
            return 0.0

        def side_qty(b, side, depth=10):
            entries = b.get(side, [])[:depth]
            return sum(float(e.get("size", e.get("qty", 0))) for e in entries)

        delta_bid = side_qty(book, "buy") - side_qty(self.prev_book, "buy")
        delta_ask = side_qty(book, "sell") - side_qty(self.prev_book, "sell")
        raw_ofi = delta_bid - delta_ask

        self.prev_book = book
        return raw_ofi

    def normalize_ofi(self, raw_ofi: float) -> float:
        """Normalize OFI to [-1, +1] using tanh squashing."""
        self.ofi_history.append(raw_ofi)
        if len(self.ofi_history) < 2:
            return 0.0

        mu = np.mean(self.ofi_history)
        std = np.std(self.ofi_history) + 1e-9
        return float(np.tanh((raw_ofi - mu) / std))

    def compute_cvd(self, trades: List[Dict]) -> float:
        """
        Compute Cumulative Volume Delta from recent trades.

        Args:
            trades: List of trade dicts with 'size' and 'buyer_role' fields

        Returns:
            CVD score in [-1, +1]
        """
        if not trades:
            return 0.0

        buy_vol = 0.0
        sell_vol = 0.0
        for t in trades:
            size = float(t.get("size", t.get("qty", 0)))
            # Delta Exchange: buyer_role="taker" is a BUY, seller_role="taker" is a SELL
            if t.get("buyer_role") == "taker":
                buy_vol += size
            elif t.get("seller_role") == "taker":
                sell_vol += size
            else:
                # Fallback for other formats
                side = str(t.get("side", "")).lower()
                if "buy" in side or "taker" in side:
                    buy_vol += size
                else:
                    sell_vol += size

        total = buy_vol + sell_vol + 1e-9
        return (buy_vol - sell_vol) / total

    def get_signal(self, book: Dict, trades: List[Dict]) -> Tuple[float, float, bool, bool]:
        """
        Full OFI analysis pipeline.

        Returns:
            (norm_ofi, cvd, entry_long, entry_short)
        """
        raw_ofi = self.compute_ofi(book)
        norm_ofi = self.normalize_ofi(raw_ofi)
        cvd = self.compute_cvd(trades)

        entry_long = (norm_ofi > self.ofi_threshold) and (cvd > 0)
        entry_short = (norm_ofi < -self.ofi_threshold) and (cvd < 0)

        logger.info(f"OFI: raw={raw_ofi:.2f} norm={norm_ofi:.4f} CVD={cvd:.4f}")
        return norm_ofi, cvd, entry_long, entry_short


# ═══════════════════════════════════════════════════════════════════════
# Layer 4: Kalman Filter Price Estimate & Stop Placement
# ═══════════════════════════════════════════════════════════════════════

class KalmanPriceFilter:
    """
    Kalman filter for mid-price smoothing + velocity estimation.
    Provides adaptive SL at kalman_price ± 1.5*ATR and TP at 2.5*stop_dist.
    """

    def __init__(self, process_noise: float = 1e-4, obs_noise: float = 1e-2):
        from filterpy.kalman import KalmanFilter

        self.kf = KalmanFilter(dim_x=2, dim_z=1)
        dt = 1.0
        self.kf.F = np.array([[1, dt], [0, 1]])      # state transition
        self.kf.H = np.array([[1, 0]])                # observation model
        self.kf.R = np.array([[obs_noise]])            # observation noise
        self.kf.Q = np.array([[process_noise, 0],      # process noise
                              [0, process_noise]])
        self.kf.x = np.array([[0.0], [0.0]])
        self.kf.P = np.eye(2) * 1000
        self._initialized = False

    def update(self, mid_price: float) -> Tuple[float, float]:
        """
        Update Kalman filter with new price observation.

        Returns:
            (kalman_price, velocity)
        """
        if not self._initialized:
            self.kf.x = np.array([[mid_price], [0.0]])
            self._initialized = True

        self.kf.predict()
        self.kf.update(np.array([[mid_price]]))

        kalman_price = float(self.kf.x.flatten()[0])
        velocity = float(self.kf.x.flatten()[1])
        return kalman_price, velocity

    @staticmethod
    def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                    period: int = 14) -> float:
        """
        Compute Average True Range (ATR).

        Args:
            highs, lows, closes: Price arrays (5m candles)
            period: ATR lookback period

        Returns:
            Latest ATR value
        """
        if len(highs) < period + 1:
            return abs(highs[-1] - lows[-1])  # Fallback to last bar range

        hl = highs - lows
        hc = np.abs(highs[1:] - closes[:-1])
        lc = np.abs(lows[1:] - closes[:-1])

        tr = np.maximum(hl[1:], np.maximum(hc, lc))

        # EMA-based ATR
        atr_vals = np.zeros(len(tr))
        atr_vals[0] = tr[0]
        alpha = 2.0 / (period + 1)
        for i in range(1, len(tr)):
            atr_vals[i] = alpha * tr[i] + (1 - alpha) * atr_vals[i - 1]

        return float(atr_vals[-1])

    def compute_stops(
        self, entry_price: float, kalman_price: float, atr_val: float, side: str
    ) -> Tuple[float, float]:
        """
        Compute stop-loss and take-profit using Kalman + ATR.

        SL = kalman_price ∓ 1.5 * ATR
        TP = entry_price ± 2.5 * |entry - SL|

        Returns:
            (stop_loss, take_profit)
        """
        if side == "buy":
            stop = kalman_price - 1.5 * atr_val
            stop_dist = abs(entry_price - stop)
            tp = entry_price + 2.5 * stop_dist
        else:
            stop = kalman_price + 1.5 * atr_val
            stop_dist = abs(entry_price - stop)
            tp = entry_price - 2.5 * stop_dist

        logger.info(
            f"Kalman stops: k_price={kalman_price:.2f} ATR={atr_val:.2f} "
            f"SL={stop:.2f} TP={tp:.2f}"
        )
        return stop, tp


# ═══════════════════════════════════════════════════════════════════════
# Layer 5: Monte Carlo Position Sizing (Kelly + Vol Target)
# ═══════════════════════════════════════════════════════════════════════

class MonteCarloSizer:
    """
    Half-Kelly position sizing with volatility targeting.
    Hard cap at 2% portfolio risk per trade.
    """

    def __init__(
        self,
        win_rate: float = 0.55,
        reward_risk: float = 2.5,
        max_risk_pct: float = 0.02,
        target_vol: float = 0.02,
    ):
        self.win_rate = win_rate
        self.reward_risk = reward_risk
        self.max_risk_pct = max_risk_pct
        self.target_vol = target_vol

    @staticmethod
    def kelly_fraction(win_rate: float, rr: float) -> float:
        """Kelly criterion: f = (p*(rr+1) - 1) / rr"""
        return (win_rate * (rr + 1) - 1) / rr

    def monte_carlo_sizing(
        self, n_sims: int = 1000, n_trades: int = 100, half_kelly: bool = True
    ) -> Tuple[float, float, float, float]:
        """
        Run Monte Carlo simulation to validate Kelly sizing.

        Returns:
            (fraction, pct5, pct50, pct95)
        """
        k = self.kelly_fraction(self.win_rate, self.reward_risk)
        f = k * 0.5 if half_kelly else k

        # Clamp to positive
        f = max(f, 0.001)

        equity_paths = np.ones((n_sims,))
        for _ in range(n_trades):
            wins = np.random.rand(n_sims) < self.win_rate
            equity_paths[wins] *= (1 + f * self.reward_risk)
            equity_paths[~wins] *= (1 - f)

        pct5 = float(np.percentile(equity_paths, 5))
        pct50 = float(np.percentile(equity_paths, 50))
        pct95 = float(np.percentile(equity_paths, 95))

        return f, pct5, pct50, pct95

    def calculate_size(
        self,
        portfolio_value: float,
        sigma_daily: float,
        vol_multiplier: float,
        stop_dist: float,
        btc_price: float,
    ) -> int:
        """
        Calculate position size in contracts.

        Args:
            portfolio_value: Total portfolio in USD/INR
            sigma_daily: Daily volatility from GARCH
            vol_multiplier: Vol gate multiplier (0, 0.5, 1.0, 1.2)
            stop_dist: Distance to stop-loss in USD
            btc_price: Current BTC price

        Returns:
            Number of contracts (integer, minimum 1)
        """
        f, _, _, _ = self.monte_carlo_sizing()

        # Vol-adjusted size
        vol_scale = self.target_vol / (sigma_daily + 1e-9)
        raw_size = f * vol_scale * vol_multiplier
        capped_size = min(raw_size, self.max_risk_pct)

        # Convert to contracts
        risk_usd = portfolio_value * capped_size
        if stop_dist <= 0:
            stop_dist = btc_price * 0.003  # Fallback: 0.3% stop

        lot_size = int(risk_usd / stop_dist)
        lot_size = max(1, lot_size)

        logger.info(
            f"Sizing: kelly_f={f:.4f} vol_scale={vol_scale:.4f} "
            f"raw={raw_size:.4f} capped={capped_size:.4f} "
            f"risk_usd={risk_usd:.2f} contracts={lot_size}"
        )
        return lot_size


# ═══════════════════════════════════════════════════════════════════════
# Composite Score
# ═══════════════════════════════════════════════════════════════════════

def composite_score(
    hmm_conf: float,
    regime_dir: int,
    norm_ofi: float,
    kalman_velocity: float,
    iv_skew: float = 0.0,
    w_hmm: float = 0.35,
    w_of: float = 0.35,
    w_kal: float = 0.20,
    w_iv: float = 0.10,
) -> float:
    """
    Compute composite signal score.

    S = w_hmm * (regime_dir * hmm_conf) +
        w_of  * norm_ofi +
        w_kal * sign(kalman_velocity) * min(|v|/10, 1) +
        w_iv  * iv_skew

    Trade only when |S| > 0.50 and sign(S) matches OFI direction.
    """
    # HMM component: direction weighted by confidence
    hmm_score = regime_dir * hmm_conf

    # Kalman component: velocity direction, capped magnitude
    kal_magnitude = min(abs(kalman_velocity) / 10.0, 1.0)
    kal_score = np.sign(kalman_velocity) * kal_magnitude

    S = (w_hmm * hmm_score +
         w_of * norm_ofi +
         w_kal * kal_score +
         w_iv * iv_skew)

    return float(S)
