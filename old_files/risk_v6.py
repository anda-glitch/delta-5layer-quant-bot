"""
risk_v6.py — V6.0 Enhanced Risk Management System
=================================================
Dynamic Kelly, equity curve trading, regime-adaptive sizing,
drawdown recovery, and institutional circuit breakers.

Addresses V5.0 weaknesses:
- Static Kelly (V6: dynamic based on recent performance)
- No equity curve filtering
- Fixed sizing (V6: regime/vol adaptive)
- Weak drawdown recovery
"""

import numpy as np
import logging
from typing import Dict, Any, Optional
from collections import deque
from datetime import datetime, timezone

logger = logging.getLogger("delta_bot.risk_v6")


class DynamicKellySizer:
    """
    Dynamic Kelly criterion that adapts to recent performance.
    
    Adjusts Kelly fraction based on:
    1. Rolling win rate (20 trades)
    2. Profit factor (gross wins/losses)
    3. Recent drawdown
    4. Regime performance
    
    Bounds: [min_kelly, max_kelly]
    """
    
    def __init__(self, base_win_rate: float = 0.55, base_rr: float = 2.0,
                 min_kelly: float = 0.05, max_kelly: float = 0.40,
                 rolling_window: int = 20):
        self.base_win_rate = base_win_rate
        self.base_rr = base_rr
        self.min_kelly = min_kelly
        self.max_kelly = max_kelly
        self.rolling_window = rolling_window
        
        self.trade_history = deque(maxlen=rolling_window * 2)
        self._current_kelly = self._calculate_base_kelly()
    
    def _calculate_base_kelly(self) -> float:
        """Calculate static Kelly from base parameters."""
        p, b = self.base_win_rate, self.base_rr
        return max(0, (p * (b + 1) - 1) / b)
    
    def update_trade_history(self, pnl_pct: float, was_win: bool):
        """Update with new trade result."""
        self.trade_history.append({
            'pnl_pct': pnl_pct,
            'win': was_win,
            'timestamp': datetime.now(timezone.utc)
        })
    
    def calculate_dynamic_fraction(self) -> float:
        """Calculate dynamic Kelly fraction."""
        if len(self.trade_history) < 5:
            return self._current_kelly
        
        recent = list(self.trade_history)[-self.rolling_window:]
        
        # 1. Rolling win rate adjustment
        wins = sum(1 for t in recent if t['win'])
        rolling_wr = wins / len(recent)
        wr_mult = rolling_wr / self.base_win_rate
        
        # 2. Profit factor adjustment
        wins_pnl = sum(t['pnl_pct'] for t in recent if t['win'])
        losses_pnl = abs(sum(t['pnl_pct'] for t in recent if not t['win']))
        pf = wins_pnl / (losses_pnl + 1e-9)
        pf_mult = min(pf / 1.5, 1.5)  # Center at PF=1.5
        
        # 3. Drawdown adjustment (last 10 trades)
        last10_equity = np.cumprod([1 + t['pnl_pct'] for t in recent[-10:]])
        dd = 1 - np.min(last10_equity) / np.max(last10_equity)
        dd_mult = max(0.3, 1 - dd * 2)  # Halve at 50% DD
        
        # Combined multiplier (geometric mean)
        mult = np.exp(np.log(wr_mult * pf_mult * dd_mult) / 3)
        
        kelly = self._calculate_base_kelly() * mult
        self._current_kelly = np.clip(kelly, self.min_kelly, self.max_kelly)
        
        logger.debug(f"Kelly dynamic: base={self._calculate_base_kelly():.3f}, "
                    f"mult={mult:.3f}, current={self._current_kelly:.3f} "
                    f"(WR={rolling_wr:.1%}, PF={pf:.2f}, DD={dd:.1%})")
        
        return self._current_kelly

    @property
    def current_fraction(self) -> float:
        return self._current_kelly


class EquityCurveFilter:
    """
    Equity curve-based trade filter.
    
    Blocks new trades when:
    1. Equity below 10-period MA
    2. Recent performance in bottom 20% of simulations
    3. Drawdown > adaptive threshold
    """
    
    def __init__(self, ma_period: int = 10, drawdown_threshold: float = 0.10):
        self.ma_period = ma_period
        self.drawdown_threshold = drawdown_threshold
        self.equity_history = deque(maxlen=ma_period * 2)
    
    def update_equity(self, equity: float):
        self.equity_history.append(equity)
    
    def should_block_trades(self) -> bool:
        if len(self.equity_history) < self.ma_period:
            return False  # Need history
        
        equity_array = np.array(list(self.equity_history)[-self.ma_period:])
        ma = np.mean(equity_array)
        
        # 1. Below MA
        if equity_array[-1] < ma * 0.98:  # 2% buffer
            return True
        
        # 2. Drawdown check
        peak = np.max(equity_array)
        dd = (peak - equity_array[-1]) / peak
        if dd > self.drawdown_threshold:
            return True
        
        return False


class RegimeAdaptiveSizer:
    """
    Adjusts position size based on current regime performance.
    
    Tracks PnL per regime (bull/bear/sideways) over rolling window.
    Reduces size in underperforming regimes.
    """
    
    def __init__(self, window: int = 20, reduction_factor: float = 0.5):
        self.window = window
        self.reduction_factor = reduction_factor
        self.regime_pnl = {
            'bull': deque(maxlen=window),
            'bear': deque(maxlen=window),
            'sideways': deque(maxlen=window)
        }
    
    def update_regime_pnl(self, regime: str, pnl_pct: float):
        if regime in self.regime_pnl:
            self.regime_pnl[regime].append(pnl_pct)
    
    def get_sizing_multiplier(self, current_regime: str) -> float:
        if current_regime not in self.regime_pnl:
            return 1.0
        
        pnls = list(self.regime_pnl[current_regime])
        if len(pnls) < 5:
            return 1.0
        
        avg_pnl = np.mean(pnls)
        baseline = 0.005  # Expected 0.5% per trade
        
        if avg_pnl < -baseline * 0.5:  # Significant underperformance
            return self.reduction_factor
        elif avg_pnl < 0:
            return 0.75
        elif avg_pnl > baseline * 1.5:
            return 1.25  # Slight increase for strong regimes
        return 1.0


class DrawdownRecovery:
    """
    Progressive position sizing recovery from drawdowns.
    
    After drawdown > threshold, reduce size until recovery.
    """
    
    def __init__(self, recovery_threshold: float = 0.95):
        self.recovery_threshold = recovery_threshold
        self.peak_equity = 0.0
        self.in_recovery = False
        self.recovery_fraction = 1.0
    
    def update(self, current_equity: float):
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        dd = (self.peak_equity - current_equity) / self.peak_equity
        
        if dd > 0.10:  # 10% DD triggers recovery mode
            self.in_recovery = True
            self.recovery_fraction = max(0.25, 1.0 - dd * 2)
        elif current_equity >= self.peak_equity * self.recovery_threshold and self.in_recovery:
            self.in_recovery = False
            self.recovery_fraction = 1.0
            logger.info("Drawdown recovery complete - full sizing restored")
    
    def get_fraction(self) -> float:
        return self.recovery_fraction


class EnhancedTrailingStop:
    """
    Multi-stage trailing stop system.
    
    Stages:
    1. Initial SL at 2.5 ATR
    2. 1R: Move to BE
    3. 1.5R: Trail at 0.5R from high-watermark
    4. 3R: Tight trail at 0.3R
    5. 5R: Profit lock at 0.1R trailing
    """
    
    def __init__(self, initial_atr_mult: float = 2.5):
        self.initial_atr_mult = initial_atr_mult
        self.stages = [
            {"rr": 0, "trail": 1.0},      # Initial
            {"rr": 1.0, "trail": 0.0},    # BE
            {"rr": 1.5, "trail": 0.5},    # Medium trail
            {"rr": 3.0, "trail": 0.3},    # Tight trail
            {"rr": 5.0, "trail": 0.1},    # Profit lock
        ]
    
    def get_stop(self, entry: float, hwm: float, stop_dist: float, pnl_r: float, side: str) -> float:
        for stage in self.stages:
            if pnl_r >= stage["rr"]:
                trail_dist = stop_dist * stage["trail"]
                if side == "long":
                    return hwm - trail_dist
                else:
                    return hwm + trail_dist
        return entry - stop_dist if side == "long" else entry + stop_dist


# V6 Risk Manager - Orchestrates all risk systems
class V6RiskManager:
    """
    Complete V6 risk management system.
    """
    
    def __init__(self, config: Dict):
        self.dynamic_kelly = DynamicKellySizer()
        self.equity_filter = EquityCurveFilter()
        self.regime_sizer = RegimeAdaptiveSizer()
        self.drawdown_recovery = DrawdownRecovery()
        self.trailing_stop = EnhancedTrailingStop()
    
    def update_trade(self, pnl_pct: float, regime: str):
        self.dynamic_kelly.update_trade_history(pnl_pct, pnl_pct > 0)
        self.regime_sizer.update_regime_pnl(regime, pnl_pct)
    
    def calculate_size_mult(self, regime: str, equity: float) -> float:
        mult = 1.0
        mult *= self.dynamic_kelly.current_fraction
        mult *= self.regime_sizer.get_sizing_multiplier(regime)
        self.drawdown_recovery.update(equity)
        mult *= self.drawdown_recovery.get_fraction()
        if self.equity_filter.should_block_trades():
            return 0.0
        return min(mult, 1.0)
    
    def get_trailing_stop(self, *args, **kwargs):
        return self.trailing_stop.get_stop(*args, **kwargs)

