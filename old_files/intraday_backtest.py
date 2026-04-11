"""
Intraday Trading Bot Backtest - Optimized for Day Trading
Target: Sharpe Ratio 1.5+ on 15m/1h timeframes
Based on regime-aware allocation strategy from quick_test8.py
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Dict, Optional
from config import load_config

@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    side: str
    size: float
    pnl: float
    hold_bars: int
    exit_reason: str

@dataclass
class BacktestResult:
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    trade_sharpe: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_hold_bars: float
    calmar_ratio: float
    equity_curve: List[float]
    trades: List[Trade]

class IntradayStrategy:
    """
    Intraday regime-aware momentum strategy
    - Uses 15m bars for execution, 1h for trend
    - Maintains base BTC allocation during bullish regime
    - Adds signal-based position on momentum + confirmations
    """

    def __init__(self, params: Dict):
        # Timeframe params (intraday focused)
        self.ema_fast = params.get("ema_fast", 21)  # Faster for intraday
        self.ema_slow = params.get("ema_slow", 89)  # Shorter lookback

        # Allocation
        self.base_alloc = params.get("base_alloc", 0.25)  # Base BTC exposure
        self.signal_alloc = params.get("signal_alloc", 0.75)  # Signal position size

        # Risk management (tighter for intraday)
        self.stop_atr = params.get("stop_atr", 2.5)
        self.tp_rr = params.get("tp_rr", 2.0)  # Lower R:R for intraday
        self.risk_per_trade = params.get("risk_per_trade", 0.015)

        # Position management
        self.max_hold_bars = params.get("max_hold_bars", 32)  # ~8 hours on 15m
        self.min_bars_between = params.get("min_bars_between", 8)  # 2 hours

        # Filters
        self.adx_threshold = params.get("adx_threshold", 20.0)
        self.rsi_period = params.get("rsi_period", 14)
        self.rsi_oversold = params.get("rsi_oversold", 35)
        self.rsi_overbought = params.get("rsi_overbought", 65)

        # Confirmations
        self.vol_confirm = params.get("vol_confirm", True)
        self.momentum_confirm = params.get("momentum_confirm", True)
        self.pullback_entry = params.get("pullback_entry", True)
        self.pb_rsi_thresh = params.get("pb_rsi_thresh", 45.0)

        # Drawdown protection
        self.max_dd_cap = params.get("max_dd_cap", 0.20)

        # Long-only mode
        self.long_only = params.get("long_only", False)

        # Cooldown
        self.cooldown_after_loss = params.get("cooldown_after_loss", 4)  # 1 hour

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators"""
        df = df.copy()

        # EMAs
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow, adjust=False).mean()

        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        df['atr'] = true_range.rolling(14).mean()

        # ADX
        df['adx'] = self._calculate_adx(df)

        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # Volume MA
        if 'volume' in df.columns:
            df['vol_ma'] = df['volume'].rolling(20).mean()

        # Momentum
        df['momentum'] = df['close'].pct_change(5)

        return df

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX indicator"""
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        tr = pd.concat([
            high - low,
            abs(high - close.shift()),
            abs(low - close.shift())
        ], axis=1).max(axis=1)

        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()

        return adx

    def check_regime(self, row: pd.Series) -> str:
        """Determine market regime"""
        if row['ema_fast'] > row['ema_slow']:
            return 'bullish'
        elif row['ema_fast'] < row['ema_slow']:
            return 'bearish'
        return 'neutral'

    def check_entry_signal(self, df: pd.DataFrame, idx: int) -> Optional[str]:
        """Check for entry signals with confirmations"""
        if idx < self.ema_slow + 20:
            return None

        row = df.iloc[idx]
        prev_row = df.iloc[idx - 1]

        regime = self.check_regime(row)

        # ADX filter
        if row['adx'] < self.adx_threshold:
            return None

        # Bullish setup
        if regime == 'bullish':
            # Crossover or pullback entry
            if self.pullback_entry:
                # Wait for RSI pullback in uptrend
                if row['rsi'] < self.pb_rsi_thresh and row['rsi'] > 30:
                    confirms = 0

                    # Volume confirmation
                    if self.vol_confirm and 'volume' in df.columns:
                        if row['volume'] > row['vol_ma']:
                            confirms += 1

                    # Momentum confirmation
                    if self.momentum_confirm:
                        if row['momentum'] > 0:
                            confirms += 1

                    # Price above fast EMA
                    if row['close'] > row['ema_fast']:
                        confirms += 1

                    if confirms >= 2:
                        return 'long'
            else:
                # Direct crossover entry
                if (row['ema_fast'] > row['ema_slow'] and
                    prev_row['ema_fast'] <= prev_row['ema_slow']):
                    return 'long'

        # Bearish setup (optional for intraday)
        elif regime == 'bearish' and not self.long_only:
            if self.pullback_entry:
                if row['rsi'] > (100 - self.pb_rsi_thresh) and row['rsi'] < 70:
                    confirms = 0

                    if self.vol_confirm and 'volume' in df.columns:
                        if row['volume'] > row['vol_ma']:
                            confirms += 1

                    if self.momentum_confirm:
                        if row['momentum'] < 0:
                            confirms += 1

                    if row['close'] < row['ema_fast']:
                        confirms += 1

                    if confirms >= 2:
                        return 'short'

        return None

    def run(self, df: pd.DataFrame, initial_capital: float = 100000, silent: bool = False) -> BacktestResult:
        """Run backtest simulation"""
        df = self.calculate_indicators(df)

        equity = initial_capital
        equity_curve = [equity]
        trades: List[Trade] = []

        position = None
        entry_price = 0.0
        entry_time = None
        stop_loss = 0.0
        take_profit = 0.0
        position_size = 0.0
        hold_bars = 0
        cooldown_until = -1
        last_trade_bar = -999

        peak_equity = equity

        iterator = tqdm(range(len(df)), desc="Backtest") if not silent else range(len(df))

        for i in iterator:
            row = df.iloc[i]
            current_time = df.index[i]

            # Calculate current drawdown
            if equity > peak_equity:
                peak_equity = equity
            current_dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0

            # Regime-based base allocation (always hold some BTC in bull market)
            regime = self.check_regime(row)
            if regime == 'bullish':
                base_value = equity * self.base_alloc
                base_return = (row['close'] / df.iloc[i-1]['close'] - 1) if i > 0 else 0
                equity += base_value * base_return

            # Manage open position
            if position is not None:
                hold_bars += 1

                # Check exits
                exit_price = None
                exit_reason = None

                if position == 'long':
                    if row['low'] <= stop_loss:
                        exit_price = stop_loss
                        exit_reason = 'stop_loss'
                    elif row['high'] >= take_profit:
                        exit_price = take_profit
                        exit_reason = 'take_profit'
                    elif hold_bars >= self.max_hold_bars:
                        exit_price = row['close']
                        exit_reason = 'max_hold'
                    elif current_dd >= self.max_dd_cap:
                        exit_price = row['close']
                        exit_reason = 'dd_cap'
                else:  # short
                    if row['high'] >= stop_loss:
                        exit_price = stop_loss
                        exit_reason = 'stop_loss'
                    elif row['low'] <= take_profit:
                        exit_price = take_profit
                        exit_reason = 'take_profit'
                    elif hold_bars >= self.max_hold_bars:
                        exit_price = row['close']
                        exit_reason = 'max_hold'
                    elif current_dd >= self.max_dd_cap:
                        exit_price = row['close']
                        exit_reason = 'dd_cap'

                if exit_price is not None:
                    # Calculate P&L
                    if position == 'long':
                        pnl = (exit_price - entry_price) * position_size
                    else:
                        pnl = (entry_price - exit_price) * position_size

                    pnl_pct = pnl / equity
                    equity += pnl

                    trades.append(Trade(
                        entry_time=entry_time,
                        exit_time=current_time,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        side=position,
                        size=position_size,
                        pnl=pnl_pct,
                        hold_bars=hold_bars,
                        exit_reason=exit_reason
                    ))

                    # Cooldown after loss
                    if pnl < 0:
                        cooldown_until = i + self.cooldown_after_loss

                    position = None
                    hold_bars = 0
                    last_trade_bar = i

                equity_curve.append(equity)
                continue

            # Check for new entries
            if i <= cooldown_until:
                equity_curve.append(equity)
                continue

            if i - last_trade_bar < self.min_bars_between:
                equity_curve.append(equity)
                continue

            if current_dd >= self.max_dd_cap:
                equity_curve.append(equity)
                continue

            signal = self.check_entry_signal(df, i)

            if signal is not None:
                entry_price = row['close']
                entry_time = current_time
                atr = row['atr']

                # Calculate stops
                if signal == 'long':
                    stop_loss = entry_price - self.stop_atr * atr
                    take_profit = entry_price + self.tp_rr * self.stop_atr * atr
                else:
                    stop_loss = entry_price + self.stop_atr * atr
                    take_profit = entry_price - self.tp_rr * self.stop_atr * atr

                # Position sizing
                risk_amount = equity * self.risk_per_trade
                stop_distance = abs(entry_price - stop_loss)
                position_size = (risk_amount / stop_distance) * self.signal_alloc

                position = signal
                hold_bars = 0

            equity_curve.append(equity)

        return self._calculate_metrics(equity_curve, trades, initial_capital)

    def _calculate_metrics(self, equity_curve: List[float], trades: List[Trade],
                          initial_capital: float) -> BacktestResult:
        """Calculate performance metrics"""
        if not trades:
            return BacktestResult(0, 0, 0, 0, 0, 0, 0, 0, 0, equity_curve, [])

        # Returns
        total_return = (equity_curve[-1] / initial_capital) - 1

        # Drawdown
        equity_series = pd.Series(equity_curve)
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_dd = abs(drawdown.min())

        # Sharpe (annualized for 15m bars = 35040 bars/year)
        returns = equity_series.pct_change().dropna()
        sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(35040)

        # Trade metrics
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        win_rate = len(wins) / len(trades) if trades else 0
        profit_factor = sum(wins) / (abs(sum(losses)) + 1e-9) if losses else 999

        # Trade Sharpe
        trade_sharpe = (np.mean(pnls) / (np.std(pnls) + 1e-9)) * np.sqrt(len(pnls)) if len(pnls) > 1 else 0

        # Average hold
        avg_hold = np.mean([t.hold_bars for t in trades]) if trades else 0

        # Calmar
        calmar = total_return / (max_dd + 1e-9)

        return BacktestResult(
            total_return=total_return,
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            trade_sharpe=trade_sharpe,
            win_rate=win_rate,
            profit_factor=profit_factor,
            num_trades=len(trades),
            avg_hold_bars=avg_hold,
            calmar_ratio=calmar,
            equity_curve=equity_curve,
            trades=trades
        )

def DEFAULT_PARAMS():
    return {
        "ema_fast": 13,
        "ema_slow": 55,
        "base_alloc": 0.25,
        "signal_alloc": 0.75,
        "stop_atr": 2.0,
        "tp_rr": 2.0,
        "risk_per_trade": 0.015,
        "max_hold_bars": 32,
        "min_bars_between": 8,
        "adx_threshold": 20.0,
        "rsi_period": 14,
        "rsi_oversold": 35,
        "rsi_overbought": 65,
        "vol_confirm": True,
        "momentum_confirm": True,
        "pullback_entry": False,   # best from phase 1
        "pb_rsi_thresh": 45.0,
        "max_dd_cap": 0.20,
        "cooldown_after_loss": 4,
    }

def p(**kw):
    d = DEFAULT_PARAMS()
    d.update(kw)
    return d

def optimize_intraday(df_15m: pd.DataFrame):
    """Phase 1: wide sweep"""
    print(f"{'Config':<18} {'Return':>10} {'MaxDD':>9} {'Sharpe':>8} {'TrdShp':>8} {'WR':>7} {'PF':>7} {'Trades':>7} {'AvgHld':>7}")
    print("-" * 100)

    configs = [
        # Base alloc sweep
        ("ba20_nopb",  p(base_alloc=0.20)),
        ("ba25_nopb",  p(base_alloc=0.25)),
        ("ba30_nopb",  p(base_alloc=0.30)),
        ("ba35_nopb",  p(base_alloc=0.35)),

        # EMA pair sweep
        ("ema8_34",    p(ema_fast=8,  ema_slow=34)),
        ("ema13_55",   p(ema_fast=13, ema_slow=55)),
        ("ema13_89",   p(ema_fast=13, ema_slow=89)),
        ("ema21_89",   p(ema_fast=21, ema_slow=89)),
        ("ema21_144",  p(ema_fast=21, ema_slow=144)),
        ("ema34_144",  p(ema_fast=34, ema_slow=144)),

        # Stop/TP sweep
        ("s1.5_t2",    p(stop_atr=1.5, tp_rr=2.0)),
        ("s2_t2",      p(stop_atr=2.0, tp_rr=2.0)),
        ("s2_t3",      p(stop_atr=2.0, tp_rr=3.0)),
        ("s2.5_t2",    p(stop_atr=2.5, tp_rr=2.0)),
        ("s3_t2",      p(stop_atr=3.0, tp_rr=2.0)),

        # ADX sweep
        ("adx15",      p(adx_threshold=15.0)),
        ("adx20",      p(adx_threshold=20.0)),
        ("adx25",      p(adx_threshold=25.0)),

        # Hold bars
        ("hold16",     p(max_hold_bars=16)),
        ("hold24",     p(max_hold_bars=24)),
        ("hold48",     p(max_hold_bars=48)),

        # DD cap
        ("dd15",       p(max_dd_cap=0.15)),
        ("dd20",       p(max_dd_cap=0.20)),
        ("dd25",       p(max_dd_cap=0.25)),

        # Risk per trade
        ("risk1",      p(risk_per_trade=0.010)),
        ("risk2",      p(risk_per_trade=0.020)),

        # Signal alloc
        ("sa50",       p(signal_alloc=0.50)),
        ("sa100",      p(signal_alloc=1.00)),
        ("sa125",      p(signal_alloc=1.25)),

        # Long-only (no shorts)
        ("long_only",  p(long_only=True)),
    ]

    results = []
    for name, params in configs:
        strategy = IntradayStrategy(params)
        result = strategy.run(df_15m, silent=True)
        print(f"{name:<18} {result.total_return*100:>+9.2f}% {result.max_drawdown*100:>8.2f}% "
              f"{result.sharpe_ratio:>8.2f} {result.trade_sharpe:>8.2f} {result.win_rate*100:>6.1f}% "
              f"{result.profit_factor:>6.2f} {result.num_trades:>7} {result.avg_hold_bars:>6.1f}")
        results.append((name, result, params))

    results.sort(key=lambda x: x[1].sharpe_ratio, reverse=True)
    print(f"\nTOP 5:")
    for i, (name, r, _) in enumerate(results[:5], 1):
        print(f"  #{i} {name:<18} Sharpe={r.sharpe_ratio:.2f} Return={r.total_return*100:+.1f}% "
              f"DD={r.max_dd_cap*100:.0f}%" if hasattr(r, 'max_dd_cap') else
              f"  #{i} {name:<18} Sharpe={r.sharpe_ratio:.2f} Return={r.total_return*100:+.1f}% "
              f"DD={r.max_drawdown*100:.1f}% WR={r.win_rate*100:.1f}% Trades={r.num_trades}")

    return results

def walk_forward(df_15m: pd.DataFrame, best_params: Dict, config_name: str = "best"):
    """Walk-forward validation: 3m train, 1m test, 2w step"""
    print(f"\n{'='*90}")
    print(f"  WALK-FORWARD VALIDATION — {config_name}")
    print(f"{'='*90}")

    # 15m bars: 1 month ~ 2880 bars, 3 months ~ 8640
    train_bars = 90 * 24 * 4   # 3 months
    test_bars  = 30 * 24 * 4   # 1 month
    step_bars  = 14 * 24 * 4   # 2 weeks

    mini_grid = [
        p(**{k: v for k, v in best_params.items() if k not in ["base_alloc", "max_dd_cap"]},
           base_alloc=b, max_dd_cap=d)
        for b in [0.20, 0.25, 0.30]
        for d in [0.15, 0.20, 0.25]
    ]

    n = len(df_15m)
    fold = 0
    oos_list = []
    all_pnls = []

    print(f"  Train: 90d | Test: 30d | Step: 14d  ({n} total bars)")
    print(f"  {'Fold':<4} {'Train':<24} {'Test':<24} {'IS Shp':>7} {'OOS Shp':>8} {'OOS Ret':>9} {'OOS WR':>8} {'Trd':>5}")
    print(f"  {'-'*88}")

    i = 0
    while i + train_bars + test_bars <= n:
        fold += 1
        train_df = df_15m.iloc[i: i + train_bars]
        test_df  = df_15m.iloc[i + train_bars: i + train_bars + test_bars]

        ts = train_df.index[0].strftime("%Y-%m-%d")
        te = train_df.index[-1].strftime("%Y-%m-%d")
        vs = test_df.index[0].strftime("%Y-%m-%d")
        ve = test_df.index[-1].strftime("%Y-%m-%d")

        # IS: pick best from mini-grid
        best_is, best_p = -999, mini_grid[0]
        for mp in mini_grid:
            r = IntradayStrategy(mp).run(train_df, silent=True)
            if r.sharpe_ratio > best_is:
                best_is = r.sharpe_ratio
                best_p = mp

        # OOS
        oos = IntradayStrategy(best_p).run(test_df, silent=True)
        oos_list.append({"fold": fold, "is_shp": best_is, "oos_shp": oos.sharpe_ratio,
                          "oos_ret": oos.total_return, "oos_wr": oos.win_rate,
                          "trades": oos.num_trades})
        all_pnls += [t.pnl for t in oos.trades]

        print(f"  {fold:<4} {ts}->{te}  {vs}->{ve}  "
              f"{best_is:>7.2f} {oos.sharpe_ratio:>8.2f} "
              f"{oos.total_return*100:>+8.2f}% {oos.win_rate*100:>7.1f}% {oos.num_trades:>5}")

        i += step_bars

    if oos_list:
        profitable = sum(1 for r in oos_list if r["oos_ret"] > 0)
        avg_shp = np.mean([r["oos_shp"] for r in oos_list])
        avg_ret = np.mean([r["oos_ret"] for r in oos_list])
        avg_wr  = np.mean([r["oos_wr"] for r in oos_list if r["trades"] > 0]) if any(r["trades"] > 0 for r in oos_list) else 0
        agg_ts  = (np.mean(all_pnls) / (np.std(all_pnls) + 1e-9)) * np.sqrt(len(all_pnls)) if len(all_pnls) > 1 else 0

        print(f"  {'-'*88}")
        print(f"  AGGREGATE OOS ({fold} folds, {profitable} profitable)")
        print(f"  Avg OOS Sharpe:    {avg_shp:.2f}")
        print(f"  Agg Trade Sharpe:  {agg_ts:.2f}")
        print(f"  Avg OOS Return:    {avg_ret*100:+.2f}% / month")
        print(f"  Avg OOS WR:        {avg_wr*100:.1f}%")
        print(f"  Profitable Folds:  {profitable}/{fold}")
    print(f"{'='*90}")

if __name__ == "__main__":
    print("Loading data...")
    df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
    df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
    df_15m = df_5m.resample("15min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()
    print(f"Data: {len(df_15m)} bars (15m)\n")

    results = optimize_intraday(df_15m)

    # Walk-forward on top 3 configs
    print("\n\nRunning walk-forward on top 3 configs...")
    for name, r, params in results[:3]:
        walk_forward(df_15m, params, config_name=name)
