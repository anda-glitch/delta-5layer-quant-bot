"""
High Leverage Backtest Engine - $10 capital with 150x leverage
Provides yearly breakdown of performance metrics
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Dict
from collections import defaultdict

@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    side: str
    size: float
    pnl: float
    pnl_pct: float
    hold_bars: int
    exit_reason: str
    year: int

@dataclass
class YearlyStats:
    year: int
    return_pct: float
    max_dd: float
    sharpe: float
    trade_sharpe: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_hold_bars: float
    start_capital: float
    end_capital: float

class LeverageBacktest:
    """
    Backtest with high leverage (150x) and small capital ($10)
    """

    def __init__(self, initial_capital: float = 10.0, leverage: int = 150):
        self.initial_capital = initial_capital
        self.leverage = leverage
        self.max_position_size = initial_capital * leverage  # $1,500 max position

        # Strategy params (optimized from intraday)
        self.ema_fast = 8
        self.ema_slow = 34
        self.stop_atr = 2.0
        self.tp_rr = 2.0
        self.risk_per_trade = 0.015
        self.max_hold_bars = 32
        self.adx_threshold = 22.0
        self.cooldown_after_loss = 4

        # Bear market protection
        self.ema_trend = 200  # Long-term trend filter
        self.trend_buffer = 0.03  # Must be 3% above 200 EMA to trade
        self.vol_lookback = 50  # Volatility lookback period
        self.vol_threshold = 1.8  # Skip trades if volatility > 1.8x average
        self.min_adx = 22.0  # Moderate ADX requirement

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate EMAs, ATR, ADX"""
        df = df.copy()

        # EMAs
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow, adjust=False).mean()
        df['ema_trend'] = df['close'].ewm(span=self.ema_trend, adjust=False).mean()

        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        df['atr'] = true_range.rolling(14).mean()

        # Volatility (for filtering high-vol periods)
        df['volatility'] = df['close'].pct_change().rolling(self.vol_lookback).std()
        df['vol_ma'] = df['volatility'].rolling(self.vol_lookback).mean()

        # ADX
        df['adx'] = self._calculate_adx(df)

        return df

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX"""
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

    def run(self, df: pd.DataFrame, silent: bool = False) -> Dict:
        """Run backtest with yearly breakdown"""
        df = self.calculate_indicators(df)

        capital = self.initial_capital
        equity_curve = [capital]
        all_trades: List[Trade] = []
        yearly_trades = defaultdict(list)
        yearly_equity = defaultdict(list)

        position = None
        entry_price = 0.0
        entry_time = None
        stop_loss = 0.0
        take_profit = 0.0
        position_size = 0.0
        hold_bars = 0
        cooldown_until = -1

        start_idx = max(100, self.ema_slow + 20)
        iterator = tqdm(range(start_idx, len(df)), desc="Backtest") if not silent else range(start_idx, len(df))

        for i in iterator:
            row = df.iloc[i]
            current_time = df.index[i]
            year = current_time.year

            # Track yearly equity
            yearly_equity[year].append(capital)

            # Manage open position
            if position is not None:
                hold_bars += 1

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

                if exit_price is not None:
                    # Calculate P&L
                    if position == 'long':
                        pnl_pct = (exit_price - entry_price) / entry_price
                    else:
                        pnl_pct = (entry_price - exit_price) / entry_price

                    pnl = position_size * pnl_pct
                    capital += pnl

                    trade = Trade(
                        entry_time=entry_time,
                        exit_time=current_time,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        side=position,
                        size=position_size,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        hold_bars=hold_bars,
                        exit_reason=exit_reason,
                        year=year
                    )

                    all_trades.append(trade)
                    yearly_trades[year].append(trade)

                    if pnl < 0:
                        cooldown_until = i + self.cooldown_after_loss

                    position = None
                    hold_bars = 0

                equity_curve.append(capital)
                continue

            # Entry logic
            if i <= cooldown_until:
                equity_curve.append(capital)
                continue

            # Check for entry signal
            if row['adx'] < self.adx_threshold:
                equity_curve.append(capital)
                continue

            # Volatility filter - skip high volatility periods
            if pd.notna(row['volatility']) and pd.notna(row['vol_ma']):
                if row['volatility'] > row['vol_ma'] * self.vol_threshold:
                    equity_curve.append(capital)
                    continue

            # Bear market filter - must be significantly above 200 EMA
            if row['close'] < row['ema_trend'] * (1 + self.trend_buffer):
                equity_curve.append(capital)
                continue

            # EMA crossover
            prev_row = df.iloc[i-1]
            if row['ema_fast'] > row['ema_slow'] and prev_row['ema_fast'] <= prev_row['ema_slow']:
                # Long entry
                entry_price = row['close']
                entry_time = current_time
                atr = row['atr']

                # Calculate stops
                stop_loss = entry_price - self.stop_atr * atr
                take_profit = entry_price + self.tp_rr * self.stop_atr * atr

                # Position sizing with leverage (reduce risk in bear markets)
                current_risk = self.risk_per_trade
                if row['close'] < row['ema_trend'] * 1.05:  # Within 5% of 200 EMA
                    current_risk = self.bear_mode_risk

                risk_amount = capital * current_risk
                stop_distance = abs(entry_price - stop_loss)
                position_size = min(
                    (risk_amount / (stop_distance / entry_price)),
                    self.max_position_size
                )

                position = 'long'
                hold_bars = 0

            equity_curve.append(capital)

        # Calculate yearly stats
        yearly_stats = []
        for year in sorted(yearly_equity.keys()):
            year_equity = yearly_equity[year]
            year_trades = yearly_trades[year]

            if not year_equity or not year_trades:
                continue

            start_cap = year_equity[0]
            end_cap = year_equity[-1]
            year_return = (end_cap - start_cap) / start_cap

            # Drawdown
            eq_series = pd.Series(year_equity)
            rolling_max = eq_series.cummax()
            dd = (eq_series - rolling_max) / rolling_max
            max_dd = abs(dd.min())

            # Returns for Sharpe
            returns = eq_series.pct_change().dropna()
            sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(35040)  # 15m bars

            # Trade metrics
            pnls = [t.pnl for t in year_trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p < 0]

            win_rate = len(wins) / len(year_trades) if year_trades else 0
            profit_factor = sum(wins) / (abs(sum(losses)) + 1e-9) if losses else 999
            trade_sharpe = (np.mean(pnls) / (np.std(pnls) + 1e-9)) * np.sqrt(len(pnls)) if len(pnls) > 1 else 0
            avg_hold = np.mean([t.hold_bars for t in year_trades]) if year_trades else 0

            yearly_stats.append(YearlyStats(
                year=year,
                return_pct=year_return * 100,
                max_dd=max_dd * 100,
                sharpe=sharpe,
                trade_sharpe=trade_sharpe,
                win_rate=win_rate * 100,
                profit_factor=profit_factor,
                num_trades=len(year_trades),
                avg_hold_bars=avg_hold,
                start_capital=start_cap,
                end_capital=end_cap
            ))

        return {
            'yearly_stats': yearly_stats,
            'all_trades': all_trades,
            'equity_curve': equity_curve,
            'final_capital': capital
        }

def print_yearly_report(results: Dict, initial_capital: float, leverage: int):
    """Print formatted yearly breakdown"""
    print(f"\n{'='*120}")
    print(f"BACKTEST RESULTS - ${initial_capital:.2f} Starting Capital | {leverage}x Leverage")
    print(f"{'='*120}\n")

    yearly_stats = results['yearly_stats']

    print(f"{'Year':<6} {'Return':>12} {'MaxDD':>10} {'Sharpe':>8} {'TrdShp':>8} {'WR':>7} {'PF':>7} {'Trades':>8} {'AvgHld':>8} {'Start $':>10} {'End $':>12}")
    print("-" * 120)

    for stats in yearly_stats:
        print(f"{stats.year:<6} {stats.return_pct:>+11.2f}% {stats.max_dd:>9.2f}% "
              f"{stats.sharpe:>8.2f} {stats.trade_sharpe:>8.2f} {stats.win_rate:>6.1f}% "
              f"{stats.profit_factor:>6.2f} {stats.num_trades:>8} {stats.avg_hold_bars:>7.1f} "
              f"${stats.start_capital:>9.2f} ${stats.end_capital:>11.2f}")

    print("-" * 120)

    # Overall stats
    final_capital = results['final_capital']
    total_return = (final_capital - initial_capital) / initial_capital * 100
    all_trades = results['all_trades']

    if all_trades:
        all_pnls = [t.pnl for t in all_trades]
        wins = [p for p in all_pnls if p > 0]
        losses = [p for p in all_pnls if p < 0]

        overall_wr = len(wins) / len(all_trades) * 100
        overall_pf = sum(wins) / (abs(sum(losses)) + 1e-9) if losses else 999

        print(f"\nOVERALL PERFORMANCE:")
        print(f"  Initial Capital:  ${initial_capital:.2f}")
        print(f"  Final Capital:    ${final_capital:.2f}")
        print(f"  Total Return:     {total_return:+.2f}%")
        print(f"  Total Trades:     {len(all_trades)}")
        print(f"  Win Rate:         {overall_wr:.1f}%")
        print(f"  Profit Factor:    {overall_pf:.2f}")

    print(f"\n{'='*120}\n")

if __name__ == "__main__":
    print("Loading data...")
    df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
    df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
    df_15m = df_5m.resample("15min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()

    print(f"Data: {len(df_15m)} bars (15m timeframe)")
    print(f"Period: {df_15m.index[0]} to {df_15m.index[-1]}\n")

    # Run backtest with $10 and 150x leverage
    engine = LeverageBacktest(initial_capital=10.0, leverage=150)
    results = engine.run(df_15m)

    # Print yearly breakdown
    print_yearly_report(results, initial_capital=10.0, leverage=150)
