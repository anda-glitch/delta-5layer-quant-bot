"""
BTC Backtest Engine V8.0 — Clean Regime-Aware Trend System

Objective:
- Maximize robustness and improve Sharpe ratio with simple, testable logic.
"""

import os
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import timedelta
from dataclasses import dataclass
from typing import List, Dict

from config import load_config, Config
from layers import ADXIndicator, KalmanPriceFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("backtest")


@dataclass
class BacktestResult:
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    num_trades: int
    equity_curve: List[float]


class BacktestEngine:
    def __init__(self, config: Config):
        self.config = config
        self.adx = ADXIndicator()

        self.portfolio_value = float(config.trading_capital)
        self.equity_curve = [self.portfolio_value]
        self.trades: List[Dict] = []
        self.annual_stats: Dict[int, List[float]] = {}

        # V8 controls

        self.max_hold_bars = 24               # reduce long tail holds
        self.cooldown_bars_after_loss = 10    # stronger anti-churn
        self.adx_threshold = 24.0
        self.ema_fast = 34
        self.ema_slow = 180
        self.stop_atr = 1.6
        self.tp_rr = 3.0
        self.risk_per_trade = 0.02

    def run_v4_5(self, df_1h: pd.DataFrame) -> BacktestResult:
        logger.info("Starting V8.0 Backtest Simulation...")

        close = df_1h["close"].values
        high = df_1h["high"].values
        low = df_1h["low"].values

        c_series = pd.Series(close)
        ema_fast = c_series.ewm(span=self.ema_fast, adjust=False).mean().values
        ema_slow = c_series.ewm(span=self.ema_slow, adjust=False).mean().values

        current_pos = None
        entry_price = stop_loss = take_profit = 0.0
        contracts = 0
        hold_bars = 0
        cooldown_until = -1

        start = max(500, self.ema_slow + 5)
        for i in tqdm(range(start, len(df_1h)), desc="V8.0 Sim"):
            ts = df_1h.index[i]
            y = ts.year
            if y not in self.annual_stats:
                self.annual_stats[y] = []

            px = close[i]
            h = high[i - 300:i]
            l = low[i - 300:i]
            c = close[i - 300:i]

            atr = KalmanPriceFilter.compute_atr(h, l, c, 14)
            adx_v = self.adx.calculate(h, l, c)

            # manage open position
            if current_pos is not None:
                hold_bars += 1
                exit_price = 0.0
                side_dir = 1 if current_pos == "long" else -1

                # hard stop/tp
                if current_pos == "long":
                    if low[i] <= stop_loss:
                        exit_price = stop_loss
                    elif high[i] >= take_profit:
                        exit_price = take_profit
                else:
                    if high[i] >= stop_loss:
                        exit_price = stop_loss
                    elif low[i] <= take_profit:
                        exit_price = take_profit

                # max hold exit
                if exit_price == 0.0 and hold_bars >= self.max_hold_bars:
                    exit_price = px

                if exit_price > 0.0:
                    # position notionally sized in BTC contract units
                    pnl_raw = (exit_price - entry_price) * contracts * 0.001 * side_dir
                    fee = abs(contracts * 0.001) * 0.0006
                    net_pnl = pnl_raw / (exit_price + 1e-9) - fee

                    self.portfolio_value += net_pnl
                    self.trades.append({"pnl": net_pnl, "year": y, "regime": "trend"})
                    self.annual_stats[y].append(net_pnl)

                    if net_pnl < 0:
                        cooldown_until = i + self.cooldown_bars_after_loss

                    current_pos = None
                    contracts = 0
                    hold_bars = 0

                self.equity_curve.append(self.portfolio_value)
                continue

            # entry guard cooldown
            if i <= cooldown_until:
                self.equity_curve.append(self.portfolio_value)
                continue

            # trend filters
            fast = ema_fast[i]
            slow = ema_slow[i]
            fast_prev = ema_fast[i - 3]
            slope_up = fast > fast_prev
            slope_down = fast < fast_prev

            long_signal = (fast > slow) and slope_up and (adx_v >= self.adx_threshold)
            short_signal = (fast < slow) and slope_down and (adx_v >= self.adx_threshold)

            if not (long_signal or short_signal):
                self.equity_curve.append(self.portfolio_value)
                continue

            stop_dist = max(self.stop_atr * atr, 0.004 * px)
            risk_money = self.portfolio_value * self.risk_per_trade
            denom = (stop_dist / (px + 1e-9)) * 0.001
            size = int(max(1, risk_money / (denom + 1e-12)))

            if size <= 0:
                self.equity_curve.append(self.portfolio_value)
                continue

            if long_signal:
                current_pos = "long"
                entry_price = px
                stop_loss = px - stop_dist
                take_profit = px + self.tp_rr * stop_dist
            else:
                current_pos = "short"
                entry_price = px
                stop_loss = px + stop_dist
                take_profit = px - self.tp_rr * stop_dist

            contracts = size
            hold_bars = 0
            self.equity_curve.append(self.portfolio_value)

        return self._calculate_metrics()

    def _calculate_metrics(self) -> BacktestResult:
        if not self.trades:
            return BacktestResult(0, 0, 0, 0, 0, 0, self.equity_curve)

        returns = pd.Series(self.equity_curve).pct_change().dropna()
        total_return = (self.equity_curve[-1] / self.equity_curve[0]) - 1

        equity_series = pd.Series(self.equity_curve)
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / (rolling_max + 1e-9)
        max_dd = abs(drawdown.min())

        sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(8760)

        num_trades = len(self.trades)
        win_rate = len([t for t in self.trades if t["pnl"] > 0]) / max(num_trades, 1)
        gross_p = sum(t["pnl"] for t in self.trades if t["pnl"] > 0)
        gross_l = abs(sum(t["pnl"] for t in self.trades if t["pnl"] < 0))
        profit_factor = gross_p / (gross_l + 1e-9)

        return BacktestResult(total_return, max_dd, sharpe, win_rate, profit_factor, num_trades, self.equity_curve)


def generate_report(result: BacktestResult, annual_stats: Dict, filename: str, v_name: str = "V8.0 Clean Regime Trend"):
    report = (
        f"# Backtest Report: {v_name}\n\n## Summary\n"
        f"- **Total Return:** {result.total_return*100:+.2f}%\n"
        f"- **Max Drawdown:** {result.max_drawdown*100:.2f}%\n"
        f"- **Sharpe Ratio:** {result.sharpe_ratio:.2f}\n"
        f"- **Win Rate:** {result.win_rate*100:.1f}%\n"
        f"- **Profit Factor:** {result.profit_factor:.2f}\n"
        f"- **Total Trades:** {result.num_trades}\n"
    )

    report += "\n## Yearly Breakdown\n| Year | Net PnL (BTC) | Trades |\n| :--- | :--- | :--- |\n"
    for y in sorted(annual_stats.keys()):
        pnl = sum(annual_stats[y])
        count = len(annual_stats[y])
        report += f"| {y} | {pnl:+.4f} | {count} |\n"

    with open(filename, "w") as f:
        f.write(report)
    print(f"Report saved to {filename}")


def main():
    try:
        from cinematic_hmm import render_cinematic_plot
    except ImportError:
        render_cinematic_plot = None

    config = load_config()
    engine = BacktestEngine(config)

    p5 = "data/btc_5m_2020_2026.parquet"
    if os.path.exists(p5):
        df_raw = pd.read_parquet(p5)
        df_raw.index = pd.to_datetime(df_raw["time"], unit="s") if not isinstance(df_raw.index, pd.DatetimeIndex) else df_raw.index
        df_1h = df_raw.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()

        result = engine.run_v4_5(df_1h)

        print("\n[bold yellow]--- Regime Performance Audit ---[/]")
        print(f"Regime trend     : {len(engine.trades):4} trades | WR: {result.win_rate:5.1%} | PF: {result.profit_factor:.2f}")

        generate_report(result, engine.annual_stats, "backtest_report_v8.0.md", v_name="V8.0 Clean Regime Trend")

        if render_cinematic_plot is not None:
            render_cinematic_plot(df_1h, engine.equity_curve, out_path="Hidden_Markov_Regime.png")

        print(
            f"\n[green]✅ V8.0 Results: Return: {result.total_return*100:+.2f}% | "
            f"DD: {result.max_drawdown*100:.2f}% | Sharpe: {result.sharpe_ratio:.2f}[/]"
        )
    else:
        print("[red]❌ Parquet not found[/]")


if __name__ == "__main__":
    from rich import print
    main()
