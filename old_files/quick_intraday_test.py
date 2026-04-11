"""Quick intraday test - verify strategy works"""
import pandas as pd
import numpy as np
from intraday_backtest import IntradayStrategy, p

print("Loading data...")
df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
df_15m = df_5m.resample("15min").agg({
    "open": "first", "high": "max", "low": "min",
    "close": "last", "volume": "sum"
}).dropna()

# Test on recent 6 months only
df_test = df_15m.iloc[-17280:]  # ~6 months
print(f"Testing on {len(df_test)} bars (last 6 months)\n")

configs = [
    ("no_pb_base", p(pullback_entry=False)),
    ("no_pb_ema13", p(pullback_entry=False, ema_fast=13, ema_slow=55)),
    ("no_pb_stop2", p(pullback_entry=False, stop_atr=2.0, tp_rr=2.0)),
    ("no_pb_ba30", p(pullback_entry=False, base_alloc=0.30)),
]

print(f"{'Config':<16} {'Return':>10} {'Sharpe':>8} {'WR':>7} {'Trades':>7}")
print("-" * 60)

for name, params in configs:
    strategy = IntradayStrategy(params)
    result = strategy.run(df_test, silent=True)
    print(f"{name:<16} {result.total_return*100:>+9.2f}% {result.sharpe_ratio:>8.2f} "
          f"{result.win_rate*100:>6.1f}% {result.num_trades:>7}")
