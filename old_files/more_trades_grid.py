"""Test configs with more trades but still all-positive Sharpe"""
import numpy as np
import pandas as pd
from collections import defaultdict

df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
df_15m = df_5m.resample("15min").agg({
    "open": "first", "high": "max", "low": "min",
    "close": "last", "volume": "sum"
}).dropna()

def run_bt(df, ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd, cap=10, lev=150):
    df = df.copy()
    df['ef'] = df['close'].ewm(span=ef, adjust=False).mean()
    df['es'] = df['close'].ewm(span=es, adjust=False).mean()
    df['et'] = df['close'].ewm(span=et, adjust=False).mean()
    hl = df['high'] - df['low']
    hc = np.abs(df['high'] - df['close'].shift())
    lc = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['vol'] = df['close'].pct_change().rolling(50).std()
    df['vma'] = df['vol'].rolling(50).mean()
    plus_dm = df['high'].diff().clip(lower=0)
    minus_dm = (-df['low'].diff()).clip(lower=0)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * plus_dm.rolling(14).mean() / atr14
    minus_di = 100 * minus_dm.rolling(14).mean() / atr14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    df['adx'] = dx.rolling(14).mean()

    max_pos = cap * lev
    eq = cap
    yearly_eq = defaultdict(list)
    yearly_tr = defaultdict(list)
    pos = None
    entry = sl = tp_px = size = 0.0
    hold = cool = 0

    for i in range(max(et + 50, 200), len(df)):
        row = df.iloc[i]
        yr = df.index[i].year
        yearly_eq[yr].append(eq)

        if pos:
            hold += 1
            exit_px = None
            if row['low'] <= sl: exit_px = sl
            elif row['high'] >= tp_px: exit_px = tp_px
            elif hold >= mh: exit_px = row['close']
            if exit_px:
                pnl = size * (exit_px - entry) / entry
                eq += pnl
                yearly_tr[yr].append(pnl)
                if pnl < 0: cool = i + cd
                pos = None; hold = 0
            continue

        if i <= cool or row['adx'] < adx: continue
        if row['close'] < row['et'] * (1 + tb): continue
        if pd.notna(row['vol']) and pd.notna(row['vma']):
            if row['vol'] > row['vma'] * vm: continue

        prev = df.iloc[i-1]
        if row['ef'] > row['es'] and prev['ef'] <= prev['es']:
            entry = row['close']
            atr_val = row['atr']
            sl = entry - sa * atr_val
            tp_px = entry + tp * sa * atr_val
            size = min((eq * rp) / (sa * atr_val / entry), max_pos)
            pos = 'long'; hold = 0

    yearly_stats = []
    for yr in sorted(yearly_eq.keys()):
        eq_s = pd.Series(yearly_eq[yr])
        if len(eq_s) < 2: continue
        rets = eq_s.pct_change().dropna()
        shp = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(35040)
        ret = (eq_s.iloc[-1] - eq_s.iloc[0]) / eq_s.iloc[0] * 100
        yearly_stats.append((yr, shp, ret, len(yearly_tr.get(yr, []))))

    return yearly_stats, eq

# Test configs with relaxed filters for more trades
configs = [
    # Reduce trend buffer from 5% to 3%
    (8, 34, 200, 2.5, 3.0, 22, 0.03, 2.5, 0.01, 32, 6),
    # Reduce trend buffer to 2%
    (8, 34, 200, 2.5, 3.0, 22, 0.02, 2.5, 0.01, 32, 6),
    # Lower ADX to 20
    (8, 34, 200, 2.5, 3.0, 20, 0.03, 2.5, 0.01, 32, 6),
    # Increase risk to 1.5%
    (8, 34, 200, 2.5, 3.0, 22, 0.03, 2.5, 0.015, 32, 6),
    # Combo: 2% buffer + ADX 20
    (8, 34, 200, 2.5, 3.0, 20, 0.02, 2.5, 0.01, 32, 6),
    # Combo: 3% buffer + ADX 20 + 1.5% risk
    (8, 34, 200, 2.5, 3.0, 20, 0.03, 2.5, 0.015, 32, 6),
    # Use 144 EMA trend instead of 200
    (8, 34, 144, 2.5, 3.0, 20, 0.02, 2.5, 0.015, 32, 4),
    # Aggressive: 144 EMA + 2% buffer + ADX 18
    (8, 34, 144, 2.5, 3.0, 18, 0.02, 2.5, 0.015, 32, 4),
]

print(f"Testing {len(configs)} configs for more trades...\n")
results = []

for i, (ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd) in enumerate(configs, 1):
    yearly, final = run_bt(df_15m, ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd)
    if not yearly: continue

    sharpes = [s for _, s, _, _ in yearly]
    trades = [n for _, _, _, n in yearly]
    min_shp = min(sharpes)
    avg_shp = np.mean(sharpes)
    total_ret = (final - 10) / 10 * 100
    total_trades = sum(trades)

    results.append((min_shp, avg_shp, total_ret, final, total_trades, (ef,es,et,sa,tp,adx,tb,vm,rp,mh,cd), yearly))

    flag = "✅" if min_shp >= 0 else "❌"
    print(f"{i:2}. MinShp={min_shp:+.2f} AvgShp={avg_shp:.2f} Ret={total_ret:+.1f}% Trades={total_trades} {flag}")

results.sort(key=lambda x: (x[0] >= 0, x[4]), reverse=True)

print(f"\n{'='*90}")
print("BEST ALL-POSITIVE CONFIGS (sorted by trade count):")
print(f"{'='*90}")

for rank, (ms, avs, tr, fc, ttrades, prm, yearly) in enumerate([r for r in results if r[0] >= 0][:5], 1):
    ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd = prm
    print(f"\n#{rank} MinShp={ms:+.2f} AvgShp={avs:.2f} TotRet={tr:+.1f}% Final=${fc:.2f} Trades={ttrades}")
    print(f"    EMA{ef}/{es} Trend{et} Stop{sa} TP{tp} ADX{adx} Buf{tb:.2f} Vol{vm} Risk{rp} Hold{mh} Cool{cd}")
    print(f"    {'Year':<6} {'Sharpe':>8} {'Return':>10} {'Trades':>8}")
    for yr, shp, ret, n in yearly:
        flag = "✅" if shp >= 0 else "❌"
        print(f"    {yr:<6} {shp:>8.2f} {ret:>+9.1f}% {n:>8}  {flag}")
