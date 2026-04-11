"""Find configs with more trades, accepting some negative years but overall profit"""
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

# Configs targeting 50-150 trades with overall profit
configs = [
    # Moderate filters - 144 EMA trend
    (8, 34, 144, 2.5, 2.5, 20, 0.02, 2.5, 0.015, 32, 4),
    (8, 34, 144, 2.0, 2.5, 20, 0.02, 2.5, 0.015, 32, 4),
    (8, 34, 144, 2.5, 3.0, 20, 0.02, 2.5, 0.015, 32, 4),

    # Lower trend buffer
    (8, 34, 200, 2.5, 2.5, 20, 0.01, 2.5, 0.015, 32, 4),
    (8, 34, 200, 2.5, 3.0, 20, 0.01, 2.5, 0.015, 32, 4),

    # Lower ADX
    (8, 34, 200, 2.5, 2.5, 18, 0.02, 2.5, 0.015, 32, 4),
    (8, 34, 144, 2.5, 2.5, 18, 0.02, 2.5, 0.015, 32, 4),

    # Higher vol threshold
    (8, 34, 200, 2.5, 2.5, 20, 0.02, 3.0, 0.015, 32, 4),
    (8, 34, 144, 2.5, 2.5, 20, 0.02, 3.0, 0.015, 32, 4),

    # Combo: 144 EMA + low buffer + ADX 18
    (8, 34, 144, 2.5, 2.5, 18, 0.01, 2.5, 0.015, 32, 4),
]

print(f"Testing {len(configs)} configs for more trades with overall profit...\n")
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
    neg_years = sum(1 for s in sharpes if s < 0)

    results.append((total_ret, min_shp, avg_shp, final, total_trades, neg_years,
                    (ef,es,et,sa,tp,adx,tb,vm,rp,mh,cd), yearly))

    flag = "✅" if total_ret > 0 else "❌"
    print(f"{i:2}. Ret={total_ret:+.1f}% MinShp={min_shp:+.2f} AvgShp={avg_shp:.2f} "
          f"Trades={total_trades} NegYrs={neg_years} {flag}")

# Sort by total return (best profit first)
results.sort(key=lambda x: x[0], reverse=True)

print(f"\n{'='*90}")
print("BEST PROFITABLE CONFIGS (sorted by total return):")
print(f"{'='*90}")

for rank, (tr, ms, avs, fc, ttrades, nyrs, prm, yearly) in enumerate([r for r in results if r[0] > 0][:5], 1):
    ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd = prm
    print(f"\n#{rank} TotRet={tr:+.1f}% Final=${fc:.2f} | MinShp={ms:+.2f} AvgShp={avs:.2f} | "
          f"Trades={ttrades} NegYears={nyrs}/7")
    print(f"    EMA{ef}/{es} Trend{et} Stop{sa} TP{tp} ADX{adx} Buf{tb:.2f} Vol{vm} Risk{rp} Hold{mh} Cool{cd}")
    print(f"    {'Year':<6} {'Sharpe':>8} {'Return':>10} {'Trades':>8}")
    for yr, shp, ret, n in yearly:
        flag = "✅" if shp >= 0 else "❌"
        print(f"    {yr:<6} {shp:>8.2f} {ret:>+9.1f}% {n:>8}  {flag}")
