"""
Long+Short strategy: 2+ trades/day target
Short in bear markets, long in bull markets
"""
import numpy as np
import pandas as pd
from collections import defaultdict

df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
df_15m = df_5m.resample("15min").agg({
    "open": "first", "high": "max", "low": "min",
    "close": "last", "volume": "sum"
}).dropna()

def run_bt(df, ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd, cap=10.0, lev=150):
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
            if pos == 'long':
                if row['low'] <= sl: exit_px = sl
                elif row['high'] >= tp_px: exit_px = tp_px
                elif hold >= mh: exit_px = row['close']
            else:  # short
                if row['high'] >= sl: exit_px = sl
                elif row['low'] <= tp_px: exit_px = tp_px
                elif hold >= mh: exit_px = row['close']

            if exit_px is not None:
                if pos == 'long':
                    pnl = size * (exit_px - entry) / entry
                else:
                    pnl = size * (entry - exit_px) / entry
                eq += pnl
                yearly_tr[yr].append(pnl)
                if pnl < 0: cool = i + cd
                pos = None; hold = 0
            continue

        if i <= cool or row['adx'] < adx: continue
        if pd.notna(row['vol']) and pd.notna(row['vma']):
            if row['vol'] > row['vma'] * vm: continue

        prev = df.iloc[i-1]
        trend_up = row['close'] > row['et'] * (1 + tb)
        trend_dn = row['close'] < row['et'] * (1 - tb)

        # Long signal in uptrend
        if trend_up and row['ef'] > row['es'] and prev['ef'] <= prev['es']:
            entry = row['close']
            atr_val = row['atr']
            sl = entry - sa * atr_val
            tp_px = entry + tp * sa * atr_val
            size = min((eq * rp) / (sa * atr_val / entry), max_pos)
            pos = 'long'; hold = 0

        # Short signal in downtrend
        elif trend_dn and row['ef'] < row['es'] and prev['ef'] >= prev['es']:
            entry = row['close']
            atr_val = row['atr']
            sl = entry + sa * atr_val
            tp_px = entry - tp * sa * atr_val
            size = min((eq * rp) / (sa * atr_val / entry), max_pos)
            pos = 'short'; hold = 0

    yearly_stats = []
    for yr in sorted(yearly_eq.keys()):
        eq_s = pd.Series(yearly_eq[yr])
        if len(eq_s) < 2: continue
        rets = eq_s.pct_change().dropna()
        shp = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(35040)
        ret = (eq_s.iloc[-1] - eq_s.iloc[0]) / eq_s.iloc[0] * 100
        yearly_stats.append((yr, shp, ret, len(yearly_tr.get(yr, []))))

    return yearly_stats, eq

# Grid: target 2+ trades/day = ~700+/year
configs = [
    # Fast EMAs, moderate filters
    ("A  ema5/21  t144",   (5,  21, 144, 2.0, 2.0, 18, 0.01, 2.5, 0.01, 24, 2)),
    ("B  ema5/21  t144",   (5,  21, 144, 1.5, 2.0, 18, 0.01, 2.5, 0.01, 24, 2)),
    ("C  ema8/34  t144",   (8,  34, 144, 2.0, 2.0, 18, 0.01, 2.5, 0.01, 24, 2)),
    ("D  ema8/21  t144",   (8,  21, 144, 2.0, 2.0, 18, 0.01, 2.5, 0.01, 24, 2)),
    ("E  ema5/13  t89 ",   (5,  13,  89, 2.0, 2.0, 18, 0.01, 2.5, 0.01, 16, 2)),
    ("F  ema3/13  t89 ",   (3,  13,  89, 2.0, 2.0, 15, 0.01, 2.5, 0.01, 16, 2)),
    ("G  ema3/8   t55 ",   (3,   8,  55, 1.5, 2.0, 15, 0.01, 3.0, 0.008, 12, 2)),
    ("H  ema5/21  t200",   (5,  21, 200, 2.0, 2.0, 18, 0.01, 2.5, 0.01, 24, 2)),
    # Risk variations on best
    ("I  ema5/21  r0.5%",  (5,  21, 144, 2.0, 2.0, 18, 0.01, 2.5, 0.005, 24, 2)),
    ("J  ema5/21  r1.5%",  (5,  21, 144, 2.0, 2.0, 18, 0.01, 2.5, 0.015, 24, 2)),
    # No trend buffer
    ("K  ema5/21  tb0  ",  (5,  21, 144, 2.0, 2.0, 18, 0.00, 2.5, 0.01, 24, 2)),
    ("L  ema8/34  tb0  ",  (8,  34, 144, 2.0, 2.0, 18, 0.00, 2.5, 0.01, 24, 2)),
]

print(f"{'Config':<24} {'Ret':>9} {'MinShp':>8} {'AvgShp':>8} {'Trades':>8} {'NegYrs':>8}")
print("-" * 75)

results = []
for label, (ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd) in configs:
    yearly, final = run_bt(df_15m, ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd)
    if not yearly: continue
    sharpes = [s for _, s, _, _ in yearly]
    trades_by_yr = [n for _, _, _, n in yearly]
    min_shp = min(sharpes)
    avg_shp = np.mean(sharpes)
    total_ret = (final - 10) / 10 * 100
    total_trades = sum(trades_by_yr)
    neg_yrs = sum(1 for s in sharpes if s < 0)
    results.append((total_ret, min_shp, avg_shp, final, total_trades, neg_yrs,
                    (ef,es,et,sa,tp,adx,tb,vm,rp,mh,cd), yearly, label))
    flag = "✅" if total_ret > 0 and neg_yrs <= 2 else ("⚠️" if total_ret > 0 else "❌")
    print(f"{label:<24} {total_ret:>+8.1f}% {min_shp:>8.2f} {avg_shp:>8.2f} {total_trades:>8} {neg_yrs:>8}  {flag}")

# Sort: profitable first, then by min_sharpe (least negative), then trade count
results.sort(key=lambda x: (x[0] > 0, x[1], x[4]), reverse=True)

print(f"\n{'='*90}")
print("BEST RESULTS (profitable + most trades + fewest negative Sharpe years):")
print(f"{'='*90}")

for rank, (tr, ms, avs, fc, ttrades, nyrs, prm, yearly, lbl) in enumerate(results[:5], 1):
    ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd = prm
    trd_per_day = ttrades / (365 * 6)
    print(f"\n#{rank} {lbl.strip()}")
    print(f"    TotRet={tr:+.1f}% Final=${fc:.2f} | MinShp={ms:+.2f} AvgShp={avs:.2f} | "
          f"Trades={ttrades} (~{trd_per_day:.1f}/day) NegYears={nyrs}/7")
    print(f"    EMA{ef}/{es} Trend{et} Stop{sa} TP{tp} ADX{adx} Buf{tb:.2f} Vol{vm} Risk{rp:.3f} Hold{mh} Cool{cd}")
    print(f"    {'Year':<6} {'Sharpe':>8} {'Return':>10} {'Trades':>8}")
    for yr, shp, ret, n in yearly:
        flag = "✅" if shp >= 0 else "❌"
        print(f"    {yr:<6} {shp:>8.2f} {ret:>+9.1f}% {n:>8}  {flag}")
