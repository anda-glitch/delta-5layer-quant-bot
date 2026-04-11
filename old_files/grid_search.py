"""
Grid search to find parameters giving all-positive yearly Sharpe
"""
import numpy as np
import pandas as pd
from collections import defaultdict

print("Loading data...")
df_5m = pd.read_parquet("data/btc_5m_2020_2026.parquet")
df_5m.index = pd.to_datetime(df_5m["time"], unit="s")
df_15m = df_5m.resample("15min").agg({
    "open": "first", "high": "max", "low": "min",
    "close": "last", "volume": "sum"
}).dropna()
print(f"Data: {len(df_15m)} bars\n")

def calc_indicators(df, ema_fast, ema_slow, ema_trend, vol_lb):
    df = df.copy()
    df['ema_fast'] = df['close'].ewm(span=ema_fast, adjust=False).mean()
    df['ema_slow'] = df['close'].ewm(span=ema_slow, adjust=False).mean()
    df['ema_trend'] = df['close'].ewm(span=ema_trend, adjust=False).mean()
    hl = df['high'] - df['low']
    hc = np.abs(df['high'] - df['close'].shift())
    lc = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['vol'] = df['close'].pct_change().rolling(vol_lb).std()
    df['vol_ma'] = df['vol'].rolling(vol_lb).mean()
    plus_dm = df['high'].diff().clip(lower=0)
    minus_dm = (-df['low'].diff()).clip(lower=0)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * plus_dm.rolling(14).mean() / atr14
    minus_di = 100 * minus_dm.rolling(14).mean() / atr14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    df['adx'] = dx.rolling(14).mean()
    return df

def run_backtest(df, ema_fast, ema_slow, ema_trend, stop_atr, tp_rr,
                 adx_min, trend_buf, vol_mult, risk_pct, max_hold, cooldown,
                 initial_capital=10.0, leverage=150):
    max_pos = initial_capital * leverage
    cap = initial_capital
    equity_curve = [cap]
    yearly_eq = defaultdict(list)
    yearly_trades = defaultdict(list)

    pos = None
    entry_px = sl = tp = size = 0.0
    hold_bars = 0
    cool_until = -1

    start = max(ema_trend + 50, 200)
    for i in range(start, len(df)):
        row = df.iloc[i]
        year = df.index[i].year
        yearly_eq[year].append(cap)

        if pos is not None:
            hold_bars += 1
            exit_px = None
            if pos == 'long':
                if row['low'] <= sl:    exit_px = sl
                elif row['high'] >= tp: exit_px = tp
                elif hold_bars >= max_hold: exit_px = row['close']
            if exit_px:
                pnl = size * (exit_px - entry_px) / entry_px
                cap += pnl
                yearly_trades[year].append(pnl)
                if pnl < 0: cool_until = i + cooldown
                pos = None; hold_bars = 0
            equity_curve.append(cap)
            continue

        if i <= cool_until:
            equity_curve.append(cap); continue
        if row['adx'] < adx_min:
            equity_curve.append(cap); continue
        if row['close'] < row['ema_trend'] * (1 + trend_buf):
            equity_curve.append(cap); continue
        if pd.notna(row['vol']) and pd.notna(row['vol_ma']):
            if row['vol'] > row['vol_ma'] * vol_mult:
                equity_curve.append(cap); continue

        prev = df.iloc[i-1]
        if row['ema_fast'] > row['ema_slow'] and prev['ema_fast'] <= prev['ema_slow']:
            entry_px = row['close']
            atr = row['atr']
            sl = entry_px - stop_atr * atr
            tp = entry_px + tp_rr * stop_atr * atr
            stop_dist = stop_atr * atr
            size = min((cap * risk_pct) / (stop_dist / entry_px), max_pos)
            pos = 'long'; hold_bars = 0

        equity_curve.append(cap)

    # Yearly stats
    yearly_sharpes = []
    yearly_stats = []
    for year in sorted(yearly_eq.keys()):
        eq = pd.Series(yearly_eq[year])
        trades = yearly_trades.get(year, [])
        if len(eq) < 2: continue
        rets = eq.pct_change().dropna()
        shp = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(35040)
        ret = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0] * 100
        yearly_sharpes.append(shp)
        yearly_stats.append((year, shp, ret, len(trades)))

    return yearly_sharpes, yearly_stats, cap

# Parameter grid
ema_fasts   = [8, 13]
ema_slows   = [34, 55]
ema_trends  = [144, 200]
stop_atrs   = [2.0, 2.5, 3.0]
tp_rrs      = [2.0, 2.5, 3.0]
adx_mins    = [18, 22, 25]
trend_bufs  = [0.0, 0.02, 0.05]
vol_mults   = [2.0, 2.5, 3.0]
risk_pcts   = [0.01, 0.015, 0.02]
max_holds   = [24, 32, 48]
cooldowns   = [4, 6, 8]

best_candidates = []
count = 0
total = (len(ema_fasts) * len(ema_slows) * len(ema_trends) *
         len(stop_atrs) * len(tp_rrs) * len(adx_mins) *
         len(trend_bufs) * len(vol_mults) * len(risk_pcts) *
         len(max_holds) * len(cooldowns))

print(f"Testing {total:,} parameter combinations...")
print(f"Looking for configs where ALL yearly Sharpe >= 0...\n")

# Precompute indicators
cached_dfs = {}
for ef in ema_fasts:
    for es in ema_slows:
        for et in ema_trends:
            key = (ef, es, et)
            cached_dfs[key] = calc_indicators(df_15m, ef, es, et, vol_lb=50)

for ef in ema_fasts:
    for es in ema_slows:
        for et in ema_trends:
            df = cached_dfs[(ef, es, et)]
            for sa in stop_atrs:
                for tp in tp_rrs:
                    for adx in adx_mins:
                        for tb in trend_bufs:
                            for vm in vol_mults:
                                for rp in risk_pcts:
                                    for mh in max_holds:
                                        for cd in cooldowns:
                                            count += 1
                                            yearly_sharpes, yearly_stats, final_cap = run_backtest(
                                                df, ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd
                                            )
                                            if not yearly_sharpes: continue

                                            min_shp = min(yearly_sharpes)
                                            avg_shp = np.mean(yearly_sharpes)
                                            total_ret = (final_cap - 10.0) / 10.0 * 100

                                            if min_shp >= 0 and avg_shp >= 0.8 and total_ret > 10:
                                                best_candidates.append({
                                                    'params': (ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd),
                                                    'min_sharpe': min_shp,
                                                    'avg_sharpe': avg_shp,
                                                    'total_return': total_ret,
                                                    'final_cap': final_cap,
                                                    'yearly_stats': yearly_stats,
                                                    'yearly_sharpes': yearly_sharpes,
                                                })

                                            if count % 50000 == 0:
                                                print(f"  Progress: {count:,}/{total:,} | Candidates: {len(best_candidates)}")

print(f"\nSearch complete. Found {len(best_candidates)} valid configs.\n")

if best_candidates:
    best_candidates.sort(key=lambda x: x['avg_sharpe'], reverse=True)

    print("="*100)
    print("TOP 5 ALL-POSITIVE-SHARPE CONFIGURATIONS:")
    print("="*100)

    for rank, c in enumerate(best_candidates[:5], 1):
        ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd = c['params']
        print(f"\n#{rank} — Min Sharpe: {c['min_sharpe']:.2f} | Avg Sharpe: {c['avg_sharpe']:.2f} | "
              f"Total Return: {c['total_return']:+.1f}% | Final: ${c['final_cap']:.2f}")
        print(f"     EMA {ef}/{es} | Trend EMA {et} | Stop {sa}ATR | TP {tp}R | "
              f"ADX {adx} | TrendBuf {tb*100:.0f}% | VolMult {vm} | "
              f"Risk {rp*100:.1f}% | Hold {mh}bars | Cooldown {cd}bars")
        print(f"     {'Year':<6} {'Sharpe':>8} {'Return':>10} {'Trades':>8}")
        for yr, shp, ret, n in c['yearly_stats']:
            flag = "✅" if shp >= 0 else "❌"
            print(f"     {yr:<6} {shp:>8.2f} {ret:>+9.1f}% {n:>8}  {flag}")

    best = best_candidates[0]
    ef, es, et, sa, tp, adx, tb, vm, rp, mh, cd = best['params']
    print(f"\n{'='*100}")
    print("BEST CONFIGURATION:")
    print(f"  ema_fast={ef}, ema_slow={es}, ema_trend={et}")
    print(f"  stop_atr={sa}, tp_rr={tp}, adx_threshold={adx}")
    print(f"  trend_buffer={tb}, vol_threshold={vm}")
    print(f"  risk_per_trade={rp}, max_hold_bars={mh}, cooldown={cd}")
    print(f"{'='*100}")
else:
    print("No configs found with all-positive Sharpe.")
