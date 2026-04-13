"""
RSI Divergence + CVD Combo Backtest
=====================================
Signals:
1. RSI Divergence — Price makes new extreme but RSI does not confirm (exhaustion).
   - Bullish: Price lower-low + RSI higher-low → long
   - Bearish: Price higher-high + RSI lower-high → short
2. CVD Confirmation — Volume delta must agree with the divergence direction.
3. Trend Filter — EMA 50 or ADX for context.

Risk: ATR-normalized sizing, breakeven stop, maker fees, max 4/day.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class Trade:
    entry_time: object; exit_time: object; entry_price: float; exit_price: float
    side: str; qty: int; pnl: float; pnl_pct: float; hold_bars: int
    exit_reason: str; breakeven_triggered: bool; trigger: str


class RSIDivergenceBacktest:
    def __init__(self, capital=100.0):
        self.initial_capital = capital
        self.leverage = 150
        self.contract_value = 0.001

        # RSI
        self.rsi_period = 14
        self.rsi_ob = 70.0          # Overbought
        self.rsi_os = 30.0          # Oversold
        self.div_lookback = 10      # Bars to look back for divergence pivots

        # CVD (optional confirmation)
        self.use_cvd = True
        self.cvd_lookback = 20
        self.cvd_confirm_thresh = 0.0  # CVD must be positive for bull div (0 = any positive)

        # Trend
        self.ema_trend = 50
        self.adx_min = 0.0          # 0 = no ADX filter (divergence works in ranging too)
        self.require_trend_align = False  # If true, only trade WITH trend

        # Risk
        self.stop_atr_mult = 1.5
        self.tp_rr = 4.0
        self.risk_per_trade = 0.01
        self.max_hold = 168
        self.max_daily_trades = 4
        self.min_bars_between = 3
        self.cooldown_mins = 15
        self.fee_rate = 0.0002  # Maker

    def _compute(self, df):
        df = df.copy()

        # RSI
        delta = df['close'].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(span=self.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(span=self.rsi_period, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))

        # Price pivot lows/highs (simple: local min/max in lookback window)
        df['price_low'] = df['low'].rolling(self.div_lookback, center=False).min()
        df['price_high'] = df['high'].rolling(self.div_lookback, center=False).max()
        df['rsi_low'] = df['rsi'].rolling(self.div_lookback, center=False).min()
        df['rsi_high'] = df['rsi'].rolling(self.div_lookback, center=False).max()

        # Previous pivot values (shifted)
        df['prev_price_low'] = df['price_low'].shift(self.div_lookback)
        df['prev_price_high'] = df['price_high'].shift(self.div_lookback)
        df['prev_rsi_low'] = df['rsi_low'].shift(self.div_lookback)
        df['prev_rsi_high'] = df['rsi_high'].shift(self.div_lookback)

        # CVD
        body = df['close'] - df['open']
        body_ratio = body / (df['high'] - df['low'] + 1e-10)
        df['vol_delta'] = body_ratio * df['volume']
        df['cvd'] = df['vol_delta'].rolling(self.cvd_lookback).sum()

        # Trend
        df['ema'] = df['close'].ewm(span=self.ema_trend, adjust=False).mean()

        # ATR
        hl = df['high'] - df['low']
        hc = np.abs(df['high'] - df['close'].shift())
        lc = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()

        # ADX
        plus_dm = df['high'].diff().clip(lower=0)
        minus_dm = (-df['low'].diff()).clip(lower=0)
        atr14 = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / (atr14 + 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).mean() / (atr14 + 1e-10))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()

        return df.dropna()

    def _check_divergence(self, row) -> Tuple[Optional[str], Optional[str]]:
        """Check for RSI divergence signal."""
        price = row['close']

        # ADX filter
        if self.adx_min > 0 and row['adx'] < self.adx_min:
            return None, None

        # ── Bullish Divergence ──
        # Price made a LOWER low, but RSI made a HIGHER low (momentum improving)
        bull_div = (
            row['price_low'] < row['prev_price_low'] and  # Price: lower low
            row['rsi_low'] > row['prev_rsi_low'] and      # RSI: higher low (divergence!)
            row['rsi'] < self.rsi_os + 15                  # RSI near oversold zone
        )

        if bull_div:
            # CVD confirmation: buying pressure emerging
            if self.use_cvd and row['cvd'] < self.cvd_confirm_thresh:
                pass  # CVD doesn't confirm
            else:
                # Trend alignment check
                if self.require_trend_align and price < row['ema']:
                    return 'long', 'RSI_DIV_BULL_COUNTER'  # Counter-trend (riskier)
                return 'long', 'RSI_DIV_BULL'

        # ── Bearish Divergence ──
        # Price made a HIGHER high, but RSI made a LOWER high (momentum fading)
        bear_div = (
            row['price_high'] > row['prev_price_high'] and  # Price: higher high
            row['rsi_high'] < row['prev_rsi_high'] and      # RSI: lower high (divergence!)
            row['rsi'] > self.rsi_ob - 15                    # RSI near overbought zone
        )

        if bear_div:
            if self.use_cvd and row['cvd'] > -self.cvd_confirm_thresh:
                pass
            else:
                if self.require_trend_align and price > row['ema']:
                    return 'short', 'RSI_DIV_BEAR_COUNTER'
                return 'short', 'RSI_DIV_BEAR'

        return None, None

    def _size(self, capital, stop_dist):
        if stop_dist < 1e-6: return 0
        return max(1, int((capital * self.risk_per_trade) / (stop_dist * self.contract_value)))

    def run(self, df):
        df = self._compute(df)
        capital = self.initial_capital; trades = []; equity = [capital]
        pos = None; last_close = None; last_bar = -999; daily = 0; cur_day = None

        for i in tqdm(range(1, len(df)), desc="RSI Div", leave=False):
            row = df.iloc[i]; now = row.get('time', df.index[i]); price = row['close']
            day = str(now)[:10]
            if day != cur_day: cur_day = day; daily = 0

            # EXIT
            if pos:
                pos['hb'] += 1; exit_px = None; reason = ""
                if pos['side'] == 'long':
                    if not pos['be'] and (price - pos['ep']) >= pos['rd']: pos['sl'] = pos['ep']; pos['be'] = True
                    if row['low'] <= pos['sl']: exit_px = pos['sl']; reason = "SL" if not pos['be'] else "BE"
                    elif row['high'] >= pos['tp']: exit_px = pos['tp']; reason = "TP"
                    elif pos['hb'] >= self.max_hold: exit_px = price; reason = "TIME"
                else:
                    if not pos['be'] and (pos['ep'] - price) >= pos['rd']: pos['sl'] = pos['ep']; pos['be'] = True
                    if row['high'] >= pos['sl']: exit_px = pos['sl']; reason = "SL" if not pos['be'] else "BE"
                    elif row['low'] <= pos['tp']: exit_px = pos['tp']; reason = "TP"
                    elif pos['hb'] >= self.max_hold: exit_px = price; reason = "TIME"
                if exit_px:
                    raw = (exit_px - pos['ep']) if pos['side'] == 'long' else (pos['ep'] - exit_px)
                    fee = (pos['ep'] * self.fee_rate * pos['q'] * self.contract_value) + \
                          (exit_px * self.fee_rate * pos['q'] * self.contract_value)
                    net = (raw * pos['q'] * self.contract_value) - fee
                    capital += net
                    trades.append(Trade(pos['t'], now, pos['ep'], exit_px, pos['side'], pos['q'],
                                        net, (net / max(capital, 0.01)) * 100, pos['hb'], reason, pos['be'], pos['trig']))
                    pos = None; last_close = now
                    if capital <= 0.10: break
                equity.append(capital); continue

            # COOLDOWN
            if last_close:
                try:
                    d = now - last_close; e = d.total_seconds() / 60 if hasattr(d, 'total_seconds') else float(d) / 60e9
                    if e < self.cooldown_mins: equity.append(capital); continue
                except: pass
            if daily >= self.max_daily_trades or (i - last_bar) < self.min_bars_between:
                equity.append(capital); continue

            # ENTRY
            side, trig = self._check_divergence(row)
            if side:
                atr = row['atr']
                if atr <= 0: equity.append(capital); continue
                sd = atr * self.stop_atr_mult
                sl = price - sd if side == 'long' else price + sd
                tp = price + (sd * self.tp_rr) if side == 'long' else price - (sd * self.tp_rr)
                q = self._size(capital, sd)
                if q > 0:
                    pos = {'side': side, 't': now, 'ep': price, 'sl': sl, 'tp': tp, 'q': q,
                           'hb': 0, 'rd': sd, 'be': False, 'trig': trig}
                    daily += 1; last_bar = i
            equity.append(capital)

        return trades, capital, equity


def report(trades, cap, init, equity):
    rdf = pd.DataFrame(trades); n = len(rdf)
    if n == 0: print("  No trades."); return
    wins = rdf[rdf['pnl'] > 0]; losses = rdf[rdf['pnl'] <= 0]
    wr = len(wins) / n * 100; ev = rdf['pnl'].mean()
    rets = rdf['pnl'] / init
    sharpe = (rets.mean() / rets.std()) * np.sqrt(n) if rets.std() > 0 else 0
    neg = rets[rets < 0]
    sortino = (rets.mean() / neg.std()) * np.sqrt(n) if len(neg) > 0 and neg.std() > 0 else 0
    eq = pd.Series(equity); dd = ((eq - eq.cummax()) / eq.cummax()).min() * 100
    avg_w = wins['pnl'].mean() if len(wins) else 0
    avg_l = abs(losses['pnl'].mean()) if len(losses) else 1
    pf = wins['pnl'].sum() / abs(losses['pnl'].sum()) if len(losses) and losses['pnl'].sum() != 0 else 0
    r = avg_w / avg_l if avg_l > 0 else 0
    kelly = (wr / 100 * r - (1 - wr / 100)) / r if r > 0 else 0
    be = rdf['breakeven_triggered'].sum()
    trigs = rdf['trigger'].value_counts(); exits = rdf['exit_reason'].value_counts()
    print(f"  Trades: {n} | WR: {wr:.1f}% | EV: ${ev:.4f} {'✅' if ev > 0 else '❌'}")
    print(f"  Sharpe: {sharpe:.2f} | Sortino: {sortino:.2f} | MaxDD: {dd:.1f}%")
    print(f"  PF: {pf:.2f} | Kelly: {kelly * 100:.1f}% | BE Saves: {be}/{n}")
    print(f"  Signals: {dict(trigs)}")
    print(f"  Exits:   {dict(exits)}")
    print(f"  ${init:.2f} → ${cap:.2f} (ROI: {((cap - init) / init) * 100:+.1f}%)")


if __name__ == "__main__":
    print("Loading data...")
    df_raw = pd.read_parquet("data/btc_5m_2020_2026.parquet")
    df_raw.index = pd.to_datetime(df_raw['time'], unit='s')

    for tf, rule in [('15m', '15min'), ('1H', '1h'), ('4H', '4h')]:
        df = df_raw.resample(rule).agg({
            'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
        }).dropna()
        df['time'] = df.index

        configs = [
            # (stop, rr, rsi_p, div_lb, use_cvd, adx, trend_align, label)
            (1.5, 3.0, 14, 10, False, 0,  False, 'RSI Div Pure'),
            (1.5, 3.0, 14, 10, True,  0,  False, 'RSI Div + CVD'),
            (1.5, 3.5, 14, 10, False, 0,  False, 'RSI Div 3.5RR'),
            (1.5, 3.5, 14, 10, True,  0,  False, 'RSI Div+CVD 3.5RR'),
            (1.0, 3.0, 14, 10, False, 0,  False, 'RSI Div TightSL'),
            (1.0, 3.0, 14, 10, True,  0,  False, 'RSI Div+CVD TightSL'),
            (1.5, 3.0, 14,  5, False, 0,  False, 'RSI Div ShortLB'),
            (1.5, 3.0, 14, 15, False, 0,  False, 'RSI Div LongLB'),
            (1.5, 3.0, 14, 10, False, 25, False, 'RSI Div ADX25'),
            (1.5, 3.0, 14, 10, True,  25, False, 'RSI Div+CVD ADX25'),
            (1.5, 4.0, 14, 10, True,  0,  False, 'RSI Div+CVD 4RR'),
            (2.0, 3.0, 14, 10, True,  0,  False, 'RSI Div+CVD WideSL'),
        ]

        results = []
        for sa, rr, rsi_p, dlb, ucvd, adx, ta, label in configs:
            bt = RSIDivergenceBacktest(capital=100.0)
            bt.stop_atr_mult = sa; bt.tp_rr = rr; bt.rsi_period = rsi_p
            bt.div_lookback = dlb; bt.use_cvd = ucvd; bt.adx_min = adx
            bt.require_trend_align = ta
            trades, cap, eq = bt.run(df)
            if len(trades) < 5: continue
            rdf = pd.DataFrame(trades)
            ev = rdf['pnl'].mean(); wr = (rdf['pnl'] > 0).mean() * 100
            w = rdf[rdf['pnl'] > 0]; l = rdf[rdf['pnl'] <= 0]
            pf = w['pnl'].sum() / abs(l['pnl'].sum()) if len(l) and l['pnl'].sum() != 0 else 0
            roi = ((cap - 10) / 10) * 100
            results.append((ev, label, len(rdf), wr, pf, roi, cap, sa, rr, rsi_p, dlb, ucvd, adx, ta))

        results.sort(key=lambda x: x[0], reverse=True)
        print(f'\n{"=" * 95}')
        print(f'  {tf} — RSI DIVERGENCE ($10, Maker 0.02%, Max 4/day, BE Stop)')
        print(f'{"=" * 95}')
        for ev, label, n, wr, pf, roi, cap, *_ in results:
            m = ' ★ +EV!' if ev > 0 else ''
            print(f'  {label:<25s} {n:5d}tr WR={wr:5.1f}% EV=${ev:>+.4f} PF={pf:.2f} ROI={roi:>+.1f}% ${cap:.2f}{m}')

        # Full report on best
        if results and results[0][0] > 0:
            best = results[0]
            print(f'\n  🏆 WINNER: {best[1]}')
            bt = RSIDivergenceBacktest(capital=100.0)
            bt.stop_atr_mult=best[7]; bt.tp_rr=best[8]; bt.rsi_period=best[9]
            bt.div_lookback=best[10]; bt.use_cvd=best[11]; bt.adx_min=best[12]
            bt.require_trend_align=best[13]
            trades, cap, eq = bt.run(df)
            report(trades, cap, 10.0, eq)

    print("\nDone.")
