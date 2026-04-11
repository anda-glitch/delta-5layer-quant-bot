# 🤖 Delta Exchange Trading Bot (v1.0 - RSI Divergence + CVD)

A high-probability, mean-reversion trading bot for BTCUSD optimized for Delta Exchange. This version (v1.0) replaces the previous HMM/EMA systems with a high-conviction **RSI Divergence + Cumulative Volume Delta (CVD)** strategy on the 1-hour timeframe.

## 📈 Strategy Statistics (2020-2026 Simulation)

The current strategy was identified after an exhaustive grid search to find a positive-EV configuration that survives maker fees and high leverage.

| Metric | Performance (1H Timeframe) |
|:--- |:--- |
| **Expected Value (EV)** | **+$0.191 per trade** |
| **Win Rate** | 41.7% |
| **Profit Factor** | 1.83 |
| **Sharpe Ratio** | 3.26 |
| **ROI (Simulated)** | +574.7% |
| **Max Drawdown** | -15.4% |

---

## 🎯 The Strategy: "The Mean Reversion Sniper"

The bot focuses on the **exhaustion of momentum** followed by volume confirmation.

### 1. Divergence Detection
The bot identifies **Bullish/Bearish RSI Divergences** within the last 10 hours.
*   **Bullish**: Price makes a Lower Low + RSI makes a Higher Low (under 45).
*   **Bearish**: Price makes a Higher High + RSI makes a Lower High (over 55).

### 2. CVD Confirmation
To avoid "catching falling knives," the bot requires the **Cumulative Volume Delta** to confirm the move. A Long trade is only taken if actual aggressive buying volume is entering the market at the divergence point.

### 3. Institutional Risk Management
*   **ATR-Normalized Sizing**: Automatically adjusts position size based on market volatility to keep risk at exactly 1.0% per trade.
*   **The "Free Ride" (BE Stop)**: Once a trade hits 1R profit, the Stop Loss is automatically moved to Break-Even (entry price).
*   **4.0 Reward/Risk**: Every winning trade pays out 4x the risk, ensuring a strong mathematical edge even with sub-50% win rates.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and add your **Delta Exchange** credentials.
```bash
SYMBOL=BTCUSD
CANDLE_RESOLUTION=1h
STOP_ATR=1.5
REWARD_RISK=4.0
RISK_PER_TRADE=0.01  # 1% Account Risk
MAX_DAILY_TRADES=4
```

### 3. Run the Bot
```bash
# Main trading loop with TUI Dashboard
python bot_intraday.py
```

---

## 📁 Repository Structure

- `bot_intraday.py`: Main entry point with a unified Rich TUI dashboard.
- `strategy_intraday.py`: Core RSI Div + CVD logic engine.
- `delta_api.py`: Updated REST client supporting post-only limit orders.
- `backtest_rsi_div.py`: High-fidelity backtest engine for the RSI strategy.
- `old_files/`: Legacy codebase and older strategy versions for reference.

---

## ⚠️ Risk Disclaimer

*Trading cryptocurrencies involves significant risk. This bot is provided for educational purposes. The +574% ROI was achieved in backtesting and does not guarantee future results. Always run on Testnet before committing real capital.*
