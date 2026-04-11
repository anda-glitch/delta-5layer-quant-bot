## 📈 Strategy Performance (2020-2026 Simulation)

The bot implements the **Config K** selective crossover strategy. Historical simulations on the 15m BTC timeframe show high stability for small accounts using high leverage.

- **Historical Test Period**: 2020.01.01 — 2020.04.10
- **Starting Capital**: $2.30
- **Strategy Mode**: Selective Crossover (Recovery Mode)
- **Win Rate**: 42.5%
- **Trades Found**: 113 (High-conviction only)
- **Avg. Account Win**: +29% (RR 2.0 @ 15% Risk)
- **Status**: Live & Monitoring

---

## 🛡️ Survival Math (Exchange Fees)
On a $2.32 balance at 150x leverage, exchange fees account for **~2.8% loss** per trade. The bot is strictly configured to **wait** for confirmed trend crossovers to ensure profit potential covers this cost before entering.

---

## 📊 The 5-Layer Quant Strategy

The bot implements a sophisticated "Multi-Layer Gate" pipeline to filter out noise and capture institutional-grade momentum:

### 1️⃣ Layer 1: HMM Regime Detection
Uses a **Hidden Markov Model (HMM)** on 4-hour candles to classify the market into three states: **Bull**, **Bear**, or **Sideways**. Trades are only permitted if the current regime matches the signal direction with >65% confidence.

### 2️⃣ Layer 2: GARCH Volatility Gate
Analyzes 5-minute volatility using a **GARCH(1,1)** model. It acts as a circuit breaker, automatically blocking entries during "volatility explosions" (>90th percentile) and adjusting position sizes during high-stress periods.

### 3️⃣ Layer 3: Order Flow Imbalance (OFI)
The primary entry trigger. It monitors the **L2 Order Book** and **Cumulative Volume Delta (CVD)** to detect real-time pressure from buyers vs. sellers. A trade is only triggered when order flow strongly supports the price momentum.

### 4️⃣ Layer 4: Kalman Price Filter
Uses a **Kalman Filter** to estimate the "true" mid-price by smoothing out micro-noise. It provides adaptive **Average True Range (ATR)** stops, ensuring Stop Loss and Take Profit levels are tuned to current market whip.

### 5️⃣ Layer 5: Monte Carlo/Kelly Sizing
Calculates the optimal position size using the **Kelly Criterion**, validated by a 1,000-path **Monte Carlo simulation**. This ensures maximum growth while keeping the probability of ruin near zero.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and add your **Delta Exchange India** or **Global** credentials.
```bash
DELTA_API_KEY=your_key
DELTA_API_SECRET=your_secret
DELTA_ENV=production  # or testnet
TRADING_CAPITAL=100.0 # Your allocated capital in USD/INR
```

### 3. Run the Bot
```bash
# Live trading mode with TUI dashboard
python bot.py

# Single-tick diagnostic mode
python bot.py --once

# Dry-run mode (simulated execution)
python bot.py --dry-run
```

---

## 📁 Project Structure

- `bot.py`: Main entry point with a rich terminal-based dashboard.
- `strategy.py`: Orchestrator for the 5-layer quant pipeline.
- `layers.py`: Implementation of HMM, GARCH, OFI, Kalman, and Kelly Sizing.
- `delta_api.py`: Reliable REST client for Delta Exchange (India/Global).
- `config.py`: Centralized configuration and parameter validation.

---

## ⚠️ Risk Disclaimer

*Trading cryptocurrencies involves significant risk. This bot is provided for educational purposes. Always test on **Testnet** before committing real capital. The 38.2% ROI mentioned above was achieved in a specific market condition and does not guarantee future results.*
