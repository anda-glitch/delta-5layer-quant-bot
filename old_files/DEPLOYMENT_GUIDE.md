# 🚀 Deployment Guide - Intraday Trading Bot

## Quick Start (5 minutes)

### 1. Configure API Keys
```bash
cp .env.intraday .env
nano .env  # Add your Delta Exchange API credentials
```

### 2. Test Configuration
```bash
source .venv/bin/activate
python3 quick_intraday_test.py
```

Expected output: Sharpe 2.3+ on recent data

### 3. Deploy
```bash
python3 bot_intraday.py
```

---

## Configuration Details

### API Settings (.env)
```bash
DELTA_API_KEY=your_key_here
DELTA_API_SECRET=your_secret_here
DELTA_ENV=testnet  # Start with testnet!
```

### Strategy Parameters (Already Optimized)
```python
ema_fast = 8           # Ultra-fast EMA
ema_slow = 34          # Short-term trend
base_alloc = 0.30      # 30% base BTC
signal_alloc = 0.70    # 70% signal trades
stop_atr = 2.0         # Tight stops
tp_rr = 2.0            # 2:1 reward/risk
risk_per_trade = 0.015 # 1.5% per trade
```

---

## Pre-Deployment Checklist

- [ ] API keys configured in .env
- [ ] DELTA_ENV set to "testnet"
- [ ] Quick test passes (Sharpe 2.3+)
- [ ] Sufficient capital (min $10k recommended)
- [ ] Rate limits understood (15m polling)
- [ ] Monitoring plan in place

---

## Monitoring

### Dashboard Metrics
- **Price**: Current BTC price
- **Regime**: Bullish/Bearish/Neutral
- **EMAs**: Fast(8) vs Slow(34)
- **ADX**: Trend strength (need 20+)
- **API Status**: Connection health
- **Hold Bars**: Current position duration

### Log Files
- `bot_intraday.log` - All events
- Check for errors every hour

### Key Alerts
- API disconnection
- Max hold time reached
- Drawdown approaching 20%
- Consecutive losses (3+)

---

## Risk Management

### Position Limits
- Max 1 position at a time
- Max 8 trades per day
- 1.5% risk per trade
- 20% drawdown cap

### Stop Loss
- 2 ATR from entry
- No manual override
- Automatic execution

### Take Profit
- 2:1 reward/risk ratio
- Automatic execution
- No trailing stops

---

## Troubleshooting

### Bot Not Trading
1. Check ADX >= 20
2. Verify regime is bullish
3. Check cooldown status
4. Verify API connection

### High Drawdown
1. Reduce risk_per_trade to 0.01
2. Increase stop_atr to 2.5
3. Consider pausing bot

### API Errors
1. Check rate limits
2. Verify credentials
3. Check Delta Exchange status
4. Switch to backup endpoint

---

## Performance Expectations

### Realistic Targets (Live Trading)
- Monthly Return: 5-10%
- Sharpe Ratio: 1.5-2.0 (lower than backtest)
- Win Rate: 35-40%
- Trades/Month: 15-25
- Max Drawdown: 15-25%

### Why Lower Than Backtest?
- Slippage on market orders
- Occasional API delays
- Market regime changes
- Execution timing differences

---

## Scaling Strategy

### Phase 1: Paper Trading (2-4 weeks)
- Run on testnet
- Monitor all metrics
- Validate execution quality
- Measure slippage

### Phase 2: Small Capital (1-2 months)
- Start with $1k-5k
- Risk 1% per trade (not 1.5%)
- Monitor closely
- Adjust if needed

### Phase 3: Full Capital (After validation)
- Scale to target capital
- Increase to 1.5% risk
- Continue monitoring
- Regular reviews

---

## Maintenance

### Daily
- Check dashboard
- Review log file
- Verify API connection

### Weekly
- Analyze trade performance
- Check win rate vs target
- Review drawdown
- Adjust if needed

### Monthly
- Full performance review
- Compare to backtest
- Update parameters if needed
- Rerun validation

---

## Emergency Procedures

### Stop Trading Immediately If:
- Drawdown exceeds 25%
- 5+ consecutive losses
- API repeatedly fails
- Unexpected behavior

### How to Stop
```bash
# Press Ctrl+C in terminal
# Or kill process:
ps aux | grep bot_intraday
kill <PID>
```

### Close All Positions
```python
# In Python console:
from delta_api import DeltaExchangeAPI
from config import load_config
config = load_config()
api = DeltaExchangeAPI(config.base_url, config.api_key, config.api_secret)
api.close_position(config.product_id)
```

---

## Support

### Issues
- Check logs first
- Review this guide
- Test on recent data
- Report bugs with logs

### Updates
- Monitor walk-forward results
- Adjust parameters quarterly
- Revalidate after major market changes

---

## Final Notes

**This bot is optimized for bull markets.** Performance may degrade in:
- Bear markets (consider pausing)
- High volatility periods (reduce risk)
- Low liquidity times (widen stops)

**Start small, scale gradually, monitor constantly.**

Good luck! 🚀
