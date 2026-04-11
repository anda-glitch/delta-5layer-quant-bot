# Trading Bot Profitability Upgrade TODO (V8.0 Full Reset)

## Approved Plan Summary
Full rewrite to a simpler, robust, regime-aware strategy focused on positive Sharpe in backtest.

## Step-by-Step Implementation

### 1. Rewrite Backtest Core [In Progress]
- Replace current V7 logic with:
  - EMA fast/slow trend filter + slope confirmation
  - ADX trend gate
  - ATR-based stop/target
  - strict cooldown and max-hold controls
- File: backtest.py

### 2. Add Strict Risk & Execution Controls [ ]
- fixed fractional risk per trade
- hard max holding bars
- cooldown after losses
- avoid overtrading/churn
- File: backtest.py

### 3. Parameter Sweep Iterations [ ]
- run repeated backtests and tune:
  - EMA fast/slow
  - ADX threshold
  - stop ATR / TP RR
  - cooldown / hold bars
- Goal: Sharpe > 0
- File: backtest.py

### 4. Port Profitable Logic to Live Strategy [ ]
- mirror profitable backtest logic in `strategy.py`
- remove noisy unstable branches
- File: strategy.py

### 5. Sync Config [ ]
- expose cleaned parameters in `config.py`
- remove stale thresholds if unused
- File: config.py

### 6. Validate [ ]
- backtest final:
  - `python backtest.py`
- optional runtime sanity:
  - `python bot.py`
- ensure reproducible positive Sharpe and acceptable DD

**Progress: Step 1 in progress**
