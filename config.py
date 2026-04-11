"""
Configuration loader for Delta Exchange Trading Bot.
Reads from .env file and validates all required settings.
Supports the 5-layer quant strategy from btc_quant_strategy.pdf.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Trading bot configuration."""

    # API
    api_key: str
    api_secret: str
    base_url: str

    # Trading
    symbol: str
    product_id: int
    candle_resolution: str       # Transition to 1h in v3
    macro_resolution: str        # v3 Macro ratio (48h)
    leverage: int
    trading_capital: float  # Portfolio value in INR/USD

    # Strategy — Legacy momentum (kept for backward compat)
    momentum_threshold: float
    position_size_pct: float
    take_profit_pct: float
    stop_loss_pct: float

    # Strategy — Quant layers V7.0 Profitable
    portfolio_value: float       # Same as trading_capital (alias)
    win_rate: float              # Kelly criterion calibrated win rate
    reward_risk: float           # Reward:Risk ratio
    max_risk_pct: float          # Hard cap on per-trade risk (1% in v2)
    target_vol: float            # Daily vol target for sizing (1.5% in v2)
    composite_threshold: float   # V7.0: 0.45 (loosen from 0.65)
    ofi_threshold: float         # default L3 threshold (0.30)
    ofi_threshold_bear: float    # v3.5 strict L3 threshold (0.50)
    hmm_confidence_min: float    # V7.0: 0.60 (loosen from 0.80)
    kelly_fraction: float        # NEW: fraction of Kelly to bet (0.25)
    vol_explosion_pct: float     # NEW: vol percentile to block trade (0.92)
    adx_threshold: float         # V7.0: 10.0 (loosen from 12)
    fixed_rr: float              # V7.0: Fixed 2.5 reward:risk
    ema_trend_period: int        # V7.0: EMA200 trend filter
    ou_z_threshold: float        # V7.0: 1.5 for sideways MR (loosen from 2.0)
    rsi_period: int              # v3.2: RSI lookback (14)
    rsi_overbought: float        # v3.2: Mirror short trigger (70.0)
    rsi_oversold: float          # v3.2: Mirror long trigger (30.0)
    mfi_overbought: float        # v3.3: Mirror short trigger (70.0)
    mfi_oversold: float          # v3.3: Mirror long trigger (30.0)
    pullback_entry: bool         # NEW: Support pullback entries in strong trends

    # Risk
    max_positions: int
    max_daily_trades: int
    trade_cooldown: int
    daily_loss_limit: float      # Halt if daily PnL < -X%
    consec_loss_halt: int
    consec_loss_cooldown: int
    liq_distance_guard: float

    # Logging
    log_level: str


def load_config() -> Config:
    """Load and validate configuration from environment variables."""

    api_key = os.getenv("DELTA_API_KEY", "")
    api_secret = os.getenv("DELTA_API_SECRET", "")
    env = os.getenv("DELTA_ENV", "testnet").lower()

    if not api_key or api_key == "your_api_key_here":
        print("⚠️  DELTA_API_KEY not set. Copy .env.example to .env and fill in your credentials.")
        print("   The bot will run in DRY-RUN mode (no real orders).")
        api_key = ""
        api_secret = ""

    # Base URLs (Delta Exchange India is the primary API)
    if env == "production":
        base_url = "https://api.india.delta.exchange"
    elif env == "global":
        base_url = "https://api.delta.exchange"
    else:
        base_url = "https://cdn-ind.testnet.deltaex.org"

    trading_capital = float(os.getenv("TRADING_CAPITAL", "100000"))  # Default 100k INR

    return Config(
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        symbol=os.getenv("SYMBOL", "BTCUSD"),
        product_id=int(os.getenv("PRODUCT_ID", "27")),
        candle_resolution=os.getenv("CANDLE_RESOLUTION", "5m"),
        macro_resolution=os.getenv("MACRO_RESOLUTION", "48h"),
        leverage=int(os.getenv("LEVERAGE", "10")),
        trading_capital=trading_capital,
        # Legacy momentum
        momentum_threshold=float(os.getenv("MOMENTUM_THRESHOLD", "0.001")),
        position_size_pct=float(os.getenv("POSITION_SIZE_PCT", "1.0")),
        take_profit_pct=float(os.getenv("TAKE_PROFIT_PCT", "0.005")),
        stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "0.003")),
        # Quant layers (v3.0 defaults)
        portfolio_value=trading_capital,
        win_rate=float(os.getenv("WIN_RATE", "0.47")),
        reward_risk=float(os.getenv("REWARD_RISK", "1.85")),
        max_risk_pct=float(os.getenv("MAX_RISK_PCT", "0.010")),
        target_vol=float(os.getenv("TARGET_VOL", "0.015")),
        composite_threshold=float(os.getenv("COMPOSITE_THRESHOLD", "0.45")),
        fixed_rr=float(os.getenv("FIXED_RR", "2.5")),
        ema_trend_period=int(os.getenv("EMA_TREND_PERIOD", "200")),
        ofi_threshold=float(os.getenv("OFI_THRESHOLD", "0.30")),
        ofi_threshold_bear=float(os.getenv("OFI_THRESHOLD_BEAR", "0.50")),
        hmm_confidence_min=float(os.getenv("HMM_CONFIDENCE_MIN", "0.60")),
        kelly_fraction=float(os.getenv("KELLY_FRACTION", "0.25")),
        vol_explosion_pct=float(os.getenv("VOL_EXPLOSION_PCT", "0.95")),
        adx_threshold=float(os.getenv("ADX_THRESHOLD", "10.0")),
        ou_z_threshold=float(os.getenv("OU_Z_THRESHOLD", "1.5")),
        rsi_period=int(os.getenv("RSI_PERIOD", "14")),
        rsi_overbought=float(os.getenv("RSI_OVERBOUGHT", "70.0")),
        rsi_oversold=float(os.getenv("RSI_OVERSOLD", "30.0")),
        mfi_overbought=float(os.getenv("MFI_OVERBOUGHT", "70.0")),
        mfi_oversold=float(os.getenv("MFI_OVERSOLD", "30.0")),
        daily_loss_limit=float(os.getenv("DAILY_LOSS_LIMIT", "0.05")),
        # Risk (v2.0 defaults)
        max_positions=int(os.getenv("MAX_POSITIONS", "1")),
        max_daily_trades=int(os.getenv("MAX_DAILY_TRADES", "8")),
        trade_cooldown=int(os.getenv("TRADE_COOLDOWN", "300")),
        consec_loss_halt=int(os.getenv("CONSEC_LOSS_HALT", "3")),
        consec_loss_cooldown=int(os.getenv("CONSEC_LOSS_COOLDOWN", "14400")),
        liq_distance_guard=float(os.getenv("LIQ_DISTANCE_GUARD", "0.15")),
        pullback_entry=os.getenv("PULLBACK_ENTRY", "false").lower() == "true",
        # Logging
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
