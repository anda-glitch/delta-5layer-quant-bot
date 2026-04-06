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
    candle_resolution: str  # "5m" for 5m candles
    leverage: int
    trading_capital: float  # Portfolio value in INR/USD

    # Strategy — Legacy momentum (kept for backward compat)
    momentum_threshold: float
    position_size_pct: float
    take_profit_pct: float
    stop_loss_pct: float

    # Strategy — Quant layers
    portfolio_value: float       # Same as trading_capital (alias)
    win_rate: float              # Kelly criterion calibrated win rate
    reward_risk: float           # Reward:Risk ratio
    max_risk_pct: float          # Hard cap on per-trade risk (2%)
    target_vol: float            # Daily vol target for sizing (2%)
    composite_threshold: float   # Min |S| to trigger trade (0.50)
    ofi_threshold: float         # OFI entry threshold (0.30)
    hmm_confidence_min: float    # Min HMM posterior prob (0.65)

    # Risk
    max_positions: int
    max_daily_trades: int
    trade_cooldown: int
    daily_loss_limit: float      # Halt if daily PnL < -X% (6%)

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

    trading_capital = float(os.getenv("TRADING_CAPITAL", "100"))

    return Config(
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        symbol=os.getenv("SYMBOL", "BTCUSD"),
        product_id=int(os.getenv("PRODUCT_ID", "27")),
        candle_resolution=os.getenv("CANDLE_RESOLUTION", "5m"),
        leverage=int(os.getenv("LEVERAGE", "10")),
        trading_capital=trading_capital,
        # Legacy momentum
        momentum_threshold=float(os.getenv("MOMENTUM_THRESHOLD", "0.001")),
        position_size_pct=float(os.getenv("POSITION_SIZE_PCT", "1.0")),
        take_profit_pct=float(os.getenv("TAKE_PROFIT_PCT", "0.005")),
        stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "0.003")),
        # Quant layers
        portfolio_value=trading_capital,
        win_rate=float(os.getenv("WIN_RATE", "0.55")),
        reward_risk=float(os.getenv("REWARD_RISK", "2.5")),
        max_risk_pct=float(os.getenv("MAX_RISK_PCT", "0.02")),
        target_vol=float(os.getenv("TARGET_VOL", "0.02")),
        composite_threshold=float(os.getenv("COMPOSITE_THRESHOLD", "0.50")),
        ofi_threshold=float(os.getenv("OFI_THRESHOLD", "0.30")),
        hmm_confidence_min=float(os.getenv("HMM_CONFIDENCE_MIN", "0.65")),
        # Risk
        max_positions=int(os.getenv("MAX_POSITIONS", "1")),
        max_daily_trades=int(os.getenv("MAX_DAILY_TRADES", "50")),
        trade_cooldown=int(os.getenv("TRADE_COOLDOWN", "60")),
        daily_loss_limit=float(os.getenv("DAILY_LOSS_LIMIT", "0.06")),
        # Logging
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
