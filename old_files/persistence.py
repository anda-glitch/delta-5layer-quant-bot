import sqlite3
import logging
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

logger = logging.getLogger("delta_bot.persistence")

class BotDatabase:
    """
    V6 SQLite Persistence Layer.
    Stores trades, equity curve, and regime performance.
    """
    
    def __init__(self, db_path: str = "bot_data.db"):
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self):
        """Initialize database schema."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Trades table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    symbol TEXT,
                    side TEXT,
                    entry_price REAL,
                    exit_price REAL,
                    size REAL,
                    pnl_pct REAL,
                    regime TEXT,
                    exit_reason TEXT
                )
            """)
            
            # Equity table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS equity_history (
                    timestamp TEXT PRIMARY KEY,
                    equity REAL
                )
            """)
            
            conn.commit()
            conn.close()
            logger.info(f"Database initialized at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")

    def save_trade(self, trade_data: Dict[str, Any]):
        """Save a completed trade to the database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO trades (
                    timestamp, symbol, side, entry_price, exit_price, size, pnl_pct, regime, exit_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_data.get("timestamp", datetime.now(timezone.utc).isoformat()),
                trade_data.get("symbol"),
                trade_data.get("side"),
                trade_data.get("entry_price"),
                trade_data.get("exit_price"),
                trade_data.get("size"),
                trade_data.get("pnl_pct"),
                trade_data.get("regime"),
                trade_data.get("exit_reason")
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to save trade: {e}")

    def save_equity(self, equity: float):
        """Log the current portfolio equity."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            timestamp = datetime.now(timezone.utc).isoformat()
            
            cursor.execute("INSERT OR REPLACE INTO equity_history (timestamp, equity) VALUES (?, ?)", 
                           (timestamp, equity))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to save equity: {e}")

    def get_recent_trades(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Fetch the most recent trades."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            conn.close()
            
            return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to fetch trades: {e}")
            return []
