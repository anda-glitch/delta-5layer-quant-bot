"""
BTC Quantitative Trading Bot — Dashboard V8.0
Live monitoring for the "Simplified Trend" architecture.
"""

import os
import time
import logging
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List

from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.live import Live
from rich.text import Text

from config import load_config
from delta_api import DeltaExchangeAPI
from strategy import MomentumStrategy

# Configuration
LOG_FILE = "bot_v8.log"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
logger = logging.getLogger("delta_bot")

class Dashboard:
    def __init__(self, strategy: MomentumStrategy, config: Any):
        self.strategy = strategy
        self.config = config
        self.console = Console()
        self.layout = Layout()
        self.start_time = datetime.now(timezone.utc)
        self.tick_count = 0
        self.trade_log: List[Dict] = []
        
    def update(self, status: Dict[str, Any]):
        """Update the internal state with latest strategy status."""
        self.tick_count += 1
        if status.get("signal") != "NONE" or status.get("action") not in ["WAIT", "NO TREND"]:
            self.trade_log.append(status)
            if len(self.trade_log) > 50:
                self.trade_log = self.trade_log[-50:]

    def _header_panel(self) -> Panel:
        """Build the header panel."""
        grid = Table.grid(expand=True)
        grid.add_column(justify="left")
        grid.add_column(justify="right")
        grid.add_row(
            f"[bold blue]ANTE-GRAVITY QUANT[/] [dim]v8.0.0[/]",
            f"[bold white]{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC[/]"
        )
        return Panel(grid, style="white on blue")

    def _strategy_panel(self) -> Panel:
        """Build the strategy configuration panel."""
        table = Table(box=box.SIMPLE, expand=True)
        table.add_column("Key", style="dim")
        table.add_column("Value", style="bold")

        table.add_row("Strategy", "V8.0 Clean Trend")
        table.add_row("Symbol", self.config.symbol)
        table.add_row("Timeframe", "1h Trend / 5m Exec")
        table.add_row("EMA Fast/Slow", "34 / 180")
        table.add_row("ADX Min Power", "24.0")
        table.add_row("ATR Stop", "1.6x")
        table.add_row("Reward/Risk", "3.0x")
        table.add_row("Leverage", f"{self.config.leverage}x")
        table.add_row("Trading Cap", f"${self.config.trading_capital:,.2f}")
        table.add_row("", "")
        table.add_row("[dim italic]To change cap/leverage:[/]", "[dim italic]Edit .env & restart bot[/]")

        return Panel(table, title="[bold]📊 Strategy Config[/]", border_style="blue")

    def _status_panel(self) -> Panel:
        """Build the live status panel with V8 performance metrics."""
        s = self.strategy.layer_state
        table = Table(box=box.SIMPLE, expand=True)
        table.add_column("Metric", style="dim")
        table.add_column("Value", style="bold")

        # Current State
        price = s.get("price", 0)
        action = s.get("action", "WAIT")
        signal = s.get("signal", "NONE")
        
        # Style
        sig_style = "[bold green]LONG[/]" if "LONG" in signal else ("[bold red]SHORT[/]" if "SHORT" in signal else "[dim]NONE[/]")
        act_style = "[bold green]BUY[/]" if "BUY" in action else ("[bold red]SELL[/]" if "SELL" in action or "SHORT" in action else "[dim]HOLD[/]")
        
        # V8 Indicators
        adx_val = s.get("adx_val", 0.0)
        ema_f = s.get("ema_fast", 0.0)
        ema_s = s.get("ema_slow", 0.0)
        trend_power = s.get("trend_power", 0.0)
        
        adx_color = "green" if adx_val >= 24 else "red"
        align_color = "green" if ema_f > ema_s else "red"
        
        table.add_row("Price", f"${price:,.2f}" if price else "—")
        table.add_row("Signal", sig_style)
        table.add_row("Action", act_style)
        table.add_row("", "")
        table.add_row("Trend Power (ADX)", f"[{adx_color}]{adx_val:.2f}[/] / 24.0")
        table.add_row("Fast EMA (34)", f"${ema_f:,.2f}")
        table.add_row("Slow EMA (180)", f"${ema_s:,.2f}")
        table.add_row("Alignment", f"[{align_color}]{'BULLISH' if ema_f > ema_s else 'BEARISH'}[/]")
        table.add_row("Power Level", f"{trend_power:.1%}")
        table.add_row("", "")
        
        # API Health
        api_conn = s.get("api_connected", True)
        last_sync = s.get("last_sync", "—")
        conn_style = "bold green" if api_conn else "bold blink red"
        conn_text = "CONNECTED" if api_conn else "IP BLOCKED"
        
        table.add_row("Private API", f"[{conn_style}]{conn_text}[/]")
        table.add_row("Last Sync", f"{last_sync} UTC")
        table.add_row("", "")
        
        table.add_row("Hold Bars", f"{self.strategy.hold_bars} / 24")
        table.add_row("Trades Today", str(self.strategy.daily_trade_count))
        
        uptime = datetime.now(timezone.utc) - self.start_time
        hours, remainder = divmod(int(uptime.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        table.add_row("Uptime", f"{hours:02d}:{minutes:02d}:{seconds:02d}")

        error = s.get("error")
        if error:
            table.add_row("Error", f"[red]{error}[/]")

        return Panel(table, title="[bold]⚡ Live Status[/]", border_style="green")

    def _trade_log_panel(self) -> Panel:
        """Build the recent trades log panel."""
        table = Table(box=box.SIMPLE_HEAD, expand=True)
        table.add_column("Time", style="dim", width=10)
        table.add_column("Signal", width=8)
        table.add_column("Action", width=10)
        table.add_column("Price", justify="right", width=12)

        for trade in self.trade_log[-10:]:
            t = trade.get("timestamp", "")
            if "T" in t: t = t.split("T")[1][:8]
            
            sig = trade.get("signal", "NONE")
            act = trade.get("action", "HOLD")
            px = trade.get("price", 0)
            
            sig_s = "green" if "LONG" in sig else ("red" if "SHORT" in sig else "white")
            act_s = "green" if "BUY" in act else ("red" if "SELL" in act or "SHORT" in act else "dim")
            
            table.add_row(
                t,
                Text(sig, style=sig_s),
                Text(act, style=act_s),
                f"${px:,.2f}" if px else "—"
            )
        return Panel(table, title="[bold]📜 Trade Log[/]", border_style="yellow")

    def build_layout(self):
        """Assemble the dashboard layout."""
        self.layout.split(
            Layout(name="header", size=3),
            Layout(name="main", size=20),
            Layout(name="footer", size=10)
        )
        self.layout["main"].split_row(
            Layout(name="left", ratio=1),
            Layout(name="right", ratio=1)
        )
        
        self.layout["header"].update(self._header_panel())
        self.layout["left"].update(self._strategy_panel())
        self.layout["right"].update(self._status_panel())
        self.layout["footer"].update(self._trade_log_panel())
        return self.layout

def bot_loop(strategy: MomentumStrategy, dashboard: Dashboard):
    """Main automated trading loop."""
    logger.info("Bot starting...")
    while True:
        try:
            status = strategy.tick()
            dashboard.update(status)
            time.sleep(30)  # Wait 30s between ticks
        except Exception as e:
            logger.error(f"Loop error: {e}", exc_info=True)
            time.sleep(60)

def main():
    config = load_config()
    api = DeltaExchangeAPI(config.base_url, config.api_key, config.api_secret)
    strategy = MomentumStrategy(api, config)
    dashboard = Dashboard(strategy, config)
    
    if not strategy.initialize():
        logger.error("Failed to initialize strategy. Exiting.")
        return

    # Start trading thread
    trading_thread = threading.Thread(target=bot_loop, args=(strategy, dashboard), daemon=True)
    trading_thread.start()

    # Render dashboard
    with Live(dashboard.build_layout(), refresh_per_second=1, screen=True) as live:
        while True:
            live.update(dashboard.build_layout())
            time.sleep(1)

if __name__ == "__main__":
    main()
