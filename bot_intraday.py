"""
Intraday BTC Trading Bot — RSI Divergence + CVD
+EV Config: 41.7% WR, PF 1.83 on 1H timeframe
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
from strategy_intraday import IntradayStrategy

# Configuration
LOG_FILE = "bot_intraday.log"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
logger = logging.getLogger("delta_bot_intraday")

class Dashboard:
    def __init__(self, strategy: IntradayStrategy, config: Any):
        self.strategy = strategy
        self.config = config
        self.console = Console()
        self.layout = Layout()
        self.start_time = datetime.now(timezone.utc)
        self.tick_count = 0
        self.trade_log: List[Dict] = []
        self._last_sync: float = 0
        self.theme_color = "blue"
    
    def get_theme_color(self) -> str:
        """Get color based on current market regime"""
        regime = self.strategy.layer_state.get("regime", "neutral")
        if regime == "bullish":
            return "green"
        elif regime == "bearish":
            return "red"
        return "blue"

    def update(self, status: Dict[str, Any]):
        """Update dashboard with latest status"""
        self.tick_count += 1
        if status.get("signal") != "NONE" or status.get("action") not in ["WAIT", "LOW ADX"]:
            self.trade_log.append(status)
            if len(self.trade_log) > 50:
                self.trade_log = self.trade_log[-50:]

    def _header_panel(self) -> Panel:
        """Build header with action status"""
        s = self.strategy.layer_state
        action_status = s.get("action_status", "INITIALIZING")
        action_reason = s.get("action_reason", "Starting up...")

        # Color code the action status
        if "HOLD LONG" in action_status:
            status_color = "bold green"
        elif "HOLD SHORT" in action_status:
            status_color = "bold red"
        elif "ENTERING" in action_status:
            status_color = "bold yellow"
        elif "EXITING" in action_status:
            status_color = "bold magenta"
        elif "WAITING" in action_status:
            status_color = "bold cyan"
        elif "COOLDOWN" in action_status:
            status_color = "bold yellow"
        elif "ERROR" in action_status:
            status_color = "bold red blink"
        else:
            status_color = "bold white"

        grid = Table.grid(expand=True)
        grid.add_column(justify="left", ratio=2)
        grid.add_column(justify="right", ratio=1)
        grid.add_row(
            f"[bold white]INTRADAY TRADING BOT[/] [dim]v1.0[/]",
            f"[bold white]{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC[/]"
        )
        grid.add_row(
            f"[{status_color}]⚡ {action_status}[/] [dim]({action_reason})[/]",
            f"[dim]Next Sync:[/] [bold yellow]{self.strategy.layer_state.get('next_sync', 5)}s[/]"
        )
        color = self.get_theme_color()
        return Panel(grid, style=f"white on {color}")

    def _strategy_panel(self) -> Panel:
        """Build strategy config panel with live RSI Div + CVD status"""
        s = self.strategy.layer_state

        rsi = s.get("rsi", 0.0)
        cvd = s.get("cvd", 0.0)
        ema_t = s.get("ema_trend", 0.0)
        atr = s.get("atr", 0.0)
        price = s.get("price", 0.0)
        regime = s.get("regime", "neutral")
        divergence = s.get("divergence", "NONE")
        hold_bars = self.strategy.hold_bars
        daily_trades = self.strategy.daily_trade_count
        cooldown = self.strategy.cooldown_until

        MAX_HOLD = 168
        MAX_DAILY = 4

        def _row(table, label, current, minimum, passed, fmt_current, fmt_min):
            status_icon = "[bold green]PASS[/]" if passed else "[bold red]FAIL[/]"
            cur_color = "green" if passed else "red"
            table.add_row(label, f"[{cur_color}]{fmt_current}[/]", f"[dim]{fmt_min}[/]", status_icon)

        table = Table(box=box.SIMPLE, expand=True)
        table.add_column("Parameter", style="dim", min_width=18)
        table.add_column("Current", style="bold", min_width=10)
        table.add_column("Min / Max", style="dim", min_width=10)
        table.add_column("Status", min_width=6)

        # Static config
        table.add_row("[dim]Symbol[/]",        f"[white]{self.config.symbol}[/]",       "—",     "")
        table.add_row("[dim]Strategy[/]",      "[bold magenta]RSI Div + CVD (1H)[/]",   "—",     "")
        table.add_row("[dim]Leverage[/]",      f"[white]{self.config.leverage}x[/]",     "—",     "")
        table.add_row("[dim]Order Type[/]",    "[bold cyan]LIMIT (Maker 0.02%)[/]",     "—",     "")
        table.add_row("[dim]RR Ratio[/]",      f"[white]4.0:1[/]",                      "—",     "")
        risk_usd = self.config.trading_capital * self.strategy.risk_per_trade
        table.add_row("[dim]Risk/Trade[/]",    f"[white]${risk_usd:.2f} ({self.strategy.risk_per_trade*100:.0f}%)[/]",  "—",     "")
        table.add_row("", "", "", "")

        # RSI
        rsi_in_zone = rsi < 45 or rsi > 55
        _row(table, "RSI(14)", rsi, None, rsi_in_zone,
             f"{rsi:.1f}", "< 45 or > 55")

        # CVD
        cvd_active = abs(cvd) > 0
        _row(table, "CVD(20)", cvd, None, cvd_active,
             f"{cvd:+,.0f}", "Non-zero")

        # Divergence
        div_found = divergence != "NONE"
        div_color = "green" if divergence == "BULL DIV" else ("red" if divergence == "BEAR DIV" else "dim")
        table.add_row("Divergence", f"[bold {div_color}]{divergence}[/]", "—",
                     "[bold green]SIGNAL![/]" if div_found else "[dim]—[/]")

        # Trend
        trend_label = "ABOVE" if price > ema_t else "BELOW"
        _row(table, "Trend (EMA 50)", price, ema_t, True,
             f"{trend_label} ({ema_t:,.0f})", "Context")

        table.add_row("", "", "", "")

        # Hold time
        hold_ok = hold_bars < MAX_HOLD
        _row(table, "Hold Time", hold_bars, MAX_HOLD, hold_ok, f"{hold_bars}h", f"< {MAX_HOLD}h")
        
        table.add_row("", "", "", "")

        # Trade ready
        all_clear = div_found and cooldown == 0 and daily_trades < MAX_DAILY and self.strategy.current_position is None
        
        if self.strategy.current_position:
            ready_style = "bold yellow on dark_red"
            ready_text = f"TRADE IN PROGRESS ({self.strategy.current_position.upper()})"
        else:
            ready_style = "bold green on dark_green" if all_clear else "bold red on dark_red"
            ready_text = "READY TO TRADE" if all_clear else "SCANNING..."
        
        table.add_row("[bold]STATUS[/]", f"[{ready_style}]  {ready_text}  [/]", "", "")

        color = self.get_theme_color()
        return Panel(table, title="[bold]📊 Strategy Parameters[/]", border_style=color)

    def _status_panel(self) -> Panel:
        """Build live status panel with prominent trade info"""
        s = self.strategy.layer_state
        color = self.get_theme_color()
        
        table = Table(box=box.SIMPLE, expand=True)
        table.add_column("Metric", style="dim")
        table.add_column("Value", style="bold")

        price = s.get("price", 0)
        api_conn = s.get("api_connected", True)
        last_sync = s.get("last_sync", "—")
        pos = self.strategy.current_position

        # --- ACTIVE POSITION SECTION (Prominent) ---
        if pos:
            pos_color = "bold green" if pos == "long" else "bold red"
            table.add_row("[bold yellow]ACTIVE POSITION[/]", f"[{pos_color}]{pos.upper()}[/]")
            table.add_row("Entry Price", f"[white]${self.strategy.entry_price:,.2f}[/]")
            
            # SL/TP
            if self.strategy._stop_loss:
                sl_color = "bold yellow" if (pos == "long" and price < self.strategy._stop_loss) or (pos == "short" and price > self.strategy._stop_loss) else "red"
                table.add_row("Stop Loss", f"[{sl_color}]${self.strategy._stop_loss:,.2f}[/]")
            
            if self.strategy._take_profit:
                table.add_row("Take Profit", f"[bold green]${self.strategy._take_profit:,.2f}[/]")
            
            # Real Dollar P&L = (Price Diff) * Qty * Contract Value
            price_diff = price - self.strategy.entry_price if pos == "long" else self.strategy.entry_price - price
            pnl_dollars = price_diff * self.strategy.pos_qty * self.strategy.contract_value
            pnl_pct = (price_diff / self.strategy.entry_price) * 100 if self.strategy.entry_price > 0 else 0
            pnl_color = "bold green" if pnl_dollars > 0 else "bold red"
            table.add_row("Live P&L", f"[{pnl_color}]${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)[/]")
            
            # Breakeven (Free Ride) status
            if self.strategy._breakeven_triggered:
                table.add_row("Risk Mode", "[bold green on dark_green] 🛡️ FREE RIDE [/]")
            elif self.strategy._risk_distance > 0:
                be_target = self.strategy.entry_price + self.strategy._risk_distance if pos == "long" else self.strategy.entry_price - self.strategy._risk_distance
                table.add_row("BE Trigger", f"[dim]@ ${be_target:,.0f}[/]")
            
            table.add_row("-" * 20, "-" * 20)
        else:
            table.add_row("Position", "[dim]NONE (Searching...)[/]")
            table.add_row("-" * 20, "-" * 20)

        # Market Info
        table.add_row("BTC Price", f"[bold white]${price:,.2f}[/]" if price else "[dim]—[/]")
        
        # API health
        conn_style = "bold green" if api_conn else "bold blink red"
        table.add_row("API Status", f"[{conn_style}]{'CONNECTED' if api_conn else 'DISCONNECTED'}[/]")
        table.add_row("Last Sync", f"[dim]{last_sync} UTC[/]")
        
        table.add_row("-" * 20, "-" * 20)

        # Session stats
        uptime = datetime.now(timezone.utc) - self.start_time
        hours, remainder = divmod(int(uptime.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        table.add_row("Uptime",       f"{hours:02d}:{minutes:02d}:{seconds:02d}")
        table.add_row("Trades Today", f"[white]{self.strategy.daily_trade_count}[/]")

        # Last action
        last_action = self.trade_log[-1].get("action", "—") if self.trade_log else "—"
        act_color = "bold green" if "BUY" in last_action else ("bold red" if "SELL" in last_action or "EXIT" in last_action else "dim")
        table.add_row("Last Action", f"[{act_color}]{last_action}[/]")

        if s.get("error"):
            table.add_row("Error", f"[bold red]{s.get('error')}[/]")

        return Panel(table, title="[bold]⚡ Live Account Status[/]", border_style=color)

    def _trade_log_panel(self) -> Panel:
        """Build trade log panel"""
        table = Table(box=box.SIMPLE_HEAD, expand=True)
        table.add_column("Time", style="dim", width=10)
        table.add_column("Signal", width=8)
        table.add_column("Action", width=10)
        table.add_column("Price", justify="right", width=12)

        for trade in self.trade_log[-10:]:
            t = trade.get("timestamp", "")
            if "T" in t: t = t.split("T")[1][:8]

            sig = trade.get("signal", "NONE")
            act = trade.get("action", "WAIT")
            px = trade.get("price", 0)

            sig_s = "green" if "LONG" in sig else ("red" if "SHORT" in sig else "white")
            act_s = "green" if "BUY" in act else ("red" if "SELL" in act else "dim")

            table.add_row(
                t,
                Text(sig, style=sig_s),
                Text(act, style=act_s),
                f"${px:,.2f}" if px else "—"
            )
        color = self.get_theme_color()
        return Panel(table, title="[bold]📜 Trade Log[/]", border_style=color)

    def build_layout(self):
        """Assemble dashboard layout"""
        # Sync position every 5 seconds to detect manual closes
        now = time.time()
        if now - self._last_sync >= 5:
            self.strategy.position_sync()
            self._last_sync = now

        self.layout.split(
            Layout(name="header", size=5),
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

def bot_loop(strategy: IntradayStrategy, dashboard: Dashboard):
    """Main trading loop with high-frequency sync"""
    logger.info("Intraday bot starting...")
    while True:
        try:
            # Sync countdown for UI feedback (5 sec heartbeat)
            for i in range(5, 0, -1):
                strategy.layer_state["next_sync"] = i
                time.sleep(1)
            
            status = strategy.tick()
            dashboard.update(status)

            # Log important events
            if status.get("action") in ["BUY", "SELL", "MAX HOLD EXIT"]:
                logger.info(f"Action: {status['action']} | Price: ${status.get('price', 0):,.2f}")

        except Exception as e:
            logger.error(f"Loop error: {e}", exc_info=True)
            time.sleep(5)

def main():
    config = load_config()
    api = DeltaExchangeAPI(config.base_url, config.api_key, config.api_secret)
    strategy = IntradayStrategy(api, config)
    dashboard = Dashboard(strategy, config)

    if not strategy.initialize():
        logger.error("Failed to initialize strategy. Exiting.")
        return

    logger.info("="*60)
    logger.info("INTRADAY TRADING BOT v1.0")
    logger.info("RSI Divergence + CVD Strategy on 1H timeframe | PF: 1.83 | WR: 41.7%")
    logger.info("="*60)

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
