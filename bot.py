"""
Delta Exchange BTCUSD Trading Bot — Main Entry Point

BTC Multi-Layer Quant Strategy (5 layers)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Layers: HMM Regime → GARCH Vol Gate → OFI Trigger
        → Kalman Stops → Monte Carlo Sizing

Usage:
    python bot.py              # Run the bot
    python bot.py --dry-run    # Force dry-run mode
    python bot.py --once       # Run a single tick and exit
"""

import sys
import time
import signal
import logging
import argparse
from datetime import datetime, timezone

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text
from rich import box

from config import load_config
from delta_api import DeltaExchangeAPI
from strategy import MomentumStrategy

# ─── Globals ─────────────────────────────────────────────────────────

console = Console()
running = True


def signal_handler(sig, frame):
    """Graceful shutdown handler."""
    global running
    running = False
    console.print("\n[bold yellow]⚠ Shutting down gracefully...[/]")


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ─── Setup Logging ───────────────────────────────────────────────────

def setup_logging(level: str = "INFO"):
    """Configure logging with both file and console output."""
    import os
    os.makedirs("logs", exist_ok=True)

    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # File handler
    file_handler = logging.FileHandler(
        f"logs/bot_{datetime.now().strftime('%Y%m%d')}.log"
    )
    file_handler.setFormatter(logging.Formatter(log_format, date_format))

    # Console handler (minimal)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    )
    console_handler.setLevel(logging.WARNING)  # Only warnings+ to console

    # Root logger
    root = logging.getLogger("delta_bot")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    return root


# ─── Dashboard ───────────────────────────────────────────────────────

class Dashboard:
    """Rich terminal dashboard for the trading bot."""

    def __init__(self, config, strategy: MomentumStrategy):
        self.config = config
        self.strategy = strategy
        self.trade_log = []  # Last N trades
        self.tick_count = 0
        self.start_time = datetime.now(timezone.utc)
        self.last_status = {}

    def _header(self) -> Panel:
        """Build the header panel."""
        env_label = "🟢 TESTNET" if "testnet" in self.config.base_url else "🔴 PRODUCTION"
        mode = "[bold red]DRY RUN[/]" if self.strategy.api.dry_run else "[bold green]LIVE[/]"

        header_text = Text()
        header_text.append("  ⚡ DELTA EXCHANGE TRADING BOT", style="bold cyan")
        header_text.append(f"  |  {env_label}", style="dim")
        header_text.append(f"  |  Mode: {mode}")

        return Panel(
            header_text,
            box=box.DOUBLE_EDGE,
            style="cyan",
        )

    def _strategy_panel(self) -> Panel:
        """Build the strategy info panel."""
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Key", style="dim")
        table.add_column("Value", style="bold")

        table.add_row("Strategy", "5-Layer Quant")
        table.add_row("Symbol", self.config.symbol)
        table.add_row("Timeframe", f"{self.config.candle_resolution}")
        table.add_row("Leverage", f"[bold]{self.config.leverage}x[/]")
        table.add_row("HMM min", f"{self.config.hmm_confidence_min}")
        table.add_row("OFI thresh", f"±{self.config.ofi_threshold}")
        table.add_row("Composite", f">{self.config.composite_threshold}")
        table.add_row("Max risk", f"{self.config.max_risk_pct*100:.0f}%")

        return Panel(table, title="[bold]📊 Strategy Config[/]", border_style="blue")

    def _status_panel(self) -> Panel:
        """Build the live status panel."""
        s = self.last_status
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Key", style="dim")
        table.add_column("Value", style="bold")

        price = s.get("price", 0)
        move = s.get("candle_move", 0)
        signal_val = s.get("signal", "NONE")
        action = s.get("action", "WAITING")

        # Color-code signal
        if signal_val == "LONG":
            signal_style = "[bold green]🟢 LONG[/]"
        elif signal_val == "SHORT":
            signal_style = "[bold red]🔴 SHORT[/]"
        else:
            signal_style = "[dim]— NONE[/]"

        # Color-code action
        if action == "BUY":
            action_style = "[bold green]⬆ BUY[/]"
        elif action == "SHORT":
            action_style = "[bold red]⬇ SHORT[/]"
        elif action.startswith("BLOCKED"):
            action_style = f"[yellow]⏸ {action}[/]"
        elif "HOLD" in action:
            action_style = f"[dim]— {action}[/]"
        else:
            action_style = "[dim]— HOLD[/]"

        # Color-code move
        move_pct = move * 100
        if move > 0:
            move_style = f"[green]+{move_pct:.4f}%[/]"
        elif move < 0:
            move_style = f"[red]{move_pct:.4f}%[/]"
        else:
            move_style = "[dim]0.0000%[/]"

        # Layer indicators
        regime = self.strategy.layer_state.get("regime", s.get("regime", "—"))
        hmm_conf = self.strategy.layer_state.get("hmm_conf", s.get("hmm_conf", 0))
        vol_pct = self.strategy.layer_state.get("vol_pct", s.get("vol_pct", 0))
        vol_mult = self.strategy.layer_state.get("vol_mult", 1.0)
        sigma_daily = self.strategy.layer_state.get("sigma_daily", 0.0)
        ofi_score = self.strategy.layer_state.get("norm_ofi", s.get("ofi_score", 0))
        cvd = self.strategy.layer_state.get("cvd", 0)
        kalman_price = self.strategy.layer_state.get("kalman_price", 0)
        kalman_vel = self.strategy.layer_state.get("kalman_velocity", 0)
        comp = self.strategy.layer_state.get("composite", s.get("composite", 0))

        regime_style = "[green]" if regime == "bull" else "[red]" if regime == "bear" else "[yellow]"
        ofi_style = "[green]" if ofi_score > 0 else "[red]" if ofi_score < 0 else "[dim]"
        cvd_style = "[green]" if cvd > 0 else "[red]" if cvd < 0 else "[dim]"
        comp_style = "[green]" if comp > 0 else "[red]" if comp < 0 else "[dim]"
        vel_style = "[green]" if kalman_vel > 0 else "[red]" if kalman_vel < 0 else "[dim]"

        table.add_row("Price", f"${price:,.2f}" if price else "—")
        table.add_row("Candle Move", move_style)
        table.add_row("Signal", signal_style)
        table.add_row("Action", action_style)
        table.add_row("", "")
        table.add_row("L1: Regime", f"{regime_style}{regime.upper()} ({hmm_conf:.2f})[/]")
        table.add_row("L2: Vol %ile", f"{vol_pct:.2f} (x{vol_mult})")
        table.add_row("   Daily Vol", f"{(sigma_daily*100):.2f}%")
        table.add_row("L3: OFI", f"{ofi_style}{ofi_score:+.4f}[/]")
        table.add_row("   CVD", f"{cvd_style}{cvd:+.4f}[/]")
        table.add_row("L4: Kalman Px", f"${kalman_price:,.2f}" if kalman_price else "—")
        table.add_row("   Velocity", f"{vel_style}{kalman_vel:+.4f}[/]")
        table.add_row("S: Composite", f"{comp_style}{comp:+.4f}[/]")
        table.add_row("", "")
        table.add_row("Ticks", str(self.tick_count))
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
        table = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
        table.add_column("Time", style="dim", width=10)
        table.add_column("Signal", width=8)
        table.add_column("Action", width=10)
        table.add_column("Price", justify="right", width=12)
        table.add_column("Move", justify="right", width=10)

        for trade in self.trade_log[-10:]:  # Last 10 entries
            t = trade.get("timestamp", "")
            if "T" in t:
                t = t.split("T")[1][:8]

            sig = trade.get("signal", "NONE")
            act = trade.get("action", "HOLD")
            price = trade.get("price", 0)
            move = trade.get("candle_move", 0) * 100

            sig_style = "green" if sig == "LONG" else ("red" if sig == "SHORT" else "dim")
            act_style = "green" if act == "BUY" else ("red" if act == "SHORT" else "dim")
            move_style = "green" if move > 0 else ("red" if move < 0 else "dim")

            table.add_row(
                t,
                Text(sig, style=sig_style),
                Text(act, style=act_style),
                f"${price:,.2f}" if price else "—",
                Text(f"{move:+.4f}%", style=move_style),
            )

        if not self.trade_log:
            table.add_row("—", "—", "Waiting for first tick...", "—", "—")

        return Panel(table, title="[bold]📋 Trade Log[/]", border_style="yellow")

    def build_layout(self) -> Layout:
        """Build the full dashboard layout."""
        layout = Layout()

        layout.split_column(
            Layout(self._header(), size=3),
            Layout(name="body"),
        )

        layout["body"].split_row(
            Layout(name="left", ratio=1),
            Layout(name="right", ratio=2),
        )

        layout["left"].split_column(
            Layout(self._strategy_panel(), ratio=1),
        )

        layout["right"].split_column(
            Layout(self._status_panel(), ratio=3),
            Layout(self._trade_log_panel(), ratio=2),
        )

        return layout

    def update(self, status: dict):
        """Update dashboard with new tick data."""
        self.last_status = status
        self.tick_count += 1
        self.trade_log.append(status)


# ─── Main Bot Loop ──────────────────────────────────────────────────

def run_bot(args):
    """Main bot execution loop."""

    # Load config
    config = load_config()

    # Force dry-run if requested
    if args.dry_run:
        config.api_key = ""
        config.api_secret = ""

    # Setup logging
    logger = setup_logging(config.log_level)
    logger.info("=" * 60)
    logger.info("Delta Exchange Trading Bot Starting")
    logger.info("=" * 60)

    # Initialize API client
    api = DeltaExchangeAPI(
        base_url=config.base_url,
        api_key=config.api_key,
        api_secret=config.api_secret,
    )

    # Initialize strategy
    strategy = MomentumStrategy(api, config)
    if not strategy.initialize():
        console.print("[bold red]❌ Strategy initialization failed. Exiting.[/]")
        sys.exit(1)

    # Create dashboard
    dashboard = Dashboard(config, strategy)

    # Print startup banner
    console.print()
    console.print("[bold cyan]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/]")
    console.print("[bold cyan]  ⚡ DELTA EXCHANGE BTCUSD TRADING BOT[/]")
    console.print("[bold cyan]  📊 Strategy: 5-Layer Quant (HMM+GARCH+OFI+Kalman+Kelly)[/]")
    if api.dry_run:
        console.print("[bold yellow]  ⚠  DRY-RUN MODE — No real orders will be placed[/]")
    else:
        env = "TESTNET" if "testnet" in config.base_url else "PRODUCTION"
        console.print(f"[bold green]  🟢 LIVE MODE — {env}[/]")
    console.print("[bold cyan]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/]")
    console.print()

    # Single tick mode
    if args.once:
        console.print("[dim]Running single tick...[/]")
        status = strategy.tick()
        dashboard.update(status)
        console.print(dashboard.build_layout())
        return

    # Main loop with live dashboard
    _, candle_interval = DeltaExchangeAPI.RESOLUTION_MAP.get(
        config.candle_resolution, ("5m", 300)
    )

    console.print(f"[dim]Polling every {candle_interval}s ({config.candle_resolution} candles)[/]")
    console.print("[dim]Press Ctrl+C to stop[/]")
    console.print()

    try:
        with Live(dashboard.build_layout(), console=console, refresh_per_second=1) as live:
            # Run first tick immediately
            status = strategy.tick()
            dashboard.update(status)
            live.update(dashboard.build_layout())

            while running:
                # Calculate time until next candle close
                now = time.time()
                # Align to candle boundaries
                next_candle = ((int(now) // candle_interval) + 1) * candle_interval
                wait_time = next_candle - now + 5  # +5s buffer for candle to close

                # Wait, but check for shutdown every second
                waited = 0
                while waited < wait_time and running:
                    time.sleep(1)
                    waited += 1
                    # Update uptime display every 10s
                    if waited % 10 == 0:
                        live.update(dashboard.build_layout())

                if not running:
                    break

                # Execute strategy tick
                status = strategy.tick()
                dashboard.update(status)
                live.update(dashboard.build_layout())

    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[bold yellow]Bot stopped.[/]")
        logger.info("Bot stopped")

        # Print summary
        console.print(f"\n[bold]Session Summary:[/]")
        console.print(f"  Total ticks: {dashboard.tick_count}")
        console.print(f"  Trades executed: {strategy.daily_trade_count}")
        console.print(f"  Uptime: {datetime.now(timezone.utc) - dashboard.start_time}")


# ─── Entry Point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Delta Exchange BTCUSD Trading Bot — 5m Momentum Continuation Strategy"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run mode (no real orders)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single strategy tick and exit",
    )
    args = parser.parse_args()
    run_bot(args)


if __name__ == "__main__":
    main()
