from fpdf import FPDF
import datetime

class StrategyReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'BTC Multi-Layer Quant Strategy - Project Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, label):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 6, label, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 10)
        self.multi_cell(0, 5, body)
        self.ln()

def generate_pdf():
    pdf = StrategyReport()
    pdf.add_page()

    # --- Section: Progress Summary ---
    pdf.chapter_title('1. Progress Summary')
    progress = (
        "We have successfully refactored the Delta Exchange BTCUSD trading bot from a simple momentum strategy "
        "to a sophisticated 5-layer quantitative strategy as defined in the provided 'btc_quant_strategy.pdf'.\n"
        "- Layer 1 (HMM): Implemented for market regime classification (Bull/Bear/Sideways).\n"
        "- Layer 2 (GARCH): Implemented for volatility-based gating and position sizing.\n"
        "- Layer 3 (OFI): Implemented for Order Flow Imbalance and CVD entry triggers.\n"
        "- Layer 4 (Kalman): Implemented for adaptive mid-price estimation and dynamic stop-loss placement.\n"
        "- Layer 5 (Monte Carlo): Implemented for Kelly Criterion and volatility-targeted position sizing.\n"
        "- Dashboard: Updated to display live metrics for all 5 layers."
    )
    pdf.chapter_body(progress)

    # --- Section: Key Files & Codes ---
    pdf.chapter_title('2. Key Code Modules')
    codes = (
        "- layers.py: Contains the core mathematical implementations for all 5 layers.\n"
        "- strategy.py: Coordinates the 5-layer pipeline and executes the trading logic.\n"
        "- delta_api.py: Handles low-level REST API calls, signing, and error handling.\n"
        "- config.py: Manages all strategy parameters (win rate, composite threshold, etc.)."
    )
    pdf.chapter_body(codes)

    # --- Section: Current Errors & Blockers ---
    pdf.chapter_title('3. Current Errors & Technical Blockers')
    errors = (
        "1. Leverage API Error:\n"
        "   - Error: Malformed JSON response: 'Not Found'\n"
        "   - Cause: The '/orders/leverage' endpoint is returning a 404. This may be due to regional API differences "
        "on Delta India or the product ID 27 requiring a different endpoint. Leverage is currently stuck at default.\n\n"
        "2. GARCH / Statsmodels Library Incompatibility:\n"
        "   - Error: 'deprecate_kwarg() missing 1 required positional argument: new_arg_name'\n"
        "   - Cause: A version mismatch between the 'arch' and 'statsmodels' libraries on Python 3.14. "
        "A fallback volatility of 1% is currently being used, ensuring the bot stays operational despite this error."
    )
    pdf.chapter_body(errors)

    # --- Section: Action Items (What needs to be changed) ---
    pdf.chapter_title('4. Action Items & Recommendations')
    changes = (
        "1. IP Whitelisting (CRITICAL):\n"
        "   - The bot is currently receiving 'ip_not_whitelisted_for_api_key'. You MUST add the "
        "server's IP to your Delta Exchange API Management dashboard to enable live trading.\n\n"
        "2. Portfolio Value:\n"
        "   - TRADING_CAPITAL is currently set to 2 (INR/USD). With a 2% risk cap, per-trade "
        "risk is very low (0.04). Update .env if you wish to trade with larger amounts.\n\n"
        "3. Dry-Run Verification:\n"
        "   - It is HIGHLY recommended to run with '--dry-run' for 24-48 hours to observe "
        "signal quality and Kalman stop placement before enabling real orders."
    )
    pdf.chapter_body(changes)

    pdf.output('/Users/aranayabsarkar/experiments/trading_bot/strategy_progress_report.pdf')
    print("PDF generated: strategy_progress_report.pdf")

if __name__ == '__main__':
    generate_pdf()
