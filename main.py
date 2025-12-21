from dotenv import load_dotenv

load_dotenv()
import os
print("ENV CHECK:", os.getenv("LIQ_TF"), os.getenv("LIQ_LOOKBACK_DAYS"))

from modules.macro_module import MacroModule
from modules.fng_module import FNGModule
from modules.liquidation_module import LiquidationModule
from modules.pattern_module import PatternModule
from modules.price_module import PriceModule
from modules.sqeeze_module import SqueezeModule
from utils.dashboard_builder import generate_index_html
from utils.data_fetcher import fetch_all_data
from utils.report_utils import save_ai_report_entry, load_ai_report, save_agent_html_report


def main():
    # 1. Daten laden
    data = fetch_all_data()  # BTC, Futures, M2, FNG etc.

    # 2. Module initialisieren
    modules = [
        PriceModule(data),
        LiquidationModule(data),
        SqueezeModule(data),
        PatternModule(data),
        MacroModule(data),
        FNGModule(data)
    ]

    # 3. User Reports generieren
    for module in modules:
        module.generate_user_report()

    # 4. AI-Report generieren / speichern
    for module in modules:
        module_name = module.__class__.__name__
        ai_report = module.generate_ai_report()
        json_path = save_ai_report_entry(module_name, ai_report)
        print(f"AI-Report aktualisiert: {json_path}")

    # 5. AI AGENT PIPELINE
    from agent.facade import run_ai_agent
    agent_output = run_ai_agent(load_ai_report())
    print("agent_output keys:", list(agent_output.keys())[:30])

    save_ai_report_entry("AIAgentOverview", agent_output)
    save_agent_html_report("AIAgentOverview", agent_output)

    # 6. Dashboard-Seite bauen
    generate_index_html()
    print("Daily reports generated successfully.")


if __name__ == "__main__":
    main()
