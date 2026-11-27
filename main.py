"""
Main Entry Point for Gold (XAUUSD) 5M Simulation Bot Deployment
Designed for cloud deployment (e.g. console.altare.gg, VPS, Docker, or Pterodactyl).
"""

import sys
from datetime import datetime
from bot.run_simulation_bot import run_loop, check_once, show_status
from bot.simulation_engine import SimulationEngine

if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ["--status", "-s", "status"]:
            show_status()
        elif arg in ["--check", "-c", "check", "--check-once"]:
            check_once()
        elif arg in ["--summary", "--daily-summary", "-d"]:
            from bot.notifier import notify_daily_summary
            engine = SimulationEngine()
            today = datetime.now().strftime("%Y-%m-%d")
            print(f"Sending Daily Summary email for {today}...")
            notify_daily_summary(today, engine.state["current_capital"])
            print("Done!")
        else:
            run_loop()
    else:
        # Default behavior on cloud deployment: run continuous simulation loop
        run_loop()
