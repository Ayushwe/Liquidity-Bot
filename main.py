"""
Main Entry Point for Gold (XAUUSD) 5M Simulation Bot Deployment
Designed for cloud deployment (e.g. console.altare.gg, VPS, Docker, or Pterodactyl).
"""

import sys
from bot.run_simulation_bot import run_loop, check_once, show_status

if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ["--status", "-s", "status"]:
            show_status()
        elif arg in ["--check", "-c", "check", "--check-once"]:
            check_once()
        else:
            run_loop()
    else:
        # Default behavior on cloud deployment: run continuous simulation loop
        run_loop()
