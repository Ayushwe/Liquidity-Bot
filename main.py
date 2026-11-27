"""
Main Entry Point for Gold (XAUUSD) 5M Simulation Bot Deployment
Designed for cloud deployment (e.g. console.altare.gg, Render, VPS, Docker, or Pterodactyl).
Includes a lightweight built-in HTTP health check endpoint for cloud PaaS platforms.
"""

import os
import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime
from bot.run_simulation_bot import run_loop, check_once, show_status
from bot.simulation_engine import SimulationEngine


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Gold 5M Trading Bot is active and healthy.\n")

    def log_message(self, format, *args):
        pass  # suppress noisy access logs


def run_health_server():
    port = int(os.environ.get("PORT", 8080))
    try:
        server = HTTPServer(("0.0.0.0", port), HealthHandler)
        print(f"[Health] Cloud HTTP health-check listening on port {port}")
        server.serve_forever()
    except Exception as e:
        print(f"[Health] Note: Health server stopped or port busy: {e}")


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
            # Start background health server for cloud hosting
            threading.Thread(target=run_health_server, daemon=True).start()
            run_loop()
    else:
        # Default cloud behavior: start health check server + continuous trading loop
        threading.Thread(target=run_health_server, daemon=True).start()
        run_loop()
