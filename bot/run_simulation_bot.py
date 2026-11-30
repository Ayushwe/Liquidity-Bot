import os
import sys
import time
import argparse
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime

# Add root directory to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from bot.config import (
    SYMBOL, BINANCE_SYMBOL, BINANCE_KLINES_URL, TIMEFRAME,
    INITIAL_CAPITAL, RISK_PERCENT, STATE_FILE, TRADES_CSV
)
from bot.simulation_engine import SimulationEngine

def fetch_live_5m_data(period="5d") -> pd.DataFrame:
    """
    Fetches real-time 5M Gold candles via Binance Vision public API (PAXGUSDT, zero-delay, no key).
    Falls back to yfinance (GC=F) if the primary feed is unavailable.
    """
    try:
        limit = 288 if period == "1d" else 500
        resp = requests.get(
            BINANCE_KLINES_URL,
            params={"symbol": BINANCE_SYMBOL, "interval": TIMEFRAME, "limit": limit},
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            df = pd.DataFrame(
                rows,
                columns=[
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "qav", "trades", "tbav", "tqav", "ignore",
                ],
            )
            df["Datetime"] = pd.to_datetime(df["open_time"], unit="ms")
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = df[col].astype(float)
            df = df.set_index("Datetime")[["open", "high", "low", "close", "volume"]]
            return df.sort_index()
    except Exception as e:
        print(f"[WARN] Real-time feed ({BINANCE_SYMBOL}) failed, falling back to yfinance ({SYMBOL}): {e}")

    try:
        df = yf.download(SYMBOL, period=period, interval=TIMEFRAME, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"]).copy()
        df = df.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume"
        })
        df.index.name = "Datetime"
        if df.index.tz is not None:
            # Normalize to UTC
            df.index = df.index.tz_convert(None)
        return df.sort_index()
    except Exception as e:
        print(f"[ERROR] Failed to fetch live data: {e}")
        return pd.DataFrame()

def print_dashboard(engine: SimulationEngine, current_price=None):
    state = engine.state
    cap = state['current_capital']
    start_cap = state['starting_capital']
    net_pnl = round(cap - start_cap, 2)
    roi = round((net_pnl / start_cap) * 100, 2)
    tot = state['total_trades']
    wins = state['wins']
    losses = state['losses']
    wr = round((wins / tot * 100), 2) if tot > 0 else 0.0

    print("\n" + "="*70)
    print(" 🤖 GOLD (XAUUSD) 5M EMA RETEST PAPER-TRADING BOT")
    print("="*70)
    print(f" Status: ACTIVE SIMULATION MODE")
    print(f" Current Capital: ${cap:.2f} | Starting: ${start_cap:.2f}")
    print(f" Net PnL: {net_pnl:+.2f} USD ({roi:+.1f}% ROI)")
    print(f" Risk Per Trade: {state['risk_percent']}% (${cap * (state['risk_percent']/100):.2f})")
    print(f" Total Trades: {tot} | Wins: {wins} | Losses: {losses} | Win Rate: {wr:.1f}%")
    if current_price is not None:
        print(f" Latest Market Price (XAUUSD): ${current_price:.2f}")

    open_pos = state.get("open_trade")
    print("-" * 70)
    if open_pos is not None:
        print(f" 🟢 OPEN POSITION ACTIVE:")
        print(f"    Type: {open_pos['type']} | Size: {open_pos['lot_size']} Lots")
        print(f"    Entry Price: ${open_pos['entry_price']:.2f} (Time: {open_pos['entry_time']})")
        print(f"    Stop Loss:   ${open_pos['stop_loss']:.2f} ({open_pos['sl_points']} pts risk)")
        print(f"    Take Profit: ${open_pos['take_profit']:.2f} (+{open_pos['sl_points']*2:.2f} pts / 1:2 R:R)")
        print(f"    Max Risk:    ${open_pos['risk_amount']:.2f} (5% Capital)")
    else:
        print(" ⚪ NO OPEN POSITION (Scanning for GRG / RGR 9/20 EMA Breakout...)")
    print("="*70 + "\n")

def check_once():
    engine = SimulationEngine()
    print("[INFO] Fetching latest live 5M candles from market...")
    df = fetch_live_5m_data(period="5d")
    if df.empty:
        print("[WARN] No live data received. Market might be closed or API delayed.")
        return

    # Drop incomplete in-progress candle if needed, or use latest completed bar
    # The last bar in 5m data from yfinance is either forming or just completed
    completed_df = df.iloc[:-1] if len(df) > 1 else df
    res = engine.process_candle(completed_df)

    latest_close = df['close'].iloc[-1]
    print_dashboard(engine, current_price=latest_close)

    for ev in res.get("events", []):
        if ev["event"] == "TRADE_OPENED":
            t = ev["trade"]
            print(f"🚨 [TRADE OPENED] {t['type']} at ${t['entry_price']:.2f} | SL: ${t['stop_loss']:.2f} | TP: ${t['take_profit']:.2f}")
        elif ev["event"] == "TRADE_CLOSED":
            t = ev["trade"]
            print(f"🏁 [TRADE CLOSED] {t['outcome']} | PnL: {t['pnl_dollars']:+.2f} ({t['pnl_r']}) | Exit: ${t['exit_price']:.2f}")

def show_status():
    engine = SimulationEngine()
    df = fetch_live_5m_data(period="1d")
    current_price = df['close'].iloc[-1] if not df.empty else None
    print_dashboard(engine, current_price=current_price)

def reset_simulation():
    engine = SimulationEngine()
    initial_state = {
        "starting_capital": INITIAL_CAPITAL,
        "current_capital": INITIAL_CAPITAL,
        "risk_percent": RISK_PERCENT,
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "net_pnl": 0.0,
        "open_trade": None,
        "last_processed_candle_time": None
    }
    engine.save_state(initial_state)
    if os.path.exists(TRADES_CSV):
        os.remove(TRADES_CSV)
    print(f"✅ Simulation state reset to default: Starting Capital = ${INITIAL_CAPITAL:.2f}, Risk = {RISK_PERCENT}%.")

def run_loop(poll_interval=30):
    engine = SimulationEngine()
    print(f"🚀 Starting Real-Time Gold (XAUUSD) Simulation Bot...")
    print(f"   Initial Capital: ${INITIAL_CAPITAL:.2f}")
    print(f"   Risk: {RISK_PERCENT}% per trade (1:2 R:R)")
    print(f"   Notifications: aykaa2023@gmail.com")
    print(f"   Polling every {poll_interval} seconds for 5-minute candle closes...")
    print("   Press Ctrl+C to stop.\n")

    # Send startup confirmation email
    try:
        from bot.notifier import notify_bot_started
        notify_bot_started(INITIAL_CAPITAL, RISK_PERCENT)
    except Exception as e:
        print(f"[WARN] Startup notification error: {e}")

    last_seen_time = None
    last_summary_date = datetime.utcnow().strftime("%Y-%m-%d")
    last_summary_hour = datetime.utcnow().strftime("%Y-%m-%d %H")

    while True:
        try:
            now_utc = datetime.utcnow()
            now_date = now_utc.strftime("%Y-%m-%d")
            now_hour = now_utc.strftime("%Y-%m-%d %H")

            # ----------------------------------------------------
            # 1. Check Hourly Summary Email (Every hour)
            # ----------------------------------------------------
            if now_hour != last_summary_hour:
                try:
                    from bot.notifier import notify_hourly_summary
                    hour_display = now_utc.strftime("%H:00")
                    print(f"\n⏱️ [HOURLY UPDATE] Sending hourly progress email for {hour_display} UTC...")
                    notify_hourly_summary(now_date, hour_display, engine.state["current_capital"], engine.state.get("open_trade"))
                except Exception as ex_h:
                    print(f"[WARN] Failed to send hourly summary: {ex_h}")
                last_summary_hour = now_hour

            # ----------------------------------------------------
            # 2. Check Day-End Closing Summary Email (Midnight UTC)
            # ----------------------------------------------------
            if now_date != last_summary_date:
                try:
                    from bot.notifier import notify_daily_summary
                    print(f"\n📬 [DAILY SUMMARY] Sending Day-End Closing Report for {last_summary_date}...")
                    notify_daily_summary(last_summary_date, engine.state["current_capital"])
                except Exception as ex_d:
                    print(f"[WARN] Failed to send daily summary: {ex_d}")
                last_summary_date = now_date

            df = fetch_live_5m_data(period="5d")
            if not df.empty and len(df) >= 30:
                # Latest closed bar is df.iloc[-2] while df.iloc[-1] is active bar
                completed_df = df.iloc[:-1]
                candle_time = str(completed_df.index[-1])

                if candle_time != last_seen_time:
                    last_seen_time = candle_time
                    res = engine.process_candle(completed_df)
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Processed 5M Candle ({candle_time}) | Close: ${completed_df['close'].iloc[-1]:.2f}")
                    
                    for ev in res.get("events", []):
                        if ev["event"] == "TRADE_OPENED":
                            t = ev["trade"]
                            print(f"\n🚨🚨 [NEW TRADE OPENED] {t['type']} at ${t['entry_price']:.2f}")
                            print(f"   SL: ${t['stop_loss']:.2f} | TP: ${t['take_profit']:.2f} | Risk: ${t['risk_amount']:.2f} ({open_lot:=t['lot_size']} lots)\n")
                        elif ev["event"] == "TRADE_CLOSED":
                            t = ev["trade"]
                            print(f"\n🏁🏁 [TRADE COMPLETED] {t['outcome']}!")
                            print(f"   Exit: ${t['exit_price']:.2f} | PnL: ${t['pnl_dollars']:+.2f} ({t['pnl_r']})")
                            print(f"   New Capital: ${t['capital_after']:.2f}\n")

                    print_dashboard(engine, current_price=df['close'].iloc[-1])

            time.sleep(poll_interval)
        except KeyboardInterrupt:
            print("\n🛑 Simulation Bot stopped by user.")
            break
        except Exception as e:
            print(f"[ERROR in loop]: {e}")
            time.sleep(poll_interval)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gold 5M EMA Simulation Bot")
    parser.add_argument("--status", action="store_true", help="Display current simulation status")
    parser.add_argument("--check-once", action="store_true", help="Run a single check and exit")
    parser.add_argument("--reset", action="store_true", help="Reset simulation to initial $100 capital")
    parser.add_argument("--loop", action="store_true", help="Run in continuous live polling loop")
    parser.add_argument("--daily-summary", action="store_true", help="Send Daily Summary Email with Excel attachment")

    args = parser.parse_args()

    if args.reset:
        reset_simulation()
    elif args.status:
        show_status()
    elif args.check_once:
        check_once()
    elif args.daily_summary:
        from bot.notifier import notify_daily_summary
        engine = SimulationEngine()
        today = datetime.now().strftime("%Y-%m-%d")
        print(f"Sending Daily Summary email for {today}...")
        notify_daily_summary(today, engine.state["current_capital"])
        print("Done!")
    elif args.loop:
        run_loop()
    else:
        # Default behavior: run a single check and show status
        check_once()
