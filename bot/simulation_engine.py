import os
import json
import csv
import threading
import pandas as pd
from datetime import datetime
from bot.config import (
    INITIAL_CAPITAL, RISK_PERCENT, STATE_FILE, TRADES_CSV
)
from bot.strategy import check_setup
from bot.notifier import notify_trade_opened, notify_trade_closed

def async_notify(func, arg):
    """Run notification in background thread so trading loop never blocks."""
    threading.Thread(target=func, args=(arg,), daemon=True).start()

class SimulationEngine:
    def __init__(self):
        self.state = self.load_state()

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass

        # Default initial state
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
        self.save_state(initial_state)
        return initial_state

    def save_state(self, state=None):
        if state is not None:
            self.state = state
        with open(STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=4)

    def log_trade_to_csv(self, trade_record):
        file_exists = os.path.exists(TRADES_CSV)
        fieldnames = [
            "trade_id", "entry_time", "exit_time", "type",
            "entry_price", "exit_price", "stop_loss", "take_profit",
            "sl_points", "risk_amount", "pnl_dollars", "pnl_r",
            "capital_after", "outcome"
        ]
        with open(TRADES_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(trade_record)

    def process_candle(self, df: pd.DataFrame):
        """
        Processes the latest 5-Minute candle.
        1. Checks active open trade for TP/SL exit.
        2. If flat, checks strategy for new entry.
        """
        if len(df) < 5:
            return {"status": "INSUFFICIENT_DATA"}

        last_bar = df.iloc[-1]
        candle_time = str(df.index[-1])
        c_high = float(last_bar['high'])
        c_low = float(last_bar['low'])
        c_close = float(last_bar['close'])

        events = []

        # ----------------------------------------------------
        # 1. Check Open Trade Exit
        # ----------------------------------------------------
        open_trade = self.state.get("open_trade")
        if open_trade is not None:
            trade_type = open_trade["type"]
            sl = open_trade["stop_loss"]
            tp = open_trade["take_profit"]
            risk_amt = open_trade["risk_amount"]
            entry_time = open_trade["entry_time"]

            # Avoid checking the same entry bar on the instant of opening
            if candle_time != entry_time:
                outcome = None
                exit_price = None

                if trade_type == "BUY":
                    if c_low <= sl:
                        outcome = "LOSS"
                        exit_price = sl
                        pnl_dollars = -risk_amt
                        pnl_r = "-1.0R"
                    elif c_high >= tp:
                        outcome = "WIN"
                        exit_price = tp
                        pnl_dollars = risk_amt * 2.0
                        pnl_r = "+2.0R"
                else:  # SELL
                    if c_high >= sl:
                        outcome = "LOSS"
                        exit_price = sl
                        pnl_dollars = -risk_amt
                        pnl_r = "-1.0R"
                    elif c_low <= tp:
                        outcome = "WIN"
                        exit_price = tp
                        pnl_dollars = risk_amt * 2.0
                        pnl_r = "+2.0R"

                if outcome is not None:
                    # Update State
                    self.state["current_capital"] = round(self.state["current_capital"] + pnl_dollars, 2)
                    self.state["total_trades"] += 1
                    if outcome == "WIN":
                        self.state["wins"] += 1
                    else:
                        self.state["losses"] += 1
                    self.state["net_pnl"] = round(self.state["current_capital"] - self.state["starting_capital"], 2)

                    # Create Trade Log
                    trade_record = {
                        "trade_id": self.state["total_trades"],
                        "entry_time": entry_time,
                        "exit_time": candle_time,
                        "type": trade_type,
                        "entry_price": open_trade["entry_price"],
                        "exit_price": exit_price,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "sl_points": open_trade["sl_points"],
                        "risk_amount": risk_amt,
                        "pnl_dollars": pnl_dollars,
                        "pnl_r": pnl_r,
                        "capital_after": self.state["current_capital"],
                        "outcome": outcome
                    }
                    self.log_trade_to_csv(trade_record)
                    self.state["open_trade"] = None
                    self.save_state()

                    # Trigger Email Notification in background
                    async_notify(notify_trade_closed, trade_record)

                    events.append({
                        "event": "TRADE_CLOSED",
                        "trade": trade_record
                    })

        # ----------------------------------------------------
        # 2. Check for New Entry (Only if no open trade)
        # ----------------------------------------------------
        if self.state.get("open_trade") is None:
            # Prevent re-triggering on the exact same candle
            if self.state.get("last_processed_candle_time") != candle_time:
                signal = check_setup(df)
                if signal is not None:
                    cap = self.state["current_capital"]
                    risk_amount = round(cap * (self.state["risk_percent"] / 100.0), 2)
                    # Minimum risk $1.00
                    risk_amount = max(risk_amount, 1.00)

                    lot_size = round(risk_amount / (signal["sl_points"] * 100), 2)
                    lot_size = max(lot_size, 0.01)

                    new_trade = {
                        "entry_time": candle_time,
                        "type": signal["type"],
                        "entry_price": signal["entry_price"],
                        "stop_loss": signal["stop_loss"],
                        "take_profit": signal["take_profit"],
                        "sl_points": signal["sl_points"],
                        "risk_amount": risk_amount,
                        "lot_size": lot_size
                    }
                    self.state["open_trade"] = new_trade
                    self.save_state()

                    # Trigger Email Notification in background
                    async_notify(notify_trade_opened, new_trade)

                    events.append({
                        "event": "TRADE_OPENED",
                        "trade": new_trade
                    })

        self.state["last_processed_candle_time"] = candle_time
        self.save_state()

        return {
            "status": "PROCESSED",
            "candle_time": candle_time,
            "candle_close": c_close,
            "capital": self.state["current_capital"],
            "open_trade": self.state["open_trade"],
            "events": events
        }
