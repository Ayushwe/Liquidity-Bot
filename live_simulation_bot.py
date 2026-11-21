"""
AI Liquidity Sweep Bot — 24/7 Live Paper-Trading & Simulation Engine
Asset: Gold (XAUUSD) | Initial Balance: $1,000.00 USD
Tracks real-time live market prices, generates model signals, manages virtual positions,
calculates exact PnL, and sends instant Telegram mobile alerts.
"""

import os
import sys
import time
import json
import joblib
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

sys.stdout.reconfigure(line_buffering=True)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SYMBOL = "GC=F"              # Gold Futures on Yahoo Finance (Live real-time feed)
TIMEFRAME = "15m"            # 15-Minute execution timeframe
LOOKBACK_BARS = 24           # Bars to track reference levels
FORWARD_HORIZON = 16         # Horizon bars
P_SWEEP_THRESHOLD = 0.60     # Only take signals with >= 60% probability
RISK_PER_TRADE_PCT = 0.01    # 1% risk of current account balance
RISK_REWARD_RATIO = 2.0      # 1:2 Risk to Reward
POLL_INTERVAL_SECONDS = 60   # Check live market every 60 seconds

DATA_DIR = r"d:\Liquidity-Bot\data" if os.name == "nt" else "data"
LOGS_DIR = r"d:\Liquidity-Bot\logs" if os.name == "nt" else "logs"
MODELS_DIR = r"d:\Liquidity-Bot\models" if os.name == "nt" else "models"
STATE_FILE = os.path.join(LOGS_DIR, "simulation_state.json")
CONFIG_FILE = "config.json"

os.makedirs(LOGS_DIR, exist_ok=True)

# ==============================================================================
# TELEGRAM ALERT HELPER
# ==============================================================================
def send_telegram_alert(message: str, config: dict):
    token = config.get("telegram_bot_token")
    chat_id = config.get("telegram_chat_id")
    if token and chat_id and token != "YOUR_BOT_TOKEN":
        try:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            payload = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
            requests.post(url, json=payload, timeout=5)
        except Exception as e:
            print(f"⚠️ Telegram alert failed: {e}")

# ==============================================================================
# SIMULATION STATE & LEDGER
# ==============================================================================
class SimulationLedger:
    def __init__(self, initial_capital: float = 1000.0):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.open_position = None  # Dict of active trade
        self.trade_history = []
        self.load_state()

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    data = json.load(f)
                    self.capital = data.get("capital", self.initial_capital)
                    self.open_position = data.get("open_position")
                    self.trade_history = data.get("trade_history", [])
                print(f"📂 Loaded simulation state: Balance = ${self.capital:,.2f} | Trades: {len(self.trade_history)}")
            except Exception as e:
                print(f"⚠️ Could not load state: {e}")

    def save_state(self):
        data = {
            "capital": self.capital,
            "open_position": self.open_position,
            "trade_history": self.trade_history,
            "last_updated": str(datetime.now())
        }
        with open(STATE_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def open_trade(self, direction: str, entry_price: float, sl: float, tp: float, p_sweep: float, confidence: float):
        if self.open_position is not None:
            return None  # Max 1 open trade at a time
            
        risk_dollars = self.capital * RISK_PER_TRADE_PCT
        risk_per_ounce = abs(entry_price - sl)
        if risk_per_ounce <= 0:
            return None
            
        position_size_ounces = risk_dollars / risk_per_ounce
        
        self.open_position = {
            "id": len(self.trade_history) + 1,
            "direction": direction,
            "entry_time": str(datetime.now())[:19],
            "entry_price": float(entry_price),
            "stop_loss": float(sl),
            "take_profit": float(tp),
            "risk_dollars": float(risk_dollars),
            "size_ounces": float(position_size_ounces),
            "p_sweep": float(p_sweep),
            "confidence": float(confidence)
        }
        self.save_state()
        return self.open_position

    def check_and_update_position(self, current_high: float, current_low: float, current_close: float, config: dict):
        if self.open_position is None:
            return None
            
        pos = self.open_position
        direction = pos["direction"]
        entry = pos["entry_price"]
        sl = pos["stop_loss"]
        tp = pos["take_profit"]
        risk = pos["risk_dollars"]
        reward = risk * RISK_REWARD_RATIO
        
        closed = False
        outcome = ""
        pnl = 0.0
        exit_price = current_close
        
        if direction == "BUY": # Sweep of Support -> Bullish Reversal
            if current_low <= sl:
                closed = True
                outcome = "STOP_LOSS_HIT"
                pnl = -risk - 0.50 # deduct $0.50 spread friction
                exit_price = sl
            elif current_high >= tp:
                closed = True
                outcome = "TAKE_PROFIT_HIT"
                pnl = reward - 0.50
                exit_price = tp
        elif direction == "SELL": # Sweep of Resistance -> Bearish Reversal
            if current_high >= sl:
                closed = True
                outcome = "STOP_LOSS_HIT"
                pnl = -risk - 0.50
                exit_price = sl
            elif current_low <= tp:
                closed = True
                outcome = "TAKE_PROFIT_HIT"
                pnl = reward - 0.50
                exit_price = tp
                
        if closed:
            self.capital += pnl
            pos["exit_time"] = str(datetime.now())[:19]
            pos["exit_price"] = float(exit_price)
            pos["pnl"] = float(pnl)
            pos["outcome"] = outcome
            self.trade_history.append(pos)
            self.open_position = None
            self.save_state()
            
            icon = "✅" if pnl > 0 else "❌"
            alert_msg = (
                f"{icon} *TRADE CLOSED ({outcome})*\n"
                f"*Direction:* {direction}\n"
                f"*Exit Price:* ${exit_price:.2f}\n"
                f"*PnL:* ${pnl:+.2f}\n"
                f"*New Balance:* ${self.capital:,.2f}"
            )
            print(f"\n{alert_msg}\n")
            send_telegram_alert(alert_msg, config)
            return pos
        return None

# ==============================================================================
# FEATURE CALCULATOR
# ==============================================================================
def calculate_live_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # ATR
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    short_atr = tr.rolling(5, min_periods=1).mean()
    long_atr = tr.rolling(30, min_periods=1).mean()
    df["atr_compression_ratio"] = short_atr / (long_atr + 1e-9)
    df["atr"] = short_atr
    
    # Bollinger Bands
    rolling_mean = df["close"].rolling(20, min_periods=1).mean()
    rolling_std = df["close"].rolling(20, min_periods=1).std().fillna(0)
    bb_upper = rolling_mean + 2.0 * rolling_std
    bb_lower = rolling_mean - 2.0 * rolling_std
    df["bollinger_bandwidth"] = (bb_upper - bb_lower) / (rolling_mean + 1e-9)
    
    # Velocity
    df["approach_velocity_3b"] = (df["close"] - df["close"].shift(3)) / (short_atr + 1e-9)
    df["approach_velocity_5b"] = (df["close"] - df["close"].shift(5)) / (short_atr + 1e-9)
    
    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / (loss + 1e-9)
    df["pre_event_rsi"] = 100.0 - (100.0 / (1.0 + rs)).fillna(50.0)
    
    # Volume
    avg_vol = df["volume"].rolling(20, min_periods=1).mean()
    df["pre_event_volume_ratio"] = df["volume"] / (avg_vol + 1e-9)
    
    # Geometry
    candle_range = (df["high"] - df["low"]).clip(lower=1e-6)
    df["candle_body_ratio"] = (df["close"] - df["open"]).abs() / candle_range
    df["upper_wick_ratio"] = (df["high"] - df[["open", "close"]].max(axis=1)) / candle_range
    df["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - df["low"]) / candle_range
    
    return df

# ==============================================================================
# MAIN SIMULATION LOOP
# ==============================================================================
def run_live_bot():
    print("==================================================================")
    print("🤖 STARTING AI LIQUIDITY SWEEP SIMULATION BOT (GOLD / XAUUSD)")
    print("   Initial Virtual Capital: $1,000.00 USD")
    print(f"   Poll Interval: {POLL_INTERVAL_SECONDS}s | Execution TF: {TIMEFRAME}")
    print("==================================================================")
    
    # Load config
    config = {}
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
            
    ledger = SimulationLedger(initial_capital=1000.0)
    
    # Load trained model
    model_path = os.path.join(MODELS_DIR, "production_5yr_model.joblib")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "liquidity_sweep_model.joblib")
        
    saved = joblib.load(model_path)
    model = saved["model"]
    feature_cols = saved["features"]
    print(f"✅ Loaded AI Model: {model_path} ({len(feature_cols)} features)\n")
    
    loop_count = 0
    while True:
        loop_count += 1
        try:
            # Fetch latest 60 bars of 15M Gold candles
            raw = yf.download(SYMBOL, period="5d", interval=TIMEFRAME, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.rename(columns={"Open":"open", "High":"high", "Low":"low", "Close":"close", "Volume":"volume"})
            df = raw.dropna().sort_index()
            
            if len(df) < LOOKBACK_BARS + 5:
                time.sleep(POLL_INTERVAL_SECONDS)
                continue
                
            curr_bar = df.iloc[-1]
            prev_bar = df.iloc[-2]
            curr_time = str(df.index[-1])[:16]
            curr_close = float(curr_bar["close"])
            curr_high = float(curr_bar["high"])
            curr_low = float(curr_bar["low"])
            
            # 1. Update any existing open position
            closed_pos = ledger.check_and_update_position(curr_high, curr_low, curr_close, config)
            
            # 2. Extract features
            feats_df = calculate_live_features(df)
            latest_feats = feats_df.iloc[[-1]]
            
            # Reference levels over lookback
            lookback_high = float(df["high"].iloc[-LOOKBACK_BARS - 1 : -1].max())
            lookback_low = float(df["low"].iloc[-LOOKBACK_BARS - 1 : -1].min())
            
            # Check for level breach
            breach_type = None
            if curr_high > lookback_high and float(prev_bar["high"]) <= lookback_high:
                breach_type = "RESISTANCE_BREACH"
            elif curr_low < lookback_low and float(prev_bar["low"]) >= lookback_low:
                breach_type = "SUPPORT_BREACH"
                
            # Model inference
            X = latest_feats[feature_cols].fillna(0).values
            probs = model.predict_proba(X)[0]
            p_run, p_sweep = float(probs[0]), float(probs[1])
            conf = abs(p_sweep - 0.5) * 2.0
            
            # Status line every 5 cycles or on event
            if loop_count % 5 == 0 or breach_type:
                pos_str = f"Open Pos: {ledger.open_position['direction']} @ {ledger.open_position['entry_price']:.2f}" if ledger.open_position else "No Open Pos"
                print(f"[{curr_time}] Gold: ${curr_close:.2f} | P(Sweep): {p_sweep*100:5.1f}% | Balance: ${ledger.capital:,.2f} | {pos_str}")
                
            # If an objective level breach occurs and Model predicts SWEEP with high conviction
            if breach_type and p_sweep >= P_SWEEP_THRESHOLD and ledger.open_position is None:
                atr_val = float(latest_feats["atr"].iloc[-1])
                
                if breach_type == "RESISTANCE_BREACH":
                    # Sweep of Resistance -> Expect Bearish Reversal -> SELL
                    direction = "SELL"
                    entry_p = curr_close
                    # SL placed slightly above the breach high wick
                    sl_p = curr_high + (0.2 * atr_val)
                    risk_pts = sl_p - entry_p
                    tp_p = entry_p - (risk_pts * RISK_REWARD_RATIO)
                else:
                    # Sweep of Support -> Expect Bullish Reversal -> BUY
                    direction = "BUY"
                    entry_p = curr_close
                    # SL placed slightly below the breach low wick
                    sl_p = curr_low - (0.2 * atr_val)
                    risk_pts = entry_p - sl_p
                    tp_p = entry_p + (risk_pts * RISK_REWARD_RATIO)
                    
                pos = ledger.open_trade(direction, entry_p, sl_p, tp_p, p_sweep, conf)
                if pos:
                    alert_msg = (
                        f"🚨 *NEW LIQUIDITY SWEEP TRADE DETECTED*\n"
                        f"*Asset:* Gold (XAUUSD)\n"
                        f"*Action:* {direction} @ ${entry_p:.2f}\n"
                        f"*Stop Loss:* ${sl_p:.2f} ({abs(entry_p-sl_p):.2f} pts)\n"
                        f"*Take Profit:* ${tp_p:.2f} (1:{RISK_REWARD_RATIO} RR)\n"
                        f"*P(Sweep):* {p_sweep*100:.1f}%\n"
                        f"*Risk Allocated:* ${pos['risk_dollars']:.2f} (1% of ${ledger.capital:,.2f})"
                    )
                    print(f"\n{alert_msg}\n")
                    send_telegram_alert(alert_msg, config)

        except Exception as e:
            print(f"⚠️ Simulation loop tick error: {e}")
            
        time.sleep(POLL_INTERVAL_SECONDS)

if __name__ == "__main__":
    run_live_bot()
