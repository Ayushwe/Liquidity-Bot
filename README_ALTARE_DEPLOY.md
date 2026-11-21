# 🚀 Altare.gg Free Simulation Bot Deployment Guide

> **Asset:** Gold (XAUUSD)  
> **Initial Capital:** $1,000.00 USD (Virtual Simulation)  
> **Platform:** `console.altare.gg` (Free 6GB RAM Hosting)

---

## 📦 What's Inside the Bot Package:
1. `live_simulation_bot.py` — The autonomous 24/7 live paper-trading bot.
2. `models/production_5yr_model.joblib` — The 5-year trained AI model artifact.
3. `config.json` — Telegram alerts and risk settings.
4. `requirements.txt` — Python dependencies (`pandas`, `numpy`, `scikit-learn`, `joblib`, `yfinance`, `requests`).

---

## 🛠️ Step-by-Step Deployment on console.altare.gg:

### Step 1: Create Free Server
1. Go to [console.altare.gg](https://console.altare.gg) and login with Discord.
2. Click **Create Server**.
3. Select **Python** egg (Python 3.10, 3.11, or 3.12).
4. Name it: `Gold-AI-Bot`.

### Step 2: Upload Files
In the Altare File Manager, upload:
- `live_simulation_bot.py`
- `requirements.txt`
- `config.json`
- Folder `models/` with `production_5yr_model.joblib` inside it.

### Step 3: Install Packages & Run
In the Altare Console:
```bash
pip install -r requirements.txt
python live_simulation_bot.py
```

---

## 📱 (Optional) Mobile Telegram Alerts Setup:
In `config.json`:
1. Message `@BotFather` on Telegram to create a free bot and get your `telegram_bot_token`.
2. Message `@userinfobot` to get your `telegram_chat_id`.
3. Put them in `config.json`:
```json
{
  "telegram_bot_token": "123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ",
  "telegram_chat_id": "987654321",
  "p_sweep_threshold": 0.60,
  "risk_per_trade_pct": 0.01,
  "risk_reward_ratio": 2.0
}
```
Now every time the AI detects a sweep, you'll receive a real-time notification on your phone!
