import os

# Base directory for the bot
BOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Trading parameters
SYMBOL = "GC=F"                  # Gold COMEX Futures (yfinance fallback ticker)
BINANCE_SYMBOL = "PAXGUSDT"      # Real-time Spot Gold proxy (1 troy oz, zero-delay 5m klines)
BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
TIMEFRAME = "5m"                 # 5-Minute timeframe
INITIAL_CAPITAL = 100.00         # Starting capital ($100)
RISK_PERCENT = 5.0               # 5% Capital Risk per trade ($5 on $100)
RR_RATIO = 2.0                   # Fixed 1:2.0 Risk-to-Reward

# Technical indicators
EMA_FAST = 9
EMA_SLOW = 20
ATR_PERIOD = 14

# Execution and buffer settings
SL_BUFFER = 2.0                  # $2.0 buffer beyond 3-candle extreme
SPREAD_COST = 0.30               # $0.30 per oz realistic broker spread
MIN_SL_POINTS = 0.50             # Minimum SL distance to avoid noise
MAX_SL_POINTS = 25.0             # Maximum SL distance to avoid giant wide bars

# File paths
STATE_FILE = os.path.join(BOT_DIR, "simulation_state.json")
TRADES_CSV = os.path.join(BOT_DIR, "simulation_trades.csv")
LOG_FILE = os.path.join(BOT_DIR, "simulation_bot.log")

# Email Notification Settings
EMAIL_ENABLED = True
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "ayushsahuas00@gmail.com")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD", "ssktyxxujeaechup")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL", "aykaa2023@gmail.com")
BREVO_API_KEY = os.getenv("BREVO_API_KEY", "")
