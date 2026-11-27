# Gold (XAUUSD) 5-Minute EMA Simulation Trading Bot

Automated paper-trading / simulation bot built for **XAUUSD (Gold)** on the **5-Minute timeframe**.

## Strategy Rules
- **Trend Filter:** 9 EMA vs 20 EMA
- **Pattern:**
  - **BUY (GRG):** 9 EMA > 20 EMA, Candle 1 Green, Candle 2 Red (retest near 9 EMA), Candle 3 Green closing above BOTH previous candle highs.
  - **SELL (RGR):** 9 EMA < 20 EMA, Candle 1 Red, Candle 2 Green (retest near 9 EMA), Candle 3 Red closing below BOTH previous candle lows.
- **Stop Loss:** 3 candles ke extreme point se **$2.0 buffer**.
- **Take Profit:** **Strict 1:2.0 Risk-to-Reward**.
- **Execution Cost:** $0.30/oz realistic broker spread automatically deducted.

## Risk & Position Sizing
- **Starting Capital:** $100.00
- **Risk Per Trade:** 5.0% of Capital ($5.00 on $100, dynamic compounding)
- **Lot Size Formula:** `Risk Amount ($) / (SL Points * 100)`

---

## How to Run

### 1. Check Current Status & Balance
```bash
python bot/run_simulation_bot.py --status
```

### 2. Run a Single Check (Test Run)
```bash
python bot/run_simulation_bot.py --check-once
```

### 3. Run Live Continuous Simulation (Polling Loop)
```bash
python bot/run_simulation_bot.py --loop
```
*Yeh market ko continuous live monitor karega aur har 5-minute candle close hone par trade evaluate karega.*

### 4. Reset Simulation back to $100
```bash
python bot/run_simulation_bot.py --reset
```

---

## Output Files
- **State File:** `bot/simulation_state.json` (Tracks balance, active open trade, wins/losses)
- **Trade Log CSV:** `bot/simulation_trades.csv` (Records every executed simulation trade with entry, SL, TP, PnL, and ROI)
