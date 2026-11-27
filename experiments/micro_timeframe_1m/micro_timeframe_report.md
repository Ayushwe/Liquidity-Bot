# 🔬 Multi-Timeframe Micro Scalping Experiment (15M + 5M + 1M)

> **Status:** Experimental Sandbox (Current 1H/15M production model untouched)
> **Asset:** Gold (XAUUSD) | **Testing Window:** May - Jun 2024 (2 Months Out-Of-Sample)
> **Architecture:** 15M Macro Structure + 5M Intermediate Momentum + 1M Entry Execution

## 1. Quantitative Performance Comparison: 1M Scalping vs 1H/15M Swing

| Dimension | Current 1H / 15M Model | Experimental 1M / 5M / 15M Model |
| :--- | :--- | :--- |
| **Execution Timeframe** | 1-Hour (1H) / 15-Minute | 1-Minute (1M) Ultra-Fast |
| **Trade Frequency** | ~35-38 trades / month (~1-2/day) | **~1322 trades / month (~66.1/day)** |
| **Win Rate** | **53.90%** (1H) | **60.72%** (1M) |
| **Test ROC-AUC** | 0.6898 | 0.6083 |
| **Average Target Move (ATR)** | ~$14.50 | ~$0.70 |
| **Spread Friction ($0.50)** | **~3.4% of target** (Negligible) | **~71.6% of target** (Very Heavy Drag) |
| **Total Spread Paid (2 mos)** | ~$38.00 | **$1,322.50** |

## 2. Key Findings & Empirical Insights

1. **Signal Volume Explosion:** 1M timeframe par trades ki frequency **10x se 15x badh jati hai** (~1322 trades/month).
2. **The Spread / Friction Trap:** Gold ka \$0.50 spread 1H chart par sirf 3.4% hota hai, lekin 1M chart par average move hi \$1.50-\$2.00 ka hota hai, jisme se **71.6% sirf broker spread me chala jata hai**.
3. **Predictive Edge (ROC-AUC 0.6083):** Model 1M par bhi micro wicks aur 15M trend context ke sath statistical edge capture karta hai, lekin high transaction frequency ki wajah se broker commissions/spreads net returns ko erode karte hain.

## 3. Top Predictive Features on 1M

- `velocity_3b`: 32.5%
- `body_ratio`: 14.9%
- `vol_15m`: 9.4%
- `mom_5m`: 8.3%
- `atr_5m`: 7.9%
- `atr_15m`: 7.3%
- `trend_15m`: 7.1%
- `vol_5m`: 5.7%
- `atr_1m`: 3.4%
- `upper_wick`: 2.8%
- `lower_wick`: 0.7%
