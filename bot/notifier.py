import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from bot.config import (
    EMAIL_ENABLED, SMTP_SERVER, SMTP_PORT,
    SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAIL
)

def send_email(subject: str, body_text: str, body_html: str = None):
    if not EMAIL_ENABLED or not SENDER_EMAIL or not SENDER_PASSWORD or not RECEIVER_EMAIL:
        return False

    try:
        msg = MIMEMultipart("alternative")
        msg["From"] = f"Gold 5M Bot <{SENDER_EMAIL}>"
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject

        msg.attach(MIMEText(body_text, "plain"))
        if body_html:
            msg.attach(MIMEText(body_html, "html"))

        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=10) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
        return True
    except Exception as e:
        print(f"[WARN] Failed to send email alert: {e}")
        return False

def notify_trade_opened(trade: dict):
    t_type = trade["type"]
    entry = trade["entry_price"]
    sl = trade["stop_loss"]
    tp = trade["take_profit"]
    risk = trade["risk_amount"]
    lots = trade.get("lot_size", 0.01)
    time_str = trade["entry_time"]

    icon = "🟢" if t_type == "BUY" else "🔴"
    subject = f"{icon} [Gold Bot] NEW {t_type} ORDER OPENED @ ${entry:.2f}"

    text = f"""--- GOLD 5M BOT ALERT ---
New Trade Opened!

Type: {t_type}
Entry Price: ${entry:.2f}
Stop Loss: ${sl:.2f}
Take Profit: ${tp:.2f} (1:2 R:R)
Risk Amount: ${risk:.2f} (5% Capital)
Lot Size: {lots} Lots
Time: {time_str} UTC

Strategy: 9/20 EMA Retest + 3-Bar Breakout
Host: console.altare.gg
"""

    html = f"""
    <html>
      <body style="font-family: Arial, sans-serif; background-color: #0f172a; color: #f8fafc; padding: 20px;">
        <div style="max-width: 500px; margin: auto; background-color: #1e293b; border-radius: 10px; padding: 25px; border: 1px solid #334155;">
          <h2 style="color: {'#22c55e' if t_type == 'BUY' else '#ef4444'}; margin-top: 0;">
            {icon} New {t_type} Order Opened
          </h2>
          <table style="width: 100%; border-collapse: collapse; color: #cbd5e1; font-size: 15px;">
            <tr><td style="padding: 8px 0; color: #94a3b8;">Symbol:</td><td style="font-weight: bold; color: #f8fafc;">XAUUSD (Gold)</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Entry Price:</td><td style="font-weight: bold; color: #38bdf8;">${entry:.2f}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Stop Loss:</td><td style="font-weight: bold; color: #f87171;">${sl:.2f}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Take Profit:</td><td style="font-weight: bold; color: #4ade80;">${tp:.2f} (+2.0R)</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Risk Amount:</td><td style="font-weight: bold;">${risk:.2f} (5% Capital)</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Estimated Size:</td><td>{lots} Lots</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Execution Time:</td><td>{time_str} UTC</td></tr>
          </table>
          <hr style="border-color: #334155; margin: 20px 0;">
          <p style="font-size: 12px; color: #64748b; margin-bottom: 0;">Running 24/7 on Altare Cloud Platform.</p>
        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html)

def notify_trade_closed(trade: dict):
    outcome = trade["outcome"]
    t_type = trade["type"]
    entry = trade["entry_price"]
    exit_p = trade["exit_price"]
    pnl = trade["pnl_dollars"]
    pnl_r = trade["pnl_r"]
    cap = trade["capital_after"]
    time_str = trade["exit_time"]

    is_win = (outcome == "WIN")
    icon = "🎯" if is_win else "❌"
    subject = f"{icon} [Gold Bot] TRADE {outcome}: {pnl:+.2f} USD ({pnl_r})"

    text = f"""--- GOLD 5M BOT ALERT ---
Trade Closed: {outcome}!

Type: {t_type}
Entry Price: ${entry:.2f}
Exit Price: ${exit_p:.2f}
Result: {outcome}
Net PnL: {pnl:+.2f} USD ({pnl_r})
Current Capital: ${cap:.2f}
Exit Time: {time_str} UTC

Strategy: 9/20 EMA Retest + 3-Bar Breakout
Host: console.altare.gg
"""

    html = f"""
    <html>
      <body style="font-family: Arial, sans-serif; background-color: #0f172a; color: #f8fafc; padding: 20px;">
        <div style="max-width: 500px; margin: auto; background-color: #1e293b; border-radius: 10px; padding: 25px; border: 1px solid #334155;">
          <h2 style="color: {'#22c55e' if is_win else '#ef4444'}; margin-top: 0;">
            {icon} Trade Closed: {outcome}
          </h2>
          <div style="background-color: {'#14532d' if is_win else '#7f1d1d'}; padding: 15px; border-radius: 8px; text-align: center; margin-bottom: 20px;">
            <span style="font-size: 26px; font-weight: bold; color: {'#4ade80' if is_win else '#fca5a5'};">
              {pnl:+.2f} USD ({pnl_r})
            </span>
          </div>
          <table style="width: 100%; border-collapse: collapse; color: #cbd5e1; font-size: 15px;">
            <tr><td style="padding: 8px 0; color: #94a3b8;">Order Type:</td><td style="font-weight: bold;">{t_type}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Entry Price:</td><td>${entry:.2f}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Exit Price:</td><td>${exit_p:.2f}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">New Balance:</td><td style="font-weight: bold; color: #38bdf8;">${cap:.2f}</td></tr>
            <tr><td style="padding: 8px 0; color: #94a3b8;">Exit Time:</td><td>{time_str} UTC</td></tr>
          </table>
          <hr style="border-color: #334155; margin: 20px 0;">
          <p style="font-size: 12px; color: #64748b; margin-bottom: 0;">Running 24/7 on Altare Cloud Platform.</p>
        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html)

def notify_bot_started(capital: float, risk_pct: float):
    subject = "🚀 [Gold 5M Bot] Live Cloud Simulation Started"
    text = f"""--- GOLD 5M BOT STATUS ---
Bot is now LIVE and scanning 5-Minute Gold candles on console.altare.gg!

Initial Capital: ${capital:.2f}
Risk Per Trade: {risk_pct}% (${capital * (risk_pct/100):.2f})
Target R:R: 1:2.0 Fixed
Notifications: Active (aykaa2023@gmail.com)
"""
    return send_email(subject, text)
