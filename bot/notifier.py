import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
import pandas as pd

from bot.config import (
    EMAIL_ENABLED, SMTP_SERVER, SMTP_PORT,
    SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAIL, TRADES_CSV
)
from bot.excel_export import export_trades_to_excel

def send_email(subject: str, body_text: str, body_html: str = None, attachment_path: str = None) -> bool:
    if not EMAIL_ENABLED or not SENDER_EMAIL or not SENDER_PASSWORD or not RECEIVER_EMAIL:
        return False

    try:
        msg = MIMEMultipart("mixed")
        msg["From"] = f"Gold 5M Trading Bot <{SENDER_EMAIL}>"
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject

        # Alternative part for text/html
        alt_part = MIMEMultipart("alternative")
        alt_part.attach(MIMEText(body_text, "plain", "utf-8"))
        if body_html:
            alt_part.attach(MIMEText(body_html, "html", "utf-8"))
        msg.attach(alt_part)

        # Attachment part
        if attachment_path and os.path.exists(attachment_path):
            with open(attachment_path, "rb") as f:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(f.read())
            encoders.encode_base64(part)
            filename = os.path.basename(attachment_path)
            part.add_header("Content-Disposition", f'attachment; filename="{filename}"')
            msg.attach(part)

        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=12) as server:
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
    subject = f"{icon} [Gold 5M Bot] NEW {t_type} ORDER OPENED @ ${entry:.2f}"

    text = f"""--- GOLD 5M BOT ALERT ---
New Trade Opened!

Order Type: {t_type}
Entry Price: ${entry:.2f}
Stop Loss: ${sl:.2f}
Take Profit: ${tp:.2f} (1:2 R:R)
Risk Amount: ${risk:.2f} (5% Capital)
Lot Size: {lots} Lots
Execution Time: {time_str} UTC

Strategy: 9/20 EMA Retest + 3-Bar Breakout
Host: console.altare.gg
"""

    html = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #0b0f19; color: #f1f5f9; padding: 25px; margin: 0;">
        <div style="max-width: 520px; margin: auto; background-color: #1e293b; border-radius: 12px; padding: 28px; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
          <div style="border-bottom: 1px solid #334155; padding-bottom: 15px; margin-bottom: 20px;">
            <span style="background-color: {'#166534' if t_type == 'BUY' else '#991b1b'}; color: {'#4ade80' if t_type == 'BUY' else '#fca5a5'}; padding: 4px 10px; border-radius: 6px; font-weight: bold; font-size: 13px;">{t_type} SIGNAL</span>
            <h2 style="color: {'#22c55e' if t_type == 'BUY' else '#ef4444'}; margin: 12px 0 0 0; font-size: 22px;">
              {icon} New Position Opened @ ${entry:.2f}
            </h2>
          </div>
          <table style="width: 100%; border-collapse: collapse; font-size: 15px;">
            <tr><td style="padding: 9px 0; color: #94a3b8;">Asset:</td><td style="font-weight: bold; color: #f8fafc; text-align: right;">Gold (XAUUSD) 5M</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Entry Price:</td><td style="font-weight: bold; color: #38bdf8; text-align: right;">${entry:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Stop Loss:</td><td style="font-weight: bold; color: #f87171; text-align: right;">${sl:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Take Profit (1:2):</td><td style="font-weight: bold; color: #4ade80; text-align: right;">${tp:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Capital Risk:</td><td style="font-weight: bold; color: #f8fafc; text-align: right;">${risk:.2f} (5.0%)</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Estimated Lots:</td><td style="color: #f8fafc; text-align: right;">{lots} Lots</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Time (UTC):</td><td style="color: #cbd5e1; text-align: right;">{time_str}</td></tr>
          </table>
          <div style="background-color: #0f172a; border-radius: 8px; padding: 12px; margin-top: 20px; font-size: 12px; color: #64748b; text-align: center;">
            Strategy: 9/20 EMA Breakout · 1:2 R:R · Live on console.altare.gg
          </div>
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
    subject = f"{icon} [Gold 5M Bot] TRADE {outcome}: {pnl:+.2f} USD ({pnl_r}) | Balance: ${cap:.2f}"

    # Export latest Excel file
    excel_path = export_trades_to_excel()

    text = f"""--- GOLD 5M BOT ALERT ---
Trade Closed: {outcome}!

Order Type: {t_type}
Entry Price: ${entry:.2f}
Exit Price: ${exit_p:.2f}
Result: {outcome}
Net PnL: {pnl:+.2f} USD ({pnl_r})
New Balance: ${cap:.2f}
Exit Time: {time_str} UTC

Attached: trades_history.xlsx (Complete trade history spreadsheet)
"""

    html = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #0b0f19; color: #f1f5f9; padding: 25px; margin: 0;">
        <div style="max-width: 520px; margin: auto; background-color: #1e293b; border-radius: 12px; padding: 28px; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
          <div style="border-bottom: 1px solid #334155; padding-bottom: 15px; margin-bottom: 20px; text-align: center;">
            <h2 style="color: {'#22c55e' if is_win else '#ef4444'}; margin: 0 0 10px 0; font-size: 24px;">
              {icon} Trade {outcome}
            </h2>
            <div style="display: inline-block; background-color: {'#14532d' if is_win else '#7f1d1d'}; padding: 12px 24px; border-radius: 8px; border: 1px solid {'#22c55e' if is_win else '#ef4444'};">
              <span style="font-size: 28px; font-weight: bold; color: {'#4ade80' if is_win else '#fca5a5'};">
                {pnl:+.2f} USD ({pnl_r})
              </span>
            </div>
          </div>
          <table style="width: 100%; border-collapse: collapse; font-size: 15px;">
            <tr><td style="padding: 9px 0; color: #94a3b8;">Order Type:</td><td style="font-weight: bold; color: #f8fafc; text-align: right;">{t_type}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Entry Price:</td><td style="color: #f8fafc; text-align: right;">${entry:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Exit Price:</td><td style="color: #f8fafc; text-align: right;">${exit_p:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">New Account Capital:</td><td style="font-weight: bold; color: #38bdf8; font-size: 17px; text-align: right;">${cap:.2f}</td></tr>
            <tr><td style="padding: 9px 0; color: #94a3b8;">Exit Time (UTC):</td><td style="color: #cbd5e1; text-align: right;">{time_str}</td></tr>
          </table>
          <div style="background-color: #0f172a; border-radius: 8px; padding: 12px; margin-top: 20px; font-size: 13px; color: #38bdf8; text-align: center;">
            📎 <b>trades_history.xlsx</b> attached below with complete updated trades.
          </div>
        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html, attachment_path=excel_path)

def notify_daily_summary(date_str: str, current_capital: float, start_capital_day: float = None):
    """
    Generates and sends the comprehensive Day-End Daily Summary Email with:
    - Daily PnL ($ and %)
    - Daily R Multiple
    - Total Trades, Wins, Losses, Win Rate
    - Embedded HTML table of today's trades
    - Attached complete trades Excel spreadsheet
    """
    today_trades = []
    total_pnl = 0.0
    wins = 0
    losses = 0

    if os.path.exists(TRADES_CSV) and os.path.getsize(TRADES_CSV) > 0:
        try:
            df = pd.read_csv(TRADES_CSV)
            # Filter trades matching date_str in exit_time
            df['exit_date'] = df['exit_time'].astype(str).str[:10]
            day_df = df[df['exit_date'] == date_str]
            today_trades = day_df.to_dict("records")
            total_pnl = round(float(day_df['pnl_dollars'].sum()), 2)
            wins = int((day_df['outcome'] == "WIN").sum())
            losses = int((day_df['outcome'] == "LOSS").sum())
        except Exception as e:
            print(f"[WARN] Error reading trades CSV for daily summary: {e}")

    tot_trades = len(today_trades)
    win_rate = round((wins / tot_trades * 100), 1) if tot_trades > 0 else 0.0
    net_r = (wins * 2.0) - losses

    is_green = total_pnl >= 0
    icon = "📈" if is_green else "📉"
    subject = f"{icon} [Gold 5M Bot] DAILY SUMMARY ({date_str}): {total_pnl:+.2f} USD ({net_r:+.1f}R) | Capital: ${current_capital:.2f}"

    # Build HTML table of today's trades
    table_rows_html = ""
    if today_trades:
        for t in today_trades:
            is_w = (t['outcome'] == "WIN")
            bg = "#14532d" if is_w else "#7f1d1d"
            txt_color = "#4ade80" if is_w else "#fca5a5"
            table_rows_html += f"""
            <tr style="border-bottom: 1px solid #334155; font-size: 13px;">
              <td style="padding: 8px 6px; color: #cbd5e1;">#{t['trade_id']}</td>
              <td style="padding: 8px 6px; color: #cbd5e1;">{str(t['exit_time'])[11:16]}</td>
              <td style="padding: 8px 6px; font-weight: bold; color: {'#38bdf8' if t['type']=='BUY' else '#f59e0b'};">{t['type']}</td>
              <td style="padding: 8px 6px; color: #cbd5e1;">${float(t['entry_price']):.1f}</td>
              <td style="padding: 8px 6px; color: #cbd5e1;">${float(t['exit_price']):.1f}</td>
              <td style="padding: 8px 6px; font-weight: bold; color: {txt_color};">{float(t['pnl_dollars']):+.2f}</td>
              <td style="padding: 8px 6px; text-align: center;"><span style="background-color: {bg}; color: {txt_color}; padding: 2px 6px; border-radius: 4px; font-size: 11px;">{t['outcome']}</span></td>
            </tr>
            """
    else:
        table_rows_html = """
        <tr>
          <td colspan="7" style="text-align: center; padding: 20px; color: #94a3b8; font-style: italic;">
            No trades were closed on this day.
          </td>
        </tr>
        """

    excel_path = export_trades_to_excel()

    text = f"""--- GOLD 5M BOT DAILY SUMMARY ---
Date: {date_str}

Today's Net PnL: {total_pnl:+.2f} USD ({net_r:+.1f}R)
Today's Trades: {tot_trades} (Wins: {wins}, Losses: {losses}, Win Rate: {win_rate}%)
Ending Capital: ${current_capital:.2f}

Attached: trades_history.xlsx
"""

    html = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #0b0f19; color: #f1f5f9; padding: 25px; margin: 0;">
        <div style="max-width: 600px; margin: auto; background-color: #1e293b; border-radius: 12px; padding: 28px; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
          
          <div style="border-bottom: 1px solid #334155; padding-bottom: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <div>
                <span style="background-color: #3b82f6; color: #ffffff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;">DAILY PERFORMANCE REPORT</span>
                <h2 style="margin: 8px 0 0 0; font-size: 22px; color: #f8fafc;">Gold (XAUUSD) 5M Bot</h2>
              </div>
              <div style="text-align: right; color: #94a3b8; font-size: 13px;">
                Date: <b style="color: #f8fafc;">{date_str}</b>
              </div>
            </div>
          </div>

          <!-- KPI Cards Grid -->
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 20px;">
            <div style="background-color: {'#14532d' if is_green else '#7f1d1d'}; border: 1px solid {'#22c55e' if is_green else '#ef4444'}; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 12px; color: #cbd5e1; margin-bottom: 4px;">TODAY'S NET PNL</div>
              <div style="font-size: 24px; font-weight: bold; color: {'#4ade80' if is_green else '#fca5a5'};">
                {total_pnl:+.2f} USD
              </div>
              <div style="font-size: 12px; color: #cbd5e1; margin-top: 2px;">{net_r:+.1f}R Return</div>
            </div>
            
            <div style="background-color: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 12px; color: #94a3b8; margin-bottom: 4px;">ENDING ACCOUNT CAPITAL</div>
              <div style="font-size: 24px; font-weight: bold; color: #38bdf8;">
                ${current_capital:.2f}
              </div>
              <div style="font-size: 12px; color: #94a3b8; margin-top: 2px;">{tot_trades} Trades ({win_rate}% Win)</div>
            </div>
          </div>

          <!-- Stats Line -->
          <div style="background-color: #0f172a; border-radius: 8px; padding: 12px; margin-bottom: 25px; border: 1px solid #334155; display: flex; justify-content: space-around; text-align: center; font-size: 13px;">
            <div><span style="color: #94a3b8;">Total:</span> <b>{tot_trades}</b></div>
            <div><span style="color: #94a3b8;">Wins:</span> <b style="color: #4ade80;">{wins}</b></div>
            <div><span style="color: #94a3b8;">Losses:</span> <b style="color: #f87171;">{losses}</b></div>
            <div><span style="color: #94a3b8;">Win Rate:</span> <b>{win_rate}%</b></div>
          </div>

          <!-- Trades Table -->
          <h3 style="font-size: 16px; margin: 0 0 10px 0; color: #e2e8f0;">Today's Executed Trades</h3>
          <table style="width: 100%; border-collapse: collapse; margin-bottom: 20px;">
            <thead>
              <tr style="background-color: #0f172a; border-bottom: 2px solid #334155; text-align: left; font-size: 12px; color: #94a3b8;">
                <th style="padding: 8px 6px;">ID</th>
                <th style="padding: 8px 6px;">Time</th>
                <th style="padding: 8px 6px;">Type</th>
                <th style="padding: 8px 6px;">Entry</th>
                <th style="padding: 8px 6px;">Exit</th>
                <th style="padding: 8px 6px;">PnL ($)</th>
                <th style="padding: 8px 6px; text-align: center;">Result</th>
              </tr>
            </thead>
            <tbody>
              {table_rows_html}
            </tbody>
          </table>

          <div style="background-color: #0f172a; border-radius: 8px; padding: 12px; font-size: 13px; color: #38bdf8; text-align: center; border: 1px solid #334155;">
            📎 <b>trades_history.xlsx</b> attached with full transaction sheet.
          </div>

          <div style="text-align: center; font-size: 11px; color: #64748b; margin-top: 15px;">
            Automated Day-End Report · Powered by Gold 5M Trading System on Altare Cloud
          </div>

        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html, attachment_path=excel_path)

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
