import os
import base64
import smtplib
import requests
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
import pandas as pd

from bot.config import (
    EMAIL_ENABLED, SMTP_SERVER, SMTP_PORT,
    SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAIL, TRADES_CSV, BREVO_API_KEY
)
from bot.excel_export import export_trades_to_excel

def _send_via_brevo(subject: str, body_text: str, body_html: str = None, attachment_path: str = None) -> bool:
    payload = {
        "sender": {"name": "Gold 5M Trading Bot", "email": SENDER_EMAIL},
        "to": [{"email": RECEIVER_EMAIL}],
        "subject": subject,
        "textContent": body_text,
    }
    if body_html:
        payload["htmlContent"] = body_html
    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        payload["attachment"] = [{
            "content": encoded,
            "name": os.path.basename(attachment_path),
        }]

    resp = requests.post(
        "https://api.brevo.com/v3/smtp/email",
        headers={
            "accept": "application/json",
            "api-key": BREVO_API_KEY,
            "content-type": "application/json",
        },
        json=payload,
        timeout=15,
    )
    if 200 <= resp.status_code < 300:
        return True
    print(f"[WARN] Brevo API error ({resp.status_code}): {resp.text}")
    return False

def send_email(subject: str, body_text: str, body_html: str = None, attachment_path: str = None) -> bool:
    if not EMAIL_ENABLED or not SENDER_EMAIL or not RECEIVER_EMAIL:
        return False

    if BREVO_API_KEY:
        try:
            if _send_via_brevo(subject, body_text, body_html, attachment_path):
                return True
        except Exception as e:
            print(f"[WARN] Failed to send email via Brevo: {e}")

    if not SENDER_PASSWORD:
        return False

    try:
        msg = MIMEMultipart("mixed")
        msg["From"] = f"Gold 5M Trading Bot <{SENDER_EMAIL}>"
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject

        alt_part = MIMEMultipart("alternative")
        alt_part.attach(MIMEText(body_text, "plain", "utf-8"))
        if body_html:
            alt_part.attach(MIMEText(body_html, "html", "utf-8"))
        msg.attach(alt_part)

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

def _build_trades_table_html(trades_list):
    if not trades_list:
        return """
        <tr>
          <td colspan="7" style="text-align: center; padding: 20px; color: #94a3b8; font-style: italic;">
            No closed trades today yet.
          </td>
        </tr>
        """
    table_rows = ""
    for t in trades_list:
        is_w = (t['outcome'] == "WIN")
        bg = "#14532d" if is_w else "#7f1d1d"
        txt_color = "#4ade80" if is_w else "#fca5a5"
        table_rows += f"""
        <tr style="border-bottom: 1px solid #334155; font-size: 13px;">
          <td style="padding: 8px 6px; color: #cbd5e1;">#{t.get('trade_id', '-')}</td>
          <td style="padding: 8px 6px; color: #cbd5e1;">{str(t.get('exit_time', ''))[11:16]}</td>
          <td style="padding: 8px 6px; font-weight: bold; color: {'#38bdf8' if t.get('type')=='BUY' else '#f59e0b'};">{t.get('type')}</td>
          <td style="padding: 8px 6px; color: #cbd5e1;">${float(t.get('entry_price', 0)):.1f}</td>
          <td style="padding: 8px 6px; color: #cbd5e1;">${float(t.get('exit_price', 0)):.1f}</td>
          <td style="padding: 8px 6px; font-weight: bold; color: {txt_color};">{float(t.get('pnl_dollars', 0)):+.2f}</td>
          <td style="padding: 8px 6px; text-align: center;"><span style="background-color: {bg}; color: {txt_color}; padding: 2px 6px; border-radius: 4px; font-size: 11px;">{t.get('outcome')}</span></td>
        </tr>
        """
    return table_rows

def notify_hourly_summary(date_str: str, hour_str: str, current_capital: float, open_trade: dict = None):
    """
    EMAIL 1: Hourly Summary Email (Har ghante aayegi):
    - Aaj abhi tak jitne trades ho chuke hain unki summary
    - Net PnL ($ and R), Wins, Losses, Win Rate
    - Active position status (if any)
    - Aaj ke saare trades ki HTML table
    - Attached Excel sheet (trades_history.xlsx)
    """
    today_trades = []
    total_pnl = 0.0
    wins = 0
    losses = 0

    if os.path.exists(TRADES_CSV) and os.path.getsize(TRADES_CSV) > 0:
        try:
            df = pd.read_csv(TRADES_CSV)
            df['exit_date'] = df['exit_time'].astype(str).str[:10]
            day_df = df[df['exit_date'] == date_str]
            today_trades = day_df.to_dict("records")
            total_pnl = round(float(day_df['pnl_dollars'].sum()), 2)
            wins = int((day_df['outcome'] == "WIN").sum())
            losses = int((day_df['outcome'] == "LOSS").sum())
        except Exception as e:
            print(f"[WARN] Error reading trades CSV for hourly summary: {e}")

    tot_trades = len(today_trades)
    win_rate = round((wins / tot_trades * 100), 1) if tot_trades > 0 else 0.0
    net_r = (wins * 2.0) - losses

    is_green = total_pnl >= 0
    icon = "⏱️"
    subject = f"{icon} [Gold 5M Bot] HOURLY UPDATE ({hour_str} UTC): Today PnL {total_pnl:+.2f} USD ({net_r:+.1f}R) | Capital: ${current_capital:.2f}"

    open_pos_html = ""
    if open_trade:
        open_pos_html = f"""
        <div style="background-color: #1e1b4b; border: 1px solid #6366f1; border-radius: 8px; padding: 12px 16px; margin-bottom: 20px;">
          <div style="font-size: 12px; color: #a5b4fc; font-weight: bold; margin-bottom: 4px;">🟢 CURRENT OPEN POSITION ACTIVE</div>
          <div style="color: #f8fafc; font-size: 14px;">
            <b>{open_trade.get('type')}</b> @ ${float(open_trade.get('entry_price', 0)):.2f} | 
            SL: <span style="color: #f87171;">${float(open_trade.get('stop_loss', 0)):.2f}</span> | 
            TP: <span style="color: #4ade80;">${float(open_trade.get('take_profit', 0)):.2f}</span>
          </div>
        </div>
        """
    else:
        open_pos_html = """
        <div style="background-color: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 16px; margin-bottom: 20px; font-size: 13px; color: #94a3b8;">
          ⚪ <b>No Open Position</b> (Bot is scanning 5M candles for next setup).
        </div>
        """

    table_rows_html = _build_trades_table_html(today_trades)
    excel_path = export_trades_to_excel()

    text = f"""--- GOLD 5M BOT HOURLY UPDATE ---
Time: {date_str} {hour_str} UTC

Today's Progress So Far:
- Today's Net PnL: {total_pnl:+.2f} USD ({net_r:+.1f}R)
- Closed Trades Today: {tot_trades} (Wins: {wins}, Losses: {losses}, Win Rate: {win_rate}%)
- Current Capital: ${current_capital:.2f}
- Active Position: {open_trade.get('type', 'None') if open_trade else 'None'}

Attached: trades_history.xlsx (Updated Trade Log)
"""

    html = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #0b0f19; color: #f1f5f9; padding: 25px; margin: 0;">
        <div style="max-width: 600px; margin: auto; background-color: #1e293b; border-radius: 12px; padding: 28px; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
          
          <div style="border-bottom: 1px solid #334155; padding-bottom: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <div>
                <span style="background-color: #6366f1; color: #ffffff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;">HOURLY UPDATE</span>
                <h2 style="margin: 8px 0 0 0; font-size: 22px; color: #f8fafc;">Gold (XAUUSD) 5M Bot</h2>
              </div>
              <div style="text-align: right; color: #94a3b8; font-size: 13px;">
                Time: <b style="color: #f8fafc;">{hour_str} UTC</b><br>
                Date: {date_str}
              </div>
            </div>
          </div>

          {open_pos_html}

          <!-- KPI Cards Grid -->
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 20px;">
            <div style="background-color: {'#14532d' if is_green else '#7f1d1d'}; border: 1px solid {'#22c55e' if is_green else '#ef4444'}; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 11px; color: #cbd5e1; margin-bottom: 4px;">TODAY'S PNL SO FAR</div>
              <div style="font-size: 24px; font-weight: bold; color: {'#4ade80' if is_green else '#fca5a5'};">
                {total_pnl:+.2f} USD
              </div>
              <div style="font-size: 12px; color: #cbd5e1; margin-top: 2px;">{net_r:+.1f}R Return</div>
            </div>
            
            <div style="background-color: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 11px; color: #94a3b8; margin-bottom: 4px;">CURRENT ACCOUNT CAPITAL</div>
              <div style="font-size: 24px; font-weight: bold; color: #38bdf8;">
                ${current_capital:.2f}
              </div>
              <div style="font-size: 12px; color: #94a3b8; margin-top: 2px;">{tot_trades} Trades ({win_rate}% Win)</div>
            </div>
          </div>

          <!-- Trades Table -->
          <h3 style="font-size: 15px; margin: 0 0 10px 0; color: #e2e8f0;">Today's Closed Trades (So Far)</h3>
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
            📎 <b>trades_history.xlsx</b> attached with full updated sheet.
          </div>

          <div style="text-align: center; font-size: 11px; color: #64748b; margin-top: 15px;">
            Hourly Automated Monitor · Live on console.altare.gg
          </div>

        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html, attachment_path=excel_path)

def notify_daily_summary(date_str: str, current_capital: float):
    """
    EMAIL 2: Day-End Closing Summary Email (Rozana din ke aakhir mein):
    - Pura din ka final closing PnL, Win Rate, ROI
    - Niche aaj ke saare trades ki detailed HTML table
    - Attached complete trades Excel spreadsheet
    """
    today_trades = []
    total_pnl = 0.0
    wins = 0
    losses = 0

    if os.path.exists(TRADES_CSV) and os.path.getsize(TRADES_CSV) > 0:
        try:
            df = pd.read_csv(TRADES_CSV)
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
    icon = "📊"
    subject = f"{icon} [Gold 5M Bot] DAY-END CLOSING SUMMARY ({date_str}): {total_pnl:+.2f} USD ({net_r:+.1f}R) | Capital: ${current_capital:.2f}"

    table_rows_html = _build_trades_table_html(today_trades)
    excel_path = export_trades_to_excel()

    text = f"""--- GOLD 5M BOT DAY-END CLOSING SUMMARY ---
Date: {date_str}

Day Closing Results:
- Today's Net PnL: {total_pnl:+.2f} USD ({net_r:+.1f}R)
- Total Trades Today: {tot_trades} (Wins: {wins}, Losses: {losses}, Win Rate: {win_rate}%)
- Ending Account Capital: ${current_capital:.2f}

Attached: trades_history.xlsx (Complete Trade Log)
"""

    html = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #0b0f19; color: #f1f5f9; padding: 25px; margin: 0;">
        <div style="max-width: 600px; margin: auto; background-color: #1e293b; border-radius: 12px; padding: 28px; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
          
          <div style="border-bottom: 1px solid #334155; padding-bottom: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <div>
                <span style="background-color: #3b82f6; color: #ffffff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;">DAY-END FINAL SUMMARY</span>
                <h2 style="margin: 8px 0 0 0; font-size: 22px; color: #f8fafc;">Gold (XAUUSD) 5M Bot</h2>
              </div>
              <div style="text-align: right; color: #94a3b8; font-size: 13px;">
                Date: <b style="color: #f8fafc;">{date_str}</b><br>
                Status: <span style="color: #4ade80;">Market Session Close</span>
              </div>
            </div>
          </div>

          <!-- KPI Cards Grid -->
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 20px;">
            <div style="background-color: {'#14532d' if is_green else '#7f1d1d'}; border: 1px solid {'#22c55e' if is_green else '#ef4444'}; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 11px; color: #cbd5e1; margin-bottom: 4px;">DAY'S FINAL NET PNL</div>
              <div style="font-size: 26px; font-weight: bold; color: {'#4ade80' if is_green else '#fca5a5'};">
                {total_pnl:+.2f} USD
              </div>
              <div style="font-size: 12px; color: #cbd5e1; margin-top: 2px;">{net_r:+.1f}R Return</div>
            </div>
            
            <div style="background-color: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; text-align: center;">
              <div style="font-size: 11px; color: #94a3b8; margin-bottom: 4px;">CLOSING ACCOUNT CAPITAL</div>
              <div style="font-size: 26px; font-weight: bold; color: #38bdf8;">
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
          <h3 style="font-size: 15px; margin: 0 0 10px 0; color: #e2e8f0;">Full Day's Executed Trades</h3>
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
            📎 <b>trades_history.xlsx</b> attached with complete day-end transactions.
          </div>

          <div style="text-align: center; font-size: 11px; color: #64748b; margin-top: 15px;">
            Automated Day-End Closing Report · Powered by Gold 5M Trading System on Altare Cloud
          </div>

        </div>
      </body>
    </html>
    """
    return send_email(subject, text, html, attachment_path=excel_path)

def notify_trade_opened(trade: dict):
    # Also supported for instant notification when user wants
    t_type = trade["type"]
    entry = trade["entry_price"]
    sl = trade["stop_loss"]
    tp = trade["take_profit"]
    risk = trade["risk_amount"]
    lots = trade.get("lot_size", 0.01)
    time_str = trade["entry_time"]
    icon = "🟢" if t_type == "BUY" else "🔴"
    subject = f"{icon} [Gold 5M Bot] NEW {t_type} ORDER OPENED @ ${entry:.2f}"
    text = f"New {t_type} trade opened at ${entry:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f}"
    return send_email(subject, text)

def notify_trade_closed(trade: dict):
    outcome = trade["outcome"]
    pnl = trade["pnl_dollars"]
    pnl_r = trade["pnl_r"]
    cap = trade["capital_after"]
    icon = "🎯" if outcome == "WIN" else "❌"
    subject = f"{icon} [Gold 5M Bot] TRADE {outcome}: {pnl:+.2f} USD ({pnl_r}) | Balance: ${cap:.2f}"
    text = f"Trade closed: {outcome} | PnL: {pnl:+.2f} USD ({pnl_r}) | Balance: ${cap:.2f}"
    excel_path = export_trades_to_excel()
    return send_email(subject, text, attachment_path=excel_path)

def notify_bot_started(capital: float, risk_pct: float):
    subject = "🚀 [Gold 5M Bot] Live Cloud Simulation Started"
    text = f"""--- GOLD 5M BOT STATUS ---
Bot is now LIVE and scanning 5-Minute Gold candles on console.altare.gg!

Initial Capital: ${capital:.2f}
Risk Per Trade: {risk_pct}% (${capital * (risk_pct/100):.2f})
Target R:R: 1:2.0 Fixed
Notifications: Hourly Update + Day-End Summary (aykaa2023@gmail.com)
"""
    return send_email(subject, text)
