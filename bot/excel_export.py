import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from bot.config import TRADES_CSV, BOT_DIR

EXCEL_FILE = os.path.join(BOT_DIR, "trades_history.xlsx")

def export_trades_to_excel(csv_path=TRADES_CSV, out_path=EXCEL_FILE) -> str:
    """
    Reads the trades CSV and converts it to a professionally styled Excel file.
    Returns the path to the generated Excel file.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Gold Simulation Trades"

    # Header styling
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1")
    )

    # Win / Loss row fills
    win_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")  # light green
    loss_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid") # light red

    headers = [
        "Trade ID", "Entry Time (UTC)", "Exit Time (UTC)", "Type",
        "Entry ($)", "Exit ($)", "Stop Loss ($)", "Take Profit ($)",
        "Risk ($)", "PnL ($)", "PnL (R)", "Account Balance ($)", "Outcome"
    ]

    ws.append(headers)
    for col_num in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_num)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center
        cell.border = thin_border
    ws.row_dimensions[1].height = 26

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df = pd.read_csv(csv_path)
            for r_idx, row in df.iterrows():
                outcome = str(row.get("outcome", ""))
                is_win = (outcome == "WIN")
                current_fill = win_fill if is_win else loss_fill

                row_data = [
                    int(row.get("trade_id", r_idx + 1)),
                    str(row.get("entry_time", "")),
                    str(row.get("exit_time", "")),
                    str(row.get("type", "")),
                    f"{float(row.get('entry_price', 0)):.2f}",
                    f"{float(row.get('exit_price', 0)):.2f}",
                    f"{float(row.get('stop_loss', 0)):.2f}",
                    f"{float(row.get('take_profit', 0)):.2f}",
                    f"${float(row.get('risk_amount', 0)):.2f}",
                    f"{float(row.get('pnl_dollars', 0)):+.2f}",
                    str(row.get("pnl_r", "")),
                    f"${float(row.get('capital_after', 0)):.2f}",
                    outcome
                ]
                ws.append(row_data)
                row_num = ws.max_row
                ws.row_dimensions[row_num].height = 20

                for c_idx in range(1, len(row_data) + 1):
                    cell = ws.cell(row=row_num, column=c_idx)
                    cell.fill = current_fill
                    cell.border = thin_border
                    if c_idx in [1, 4, 11, 13]:
                        cell.alignment = align_center
                    elif c_idx in [2, 3]:
                        cell.alignment = align_left
                    else:
                        cell.alignment = align_right
        except Exception as e:
            print(f"[WARN] Error parsing CSV for Excel: {e}")

    # Auto-fit column widths
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = max(max_len + 3, 12)

    wb.save(out_path)
    return out_path
