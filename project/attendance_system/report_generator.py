"""
report_generator.py – Generate attendance reports in CSV and Excel formats.
"""

import os
from datetime import date
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import REPORTS_DIR

from attendance_system.database import Database


def ensure_reports_dir() -> Path:
    """Create reports directory if it doesn't exist."""
    reports_path = Path(REPORTS_DIR)
    reports_path.mkdir(exist_ok=True)
    return reports_path


def generate_report(
    db: Database,
    session_id: Optional[int] = None,
    date: Optional[str] = None,
) -> Optional[str]:
    """
    Generate attendance report as CSV file.

    Args:
        db: Database connection
        session_id: Specific session to report (optional)
        date: Filter by date YYYY-MM-DD (optional)

    Returns:
        Path to generated CSV file or None if no data
    """
    records = db.get_attendance(session_id=session_id, date_filter=date)

    if not records:
        return None

    reports_dir = ensure_reports_dir()

    # Determine filename
    if session_id:
        session = db.get_session(session_id)
        filename = f"attendance_{session['name'].replace(' ', '_')}_{session['date']}.csv"
    elif date:
        filename = f"attendance_{date}.csv"
    else:
        filename = f"attendance_all_{date.today().isoformat() if hasattr(date, 'today') else 'export'}.csv"

    filepath = reports_dir / filename

    # Write CSV
    with open(filepath, "w", encoding="utf-8") as f:
        # Header
        f.write("Session,Subject,Date,Student ID,Student Name,Email,Marked Time\n")

        # Data rows
        for r in records:
            f.write(
                f"\"{r['session_name']}\","
                f"\"{r['subject']}\","
                f"{r['date']},"
                f"{r['student_id']},"
                f"\"{r['student_name']}\","
                f"{r.get('email', '')},"
                f"{r['marked_time']}\n"
            )

    print(f"[Report] CSV saved: {filepath}")

    # Try to also create Excel file if openpyxl is available
    try:
        _generate_excel(db, records, session_id, date, reports_dir)
    except ImportError:
        pass  # openpyxl not installed, skip Excel

    return str(filepath)


def _generate_excel(
    db: Database,
    records: list[dict],
    session_id: Optional[int],
    date_filter: Optional[str],
    reports_dir: Path,
) -> None:
    """Generate Excel report with formatting (requires openpyxl)."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError:
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"

    # Header style
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")

    # Headers
    headers = ["Session", "Subject", "Date", "Student ID", "Student Name", "Email", "Marked Time"]
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")

    # Data
    for row, r in enumerate(records, 2):
        ws.cell(row=row, column=1, value=r["session_name"])
        ws.cell(row=row, column=2, value=r["subject"])
        ws.cell(row=row, column=3, value=r["date"])
        ws.cell(row=row, column=4, value=r["student_id"])
        ws.cell(row=row, column=5, value=r["student_name"])
        ws.cell(row=row, column=6, value=r.get("email", ""))
        ws.cell(row=row, column=7, value=r["marked_time"])

    # Adjust column widths
    column_widths = [20, 15, 12, 12, 25, 25, 12]
    for col, width in enumerate(column_widths, 1):
        ws.column_dimensions[chr(64 + col)].width = width

    # Determine filename
    if session_id:
        session = db.get_session(session_id)
        filename = f"attendance_{session['name'].replace(' ', '_')}_{session['date']}.xlsx"
    elif date_filter:
        filename = f"attendance_{date_filter}.xlsx"
    else:
        from datetime import date as date_module
        filename = f"attendance_all_{date_module.today().isoformat()}.xlsx"

    filepath = reports_dir / filename
    wb.save(filepath)
    print(f"[Report] Excel saved: {filepath}")


def print_summary(db: Database, session_id: int) -> None:
    """Print a summary of the session's attendance."""
    session = db.get_session(session_id)
    if not session:
        return

    all_students = db.get_all_students()
    present_count = db.get_session_attendance_count(session_id)
    absent = db.get_absent_students(session_id)

    print(f"\n{'='*50}")
    print(f"  SESSION SUMMARY: {session['name']}")
    print(f"{'='*50}")
    print(f"  Subject : {session['subject']}")
    print(f"  Date    : {session['date']}")
    print(f"  Time    : {session['start_time']} - {session['end_time'] or 'ongoing'}")
    print(f"  Present : {present_count}/{len(all_students)}")
    print(f"  Absent  : {len(absent)}")

    if absent:
        print(f"\n  Absent Students:")
        for s in absent:
            print(f"    - {s['name']} ({s['student_id']})")

    print(f"{'='*50}\n")
