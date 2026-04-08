"""
main.py – Command-line interface for the Automated Attendance System.

Sub-commands
------------
  enroll   Enroll a new student (camera or image folder)
  attend   Run an attendance session (live camera or video file)
  report   Export attendance data to CSV / Excel
  list     Display all enrolled students
  sessions Show recorded sessions

Usage examples
--------------
  python main.py enroll --id S001 --name "Alice Smith"
  python main.py enroll --id S002 --name "Bob Jones" --image-dir photos/bob
  python main.py attend --session "Lecture 01" --subject "Mathematics"
  python main.py attend --video recordings/class_2024_01_15.mp4
  python main.py report
  python main.py report --date 2024-01-15
  python main.py list
  python main.py sessions
"""

import argparse
import sys
from datetime import date

import cv2

from attendance_system.attendance_tracker import AttendanceTracker
from attendance_system.database import Database
from attendance_system.face_encoder import (
    capture_and_encode,
    encode_from_directory,
)
from attendance_system.recognizer import FaceRecognizer
from attendance_system.report_generator import generate_report, print_summary
from config import FRAME_SKIP


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_enroll(args, db: Database) -> None:
    print(f"\n[Enroll] Student ID : {args.id}")
    print(f"[Enroll] Name       : {args.name}")

    try:
        if args.image_dir:
            print(f"[Enroll] Source     : folder '{args.image_dir}'")
            encoding = encode_from_directory(args.image_dir)
        else:
            print("[Enroll] Source     : live camera")
            encoding = capture_and_encode(args.id, args.name, num_images=6)
    except (ValueError, RuntimeError) as exc:
        print(f"[Enroll] ERROR: {exc}")
        sys.exit(1)

    db.add_student(args.id, args.name, args.email or "", encoding)
    print(f"[Enroll] ✓ '{args.name}' enrolled successfully.\n")


def cmd_attend(args, db: Database) -> None:
    students = db.get_all_students()
    if not students:
        print("[Attend] No students enrolled. Run 'python main.py enroll' first.")
        sys.exit(1)

    session_name = args.session or f"Session_{date.today().isoformat()}"
    subject = args.subject or "General"
    session_id = db.create_session(session_name, subject)

    print(f"\n[Attend] Session  : {session_name}")
    print(f"[Attend] Subject  : {subject}")
    print(f"[Attend] Enrolled : {len(students)} student(s)")
    print("[Attend] Press Q to stop the session.\n")

    recognizer = FaceRecognizer(students)
    tracker = AttendanceTracker(db, session_id)

    source = args.video if args.video else 0
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[Attend] ERROR: Cannot open video source '{source}'.")
        db.end_session(session_id)
        db.close()
        sys.exit(1)

    frame_count = 0
    last_results: list = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Attend] End of video stream.")
                break

            frame_count += 1

            # Process every FRAME_SKIP-th frame for recognition
            if frame_count % FRAME_SKIP == 0:
                last_results = recognizer.recognize_frame(frame)
                for r in last_results:
                    newly_marked = tracker.process(r.student_id)
                    if newly_marked:
                        print(f"  ✓ Present: {r.name} ({r.student_id})")

            # Annotate display frame
            display = FaceRecognizer.annotate(frame, last_results)

            total = len(students)
            present = tracker.get_marked_count()
            cv2.putText(
                display,
                f"{session_name}  |  Present: {present}/{total}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2,
            )
            cv2.putText(
                display, "Press Q to end session",
                (10, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
            )

            cv2.imshow("Attendance System – live", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[Attend] Session stopped by operator.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        db.end_session(session_id)

    print(f"\n[Attend] Session ended. {tracker.get_marked_count()} student(s) marked present.")
    print_summary(db, session_id)
    generate_report(db, session_id=session_id)


def cmd_report(args, db: Database) -> None:
    date_filter = getattr(args, "date", None)
    result = generate_report(db, date=date_filter)
    if result is None:
        print("[Report] Nothing to export.")


def cmd_list(args, db: Database) -> None:
    students = db.get_all_students()
    if not students:
        print("[List] No students enrolled.")
        return

    print(f"\nEnrolled Students ({len(students)} total)")
    print(f"{'─'*60}")
    print(f"  {'ID':<14}  {'Name':<28}  Email")
    print(f"  {'─'*14}  {'─'*28}  {'─'*20}")
    for s in students:
        print(f"  {s['student_id']:<14}  {s['name']:<28}  {s.get('email', '')}")
    print()


def cmd_sessions(args, db: Database) -> None:
    sessions = db.get_sessions()
    if not sessions:
        print("[Sessions] No sessions recorded.")
        return

    print(f"\nRecorded Sessions ({len(sessions)})")
    print(f"{'─'*72}")
    print(f"  {'ID':<5}  {'Name':<22}  {'Subject':<16}  {'Date':<12}  Start    End")
    print(f"  {'─'*5}  {'─'*22}  {'─'*16}  {'─'*12}  {'─'*8}  {'─'*8}")
    for row in sessions:
        sid, sname, subj, sdate, start, end = row
        print(f"  {sid:<5}  {sname:<22}  {subj:<16}  {sdate:<12}  {start:<9}  {end or '—'}")
    print()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Automated Video-Based Attendance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # -- enroll --
    ep = sub.add_parser("enroll", help="Enroll a new student")
    ep.add_argument("--id", required=True, metavar="STUDENT_ID", help="Unique student identifier")
    ep.add_argument("--name", required=True, help="Full name of the student")
    ep.add_argument("--email", default="", help="Email address (optional)")
    ep.add_argument(
        "--image-dir",
        metavar="DIR",
        help="Folder containing face images. Uses webcam if omitted.",
    )

    # -- attend --
    ap = sub.add_parser("attend", help="Run an attendance session")
    ap.add_argument("--video", metavar="FILE", help="Video file path. Uses webcam if omitted.")
    ap.add_argument("--session", metavar="NAME", help="Session label (default: today's date)")
    ap.add_argument("--subject", metavar="SUBJECT", help="Subject / course name")

    # -- report --
    rp = sub.add_parser("report", help="Export attendance to CSV and Excel")
    rp.add_argument("--date", metavar="YYYY-MM-DD", help="Filter by date")

    # -- list --
    sub.add_parser("list", help="List all enrolled students")

    # -- sessions --
    sub.add_parser("sessions", help="Show all recorded sessions")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    db = Database()
    try:
        dispatch = {
            "enroll": cmd_enroll,
            "attend": cmd_attend,
            "report": cmd_report,
            "list": cmd_list,
            "sessions": cmd_sessions,
        }
        dispatch[args.command](args, db)
    finally:
        db.close()


if __name__ == "__main__":
    main()
