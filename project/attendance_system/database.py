"""
database.py – SQLite database operations for attendance tracking.

Tables:
- students: Enrolled student info and face encodings
- sessions: Attendance sessions (lectures, classes)
- attendance: Records linking students to sessions
"""

import sqlite3
import pickle
import os
from datetime import date, datetime
from typing import Any, Optional
import numpy as np

# Import config from parent directory
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH


class Database:
    """SQLite database manager for the attendance system."""

    def __init__(self, db_path: str = DATABASE_PATH):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()

        # Students table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT DEFAULT '',
                face_encoding BLOB NOT NULL,
                enrolled_date TEXT NOT NULL
            )
        """)

        # Sessions table (lectures, classes)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                subject TEXT DEFAULT 'General',
                date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT
            )
        """)

        # Attendance records
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                student_id TEXT NOT NULL,
                marked_time TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                FOREIGN KEY (student_id) REFERENCES students(student_id),
                UNIQUE(session_id, student_id)
            )
        """)

        self.conn.commit()

    # -------------------------------------------------------------------------
    # Student operations
    # -------------------------------------------------------------------------

    def add_student(
        self,
        student_id: str,
        name: str,
        email: str,
        encoding: np.ndarray,
    ) -> None:
        """Add or update a student with their face encoding."""
        cursor = self.conn.cursor()
        encoding_blob = pickle.dumps(encoding)
        today = date.today().isoformat()

        cursor.execute("""
            INSERT OR REPLACE INTO students (student_id, name, email, face_encoding, enrolled_date)
            VALUES (?, ?, ?, ?, ?)
        """, (student_id, name, email, encoding_blob, today))

        self.conn.commit()

    def get_student(self, student_id: str) -> Optional[dict]:
        """Get a student by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
        row = cursor.fetchone()

        if row:
            return self._row_to_student_dict(row)
        return None

    def get_all_students(self) -> list[dict]:
        """Get all enrolled students with their face encodings."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM students ORDER BY name")
        return [self._row_to_student_dict(row) for row in cursor.fetchall()]

    def delete_student(self, student_id: str) -> bool:
        """Remove a student from the database."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        self.conn.commit()
        return cursor.rowcount > 0

    def _row_to_student_dict(self, row: sqlite3.Row) -> dict:
        """Convert a database row to a student dictionary."""
        return {
            "student_id": row["student_id"],
            "name": row["name"],
            "email": row["email"],
            "encoding": pickle.loads(row["face_encoding"]),
            "enrolled_date": row["enrolled_date"],
        }

    # -------------------------------------------------------------------------
    # Session operations
    # -------------------------------------------------------------------------

    def create_session(self, name: str, subject: str = "General") -> int:
        """Create a new attendance session and return its ID."""
        cursor = self.conn.cursor()
        now = datetime.now()

        cursor.execute("""
            INSERT INTO sessions (name, subject, date, start_time)
            VALUES (?, ?, ?, ?)
        """, (name, subject, now.date().isoformat(), now.strftime("%H:%M:%S")))

        self.conn.commit()
        return cursor.lastrowid

    def end_session(self, session_id: int) -> None:
        """Mark session as ended with current timestamp."""
        cursor = self.conn.cursor()
        end_time = datetime.now().strftime("%H:%M:%S")

        cursor.execute("""
            UPDATE sessions SET end_time = ? WHERE session_id = ?
        """, (end_time, session_id))

        self.conn.commit()

    def get_session(self, session_id: int) -> Optional[dict]:
        """Get session details by ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        row = cursor.fetchone()

        if row:
            return dict(row)
        return None

    def get_sessions(self, date_filter: Optional[str] = None) -> list[tuple]:
        """Get all sessions, optionally filtered by date."""
        cursor = self.conn.cursor()

        if date_filter:
            cursor.execute("""
                SELECT session_id, name, subject, date, start_time, end_time
                FROM sessions WHERE date = ? ORDER BY date DESC, start_time DESC
            """, (date_filter,))
        else:
            cursor.execute("""
                SELECT session_id, name, subject, date, start_time, end_time
                FROM sessions ORDER BY date DESC, start_time DESC
            """)

        return cursor.fetchall()

    # -------------------------------------------------------------------------
    # Attendance operations
    # -------------------------------------------------------------------------

    def mark_attendance(self, session_id: int, student_id: str) -> bool:
        """
        Mark a student as present for a session.
        Returns True if newly marked, False if already marked.
        """
        cursor = self.conn.cursor()
        marked_time = datetime.now().strftime("%H:%M:%S")

        try:
            cursor.execute("""
                INSERT INTO attendance (session_id, student_id, marked_time)
                VALUES (?, ?, ?)
            """, (session_id, student_id, marked_time))
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            # Already marked
            return False

    def get_attendance(
        self,
        session_id: Optional[int] = None,
        date_filter: Optional[str] = None,
    ) -> list[dict]:
        """Get attendance records with student names."""
        cursor = self.conn.cursor()

        query = """
            SELECT 
                a.id, a.session_id, a.student_id, a.marked_time,
                s.name as student_name, s.email,
                sess.name as session_name, sess.subject, sess.date
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            JOIN sessions sess ON a.session_id = sess.session_id
        """
        params: list = []

        if session_id:
            query += " WHERE a.session_id = ?"
            params.append(session_id)
        elif date_filter:
            query += " WHERE sess.date = ?"
            params.append(date_filter)

        query += " ORDER BY sess.date DESC, a.marked_time"

        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def get_session_attendance_count(self, session_id: int) -> int:
        """Get number of students marked present for a session."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM attendance WHERE session_id = ?",
            (session_id,),
        )
        return cursor.fetchone()[0]

    def get_absent_students(self, session_id: int) -> list[dict]:
        """Get students who were NOT marked present for a session."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT student_id, name, email
            FROM students
            WHERE student_id NOT IN (
                SELECT student_id FROM attendance WHERE session_id = ?
            )
            ORDER BY name
        """, (session_id,))
        return [dict(row) for row in cursor.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self.conn.close()
