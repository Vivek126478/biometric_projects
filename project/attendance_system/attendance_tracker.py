"""
attendance_tracker.py – Track recognized students during a session.

Manages marking students as present and avoiding duplicate marks.
"""

from attendance_system.database import Database


class AttendanceTracker:
    """
    Tracks which students have been marked present during a session.

    Prevents duplicate attendance marks and provides session statistics.
    """

    def __init__(self, db: Database, session_id: int):
        """
        Initialize tracker for a specific session.

        Args:
            db: Database connection
            session_id: ID of the current attendance session
        """
        self.db = db
        self.session_id = session_id
        self._marked: set[str] = set()  # Student IDs already marked

    def process(self, student_id: str) -> bool:
        """
        Process a recognized student.

        Args:
            student_id: ID of the recognized student

        Returns:
            True if newly marked, False if already marked or unknown
        """
        # Skip unknown faces
        if student_id == "unknown":
            return False

        # Skip if already marked this session
        if student_id in self._marked:
            return False

        # Mark attendance in database
        newly_marked = self.db.mark_attendance(self.session_id, student_id)

        if newly_marked:
            self._marked.add(student_id)
            return True

        return False

    def get_marked_count(self) -> int:
        """Get number of students marked present."""
        return len(self._marked)

    def get_marked_ids(self) -> set[str]:
        """Get set of student IDs marked present."""
        return self._marked.copy()

    def is_marked(self, student_id: str) -> bool:
        """Check if a student is already marked present."""
        return student_id in self._marked
