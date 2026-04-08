"""
Configuration constants for the Automated Attendance System.
"""

# Database
DATABASE_PATH = "attendance.db"

# Face Detection (OpenCV DNN)
FACE_CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence for face detection

# Face Recognition (LBPH)
RECOGNITION_THRESHOLD = 80  # Lower = stricter matching (50-100 typical)

# Video Processing
FRAME_SKIP = 5  # Process every Nth frame (performance optimization)
CAMERA_INDEX = 0  # Default camera

# Enrollment
MIN_ENROLLMENT_IMAGES = 3  # Minimum face captures for enrollment
MAX_ENROLLMENT_IMAGES = 10  # Maximum face captures

# Display
WINDOW_NAME = "Attendance System"
BOX_COLOR = (0, 255, 0)  # Green for recognized
UNKNOWN_COLOR = (0, 0, 255)  # Red for unknown
TEXT_COLOR = (255, 255, 255)  # White

# Reports
REPORTS_DIR = "reports"

# Model paths (auto-downloaded if missing)
MODELS_DIR = "models"
