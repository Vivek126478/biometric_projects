# Automated Video-Based Attendance System

A minimal but effective attendance system using face recognition to automatically detect and identify students from video/camera feed.

## Features

- **Face Enrollment** - Register students via webcam or image folder
- **Live Attendance** - Real-time face recognition from camera or video file
- **Automatic Tracking** - Prevents duplicate attendance marks
- **Report Generation** - Export attendance to CSV/Excel

## Installation

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

That's it! No additional setup required.

## Usage

### 1. Enroll Students

**Using webcam (captures multiple angles):**
```bash
python main.py enroll --id S001 --name "Alice Smith"
```

**Using existing photos:**
```bash
python main.py enroll --id S002 --name "Bob Jones" --image-dir photos/bob
```

### 2. Run Attendance Session

**Live camera:**
```bash
python main.py attend --session "Lecture 01" --subject "Mathematics"
```

**From video file:**
```bash
python main.py attend --video recordings/class.mp4 --session "Lecture 01"
```

Press **Q** to end the session.

### 3. View Reports

**Generate attendance report:**
```bash
python main.py report
python main.py report --date 2024-01-15
```

**List enrolled students:**
```bash
python main.py list
```

**View sessions:**
```bash
python main.py sessions
```

## Project Structure

```
bio_project/
├── main.py                      # CLI entry point
├── config.py                    # Configuration constants
├── requirements.txt             # Python dependencies
├── attendance.db                # SQLite database (auto-created)
├── reports/                     # Generated reports (auto-created)
└── attendance_system/
    ├── __init__.py
    ├── database.py              # SQLite operations
    ├── face_encoder.py          # Face encoding for enrollment
    ├── recognizer.py            # Real-time face recognition
    ├── attendance_tracker.py    # Session attendance tracking
    └── report_generator.py      # CSV/Excel report generation
```

## Configuration

Edit `config.py` to adjust:

- `RECOGNITION_THRESHOLD` - Lower = stricter matching (default: 80, range: 50-100)
- `FRAME_SKIP` - Process every Nth frame for performance (default: 5)
- `FACE_CONFIDENCE_THRESHOLD` - Minimum detection confidence (default: 0.7)

## How It Works

1. **Enrollment**: Captures multiple face images using Haar Cascade detection
2. **Recognition**: Uses LBPH (Local Binary Patterns Histograms) to match faces
3. **Tracking**: First recognition marks attendance; duplicates are ignored
4. **Reports**: Exports session data with present/absent student lists

## Tips

- Enroll students from multiple angles for better recognition
- Good lighting improves accuracy significantly
- Adjust `RECOGNITION_THRESHOLD` if getting false positives/negatives (lower = stricter)
- Use `FRAME_SKIP` to balance performance vs responsiveness
