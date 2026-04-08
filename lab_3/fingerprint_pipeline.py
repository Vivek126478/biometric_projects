import json
import sqlite3
from pathlib import Path
import cv2 # type: ignore
import mysql.connector # type: ignore
import numpy as np # type: ignore
from mysql.connector import Error # type: ignore
from skimage.morphology import thin # type: ignore


BASE_DIR = Path(__file__).resolve().parent
FINGERPRINTS_DIR = BASE_DIR / "fingerprints"
SQLITE_DB_PATH = BASE_DIR / "lab3_fingerprints.db"

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "Vivek@1264",
    "database": "biometrics_lab3",
}


def db_connect(include_database=True):
    config = dict(DB_CONFIG)
    if not include_database:
        config.pop("database", None)
    return mysql.connector.connect(**config)


def ensure_database_exists():
    conn = db_connect(include_database=False)
    try:
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
        conn.commit()
    finally:
        conn.close()


def ensure_table_exists():
    ensure_database_exists()
    conn = db_connect()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS fingerprints (
                FingerprintID VARCHAR(64) PRIMARY KEY,
                SubjectID VARCHAR(64) NOT NULL,
                ImagePath VARCHAR(255) NOT NULL,
                Template LONGTEXT NOT NULL,
                MinutiaeCount INT NOT NULL,
                CreatedAt TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY unique_image_path (ImagePath)
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def ensure_sqlite_table_exists(sqlite_db_path=SQLITE_DB_PATH):
    conn = sqlite3.connect(sqlite_db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS fingerprints (
                fingerprint_id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                image_path TEXT NOT NULL UNIQUE,
                template_json TEXT NOT NULL,
                minutiae_count INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def load_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image not found: {image_path}")

    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return binary


def hilditch_thinning(binary_image):
    normalized = binary_image // 255
    thinned = thin(normalized)
    return (thinned * 255).astype(np.uint8)


def crossing_number(thinned_image):
    minutiae = []
    height, width = thinned_image.shape

    for row in range(1, height - 1):
        for column in range(1, width - 1):
            if thinned_image[row, column] != 255:
                continue

            neighbors = [
                thinned_image[row - 1, column],
                thinned_image[row - 1, column + 1],
                thinned_image[row, column + 1],
                thinned_image[row + 1, column + 1],
                thinned_image[row + 1, column],
                thinned_image[row + 1, column - 1],
                thinned_image[row, column - 1],
                thinned_image[row - 1, column - 1],
                thinned_image[row - 1, column],
            ]
            neighbors = [1 if value == 255 else 0 for value in neighbors]

            cn_value = sum(
                abs(neighbors[index] - neighbors[index + 1])
                for index in range(8)
            ) // 2

            if cn_value == 1:
                minutiae.append((row, column, "Ridge Ending"))
            elif cn_value == 3:
                minutiae.append((row, column, "Bifurcation"))

    return minutiae


def generate_template(minutiae):
    return [
        {"x": int(row), "y": int(column), "type": minutia_type}
        for row, column, minutia_type in minutiae
    ]


def build_template_record(image_path):
    image_path = Path(image_path)
    fingerprint_id = image_path.stem
    subject_id = image_path.stem.split("_")[0]

    binary_image = load_image(image_path)
    thinned_image = hilditch_thinning(binary_image)
    minutiae = crossing_number(thinned_image)
    template = generate_template(minutiae)

    return {
        "fingerprint_id": fingerprint_id,
        "subject_id": subject_id,
        "image_path": str(image_path.resolve()),
        "template": template,
        "minutiae_count": len(template),
        "binary_image": binary_image,
        "thinned_image": thinned_image,
    }


def store_template(record):
    conn = db_connect()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO fingerprints (
                FingerprintID,
                SubjectID,
                ImagePath,
                Template,
                MinutiaeCount
            )
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                SubjectID = VALUES(SubjectID),
                ImagePath = VALUES(ImagePath),
                Template = VALUES(Template),
                MinutiaeCount = VALUES(MinutiaeCount)
            """,
            (
                record["fingerprint_id"],
                record["subject_id"],
                record["image_path"],
                json.dumps(record["template"]),
                record["minutiae_count"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def store_template_sqlite(record, sqlite_db_path=SQLITE_DB_PATH):
    conn = sqlite3.connect(sqlite_db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO fingerprints (
                fingerprint_id,
                subject_id,
                image_path,
                template_json,
                minutiae_count
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record["fingerprint_id"],
                record["subject_id"],
                record["image_path"],
                json.dumps(record["template"]),
                record["minutiae_count"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def enroll_fingerprints(fingerprints_dir=FINGERPRINTS_DIR):
    ensure_table_exists()
    ensure_sqlite_table_exists()

    fingerprints_dir = Path(fingerprints_dir)
    image_paths = sorted(fingerprints_dir.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No fingerprint images found in {fingerprints_dir}")

    enrolled_records = []
    for image_path in image_paths:
        record = build_template_record(image_path)
        store_template(record)
        store_template_sqlite(record)
        enrolled_records.append(record)

    return enrolled_records


def print_enrollment_summary(records):
    print("Stored fingerprint templates in MySQL and SQLite:")
    for record in records:
        print(
            f"- {record['fingerprint_id']} | subject={record['subject_id']} "
            f"| minutiae={record['minutiae_count']}"
        )
    print(f"SQLite DB: {SQLITE_DB_PATH}")


if __name__ == "__main__":
    try:
        enrolled = enroll_fingerprints()
        print_enrollment_summary(enrolled)
    except Error as exc:
        print(f"Database error: {exc}")
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
