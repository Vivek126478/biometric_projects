"""
face_encoder.py – Face detection and encoding for student enrollment.

Uses OpenCV's Haar Cascade for face detection and stores cropped face images
for LBPH (Local Binary Patterns Histograms) recognition.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    FACE_CONFIDENCE_THRESHOLD,
    CAMERA_INDEX,
    MIN_ENROLLMENT_IMAGES,
)

# Load Haar Cascade for face detection (comes with OpenCV)
_face_cascade = None


def _get_face_cascade():
    """Get or initialize the face cascade detector."""
    global _face_cascade
    if _face_cascade is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)
    return _face_cascade


def detect_faces(image: np.ndarray) -> list[Tuple[int, int, int, int]]:
    """
    Detect faces in an image using Haar Cascade.

    Args:
        image: BGR image (OpenCV format)

    Returns:
        List of (x, y, w, h) tuples for each detected face
    """
    cascade = _get_face_cascade()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    
    return [(x, y, w, h) for (x, y, w, h) in faces]


def extract_face(image: np.ndarray, face_rect: Tuple[int, int, int, int], size: int = 100) -> np.ndarray:
    """
    Extract and normalize a face region from an image.

    Args:
        image: BGR image
        face_rect: (x, y, w, h) bounding box
        size: Output size (square)

    Returns:
        Grayscale face image resized to size x size
    """
    x, y, w, h = face_rect
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = gray[y:y+h, x:x+w]
    face_resized = cv2.resize(face, (size, size))
    return face_resized


def encode_face(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect and extract a face from an image.

    Args:
        image: BGR image (OpenCV format)

    Returns:
        Grayscale face image (100x100) or None if no face found
    """
    faces = detect_faces(image)
    
    if not faces:
        return None

    # Get the largest face
    largest = max(faces, key=lambda f: f[2] * f[3])
    return extract_face(image, largest)


def encode_multiple_faces(images: list[np.ndarray]) -> list[np.ndarray]:
    """
    Extract faces from multiple images.

    Args:
        images: List of BGR images containing the same person's face

    Returns:
        List of grayscale face images

    Raises:
        ValueError: If no faces could be detected in any image
    """
    face_images = []

    for img in images:
        face = encode_face(img)
        if face is not None:
            face_images.append(face)

    if not face_images:
        raise ValueError("No faces detected in any of the provided images.")

    return face_images


def capture_and_encode(
    student_id: str,
    name: str,
    num_images: int = 6,
    camera: int = CAMERA_INDEX,
) -> list[np.ndarray]:
    """
    Capture face images from webcam.

    Args:
        student_id: Student identifier (for display)
        name: Student name (for display)
        num_images: Number of images to capture
        camera: Camera device index

    Returns:
        List of grayscale face images

    Raises:
        RuntimeError: If camera cannot be opened
        ValueError: If not enough faces detected
    """
    cap = cv2.VideoCapture(camera)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}")

    print(f"\n[Capture] Taking {num_images} photos of {name}...")
    print("[Capture] Press SPACE to capture, ESC to cancel.\n")

    captured_images: list[np.ndarray] = []
    window_name = f"Enrollment: {name} ({student_id})"

    try:
        while len(captured_images) < num_images:
            ret, frame = cap.read()
            if not ret:
                continue

            # Detect faces for preview
            faces = detect_faces(frame)
            display = frame.copy()

            # Draw rectangles around detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Status text
            status = f"Captured: {len(captured_images)}/{num_images}"
            if faces:
                status += " | Face detected - Press SPACE"
            else:
                status += " | No face - adjust position"

            cv2.putText(
                display, status,
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
            cv2.putText(
                display, "Press ESC to cancel",
                (10, display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                raise ValueError("Enrollment cancelled by user.")

            if key == ord(" ") and faces:  # SPACE
                captured_images.append(frame.copy())
                print(f"  [{len(captured_images)}/{num_images}] Image captured.")

                # Brief flash feedback
                flash = np.full_like(display, 255)
                cv2.imshow(window_name, flash)
                cv2.waitKey(100)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(captured_images) < MIN_ENROLLMENT_IMAGES:
        raise ValueError(
            f"Need at least {MIN_ENROLLMENT_IMAGES} face images, got {len(captured_images)}."
        )

    return encode_multiple_faces(captured_images)


def encode_from_directory(directory: str) -> list[np.ndarray]:
    """
    Extract faces from images in a directory.

    Args:
        directory: Path to folder containing face images

    Returns:
        List of grayscale face images

    Raises:
        ValueError: If directory doesn't exist or no faces found
    """
    dir_path = Path(directory)

    if not dir_path.exists():
        raise ValueError(f"Directory not found: {directory}")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images: list[np.ndarray] = []

    for file_path in dir_path.iterdir():
        if file_path.suffix.lower() in image_extensions:
            img = cv2.imread(str(file_path))
            if img is not None:
                images.append(img)
                print(f"  Loaded: {file_path.name}")

    if not images:
        raise ValueError(f"No valid images found in {directory}")

    print(f"  Processing {len(images)} image(s)...")
    return encode_multiple_faces(images)

    for file_path in dir_path.iterdir():
        if file_path.suffix.lower() in image_extensions:
            img = cv2.imread(str(file_path))
            if img is not None:
                images.append(img)
                print(f"  Loaded: {file_path.name}")

    if not images:
        raise ValueError(f"No valid images found in {directory}")

    print(f"  Processing {len(images)} image(s)...")
    return encode_multiple_faces(images)
