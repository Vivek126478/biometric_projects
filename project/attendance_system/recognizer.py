"""
recognizer.py – Real-time face recognition from video frames.

Uses histogram comparison for simple and effective face matching.
"""

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RECOGNITION_THRESHOLD,
    BOX_COLOR,
    UNKNOWN_COLOR,
    TEXT_COLOR,
)

from attendance_system.face_encoder import detect_faces, extract_face


@dataclass
class RecognitionResult:
    """Result of recognizing a face in a frame."""

    student_id: str
    name: str
    confidence: float
    location: tuple[int, int, int, int]  # (x, y, w, h)

    @property
    def is_known(self) -> bool:
        return self.student_id != "unknown"


class FaceRecognizer:
    """
    Recognizes enrolled students from video frames.

    Uses K-Nearest Neighbors with histogram features for face recognition.
    """

    def __init__(self, students: list[dict]):
        """
        Initialize and train recognizer with enrolled students.

        Args:
            students: List of student dicts with 'student_id', 'name', 'encoding'
        """
        self.student_ids: list[str] = []
        self.names: list[str] = []
        self.label_map: dict[int, str] = {}  # label -> student_id
        
        # Prepare training data
        features: list[np.ndarray] = []
        labels: list[int] = []
        
        for label, s in enumerate(students):
            self.student_ids.append(s["student_id"])
            self.names.append(s["name"])
            self.label_map[label] = s["student_id"]
            
            # Each student has face images stored as encoding
            face_images = s["encoding"]
            
            if isinstance(face_images, list):
                for face_img in face_images:
                    feat = self._extract_features(face_img)
                    features.append(feat)
                    labels.append(label)
            else:
                # Single image
                feat = self._extract_features(face_images)
                features.append(feat)
                labels.append(label)
        
        # Train KNN classifier if we have data
        if features:
            self.classifier = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
            self.classifier.fit(features, labels)
            self._trained = True
            self._features = np.array(features)
            self._labels = np.array(labels)
        else:
            self._trained = False

    def _extract_features(self, face_img: np.ndarray) -> np.ndarray:
        """
        Extract histogram features from a face image.
        
        Args:
            face_img: Grayscale face image (100x100)
            
        Returns:
            Feature vector
        """
        # Compute histogram of the face
        hist = cv2.calcHist([face_img], [0], None, [256], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        
        # Also add flattened and downsampled pixels for spatial info
        small = cv2.resize(face_img, (20, 20)).flatten() / 255.0
        
        # Combine features
        return np.concatenate([hist, small])

    def recognize_frame(self, frame: np.ndarray) -> list[RecognitionResult]:
        """
        Detect and recognize all faces in a frame.

        Args:
            frame: BGR image (OpenCV format)

        Returns:
            List of RecognitionResult for each detected face
        """
        results: list[RecognitionResult] = []

        if not self._trained:
            return results

        # Detect faces
        face_rects = detect_faces(frame)

        if not face_rects:
            return results

        for rect in face_rects:
            result = self._recognize_face(frame, rect)
            results.append(result)

        return results

    def _recognize_face(
        self,
        frame: np.ndarray,
        rect: tuple[int, int, int, int],
    ) -> RecognitionResult:
        """
        Recognize a detected face.

        Args:
            frame: BGR image
            rect: Face bounding box (x, y, w, h)

        Returns:
            RecognitionResult with matched student or 'unknown'
        """
        # Extract and preprocess face
        face = extract_face(frame, rect)
        
        # Extract features
        feat = self._extract_features(face).reshape(1, -1)
        
        # Get prediction and distance
        label = self.classifier.predict(feat)[0]
        distances, _ = self.classifier.kneighbors(feat)
        distance = distances[0][0]
        
        # Lower distance = better match
        # Threshold based on RECOGNITION_THRESHOLD (scaled for this method)
        threshold = RECOGNITION_THRESHOLD * 5  # Scale for histogram distance
        
        if distance < threshold:
            student_id = self.label_map[label]
            idx = self.student_ids.index(student_id)
            name = self.names[idx]
            
            # Convert to percentage (inverse, capped at 100%)
            conf_pct = max(0, min(1, (threshold - distance) / threshold))
            
            return RecognitionResult(
                student_id=student_id,
                name=name,
                confidence=conf_pct,
                location=rect,
            )

        return RecognitionResult(
            student_id="unknown",
            name="Unknown",
            confidence=0.0,
            location=rect,
        )

    @staticmethod
    def annotate(
        frame: np.ndarray,
        results: list[RecognitionResult],
    ) -> np.ndarray:
        """
        Draw recognition results on the frame.

        Args:
            frame: BGR image to annotate
            results: List of recognition results

        Returns:
            Annotated frame copy
        """
        display = frame.copy()

        for r in results:
            x, y, w, h = r.location
            color = BOX_COLOR if r.is_known else UNKNOWN_COLOR

            # Draw rectangle
            cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)

            # Prepare label
            if r.is_known:
                label = f"{r.name} ({r.confidence:.0%})"
            else:
                label = "Unknown"

            # Draw label background
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
            )
            cv2.rectangle(
                display,
                (x, y + h),
                (x + text_width + 6, y + h + text_height + 10),
                color,
                -1,
            )

            # Draw label text
            cv2.putText(
                display,
                label,
                (x + 3, y + h + text_height + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                TEXT_COLOR,
                1,
            )

        return display
