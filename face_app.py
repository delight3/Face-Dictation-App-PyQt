import sys
import os
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np


try:
    from PyQt6.QtWidgets import (
        QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
    )
    from PyQt6.QtGui import QImage, QPixmap, QFont
    from PyQt6.QtCore import QTimer
except ImportError:
    from PyQt5.QtWidgets import (
        QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
    )
    from PyQt5.QtGui import QImage, QPixmap, QFont
    from PyQt5.QtCore import QTimer

# Configure Logging 
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants 
KNOWN_FACES_DIR: str = "known_faces"
CAMERA_INDEX: int = 0
FRAME_SCALE: float = 0.25
TIMER_INTERVAL_MS: int = 30
FACE_DISTANCE_THRESHOLD: float = 70


class DNNFaceRecognizer:
    """Face recognition using OpenCV LBPH recognizer."""

    def __init__(self) -> None:
        """Initialize the DNN face recognizer."""
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.labels_dict: dict[int, str] = {}
        self.label_counter = 0
        self.face_cascade = self._load_detector()
        self.is_trained = False

    def _load_detector(self) -> cv2.CascadeClassifier:
        """Load the face detector cascade."""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            logger.error("Failed to load face detector")
        return detector

    def train_recognizer(self, faces_dir: Path) -> bool:
        """Train the recognizer with known faces from directory structure."""
        try:
            all_faces = []
            all_labels = []

            # Handle both flat directory (loose images) and nested (person folders)
            subdirs = list(faces_dir.iterdir())

            # Check if we have subdirectories with faces
            has_subdirs = any(d.is_dir() for d in subdirs)

            if has_subdirs:
                # Nested structure: known_faces/person_name/*.jpg
                for person_path in sorted(faces_dir.iterdir()):
                    if not person_path.is_dir():
                        continue

                    person_name = person_path.name
                    label = self.label_counter
                    self.labels_dict[label] = person_name
                    self.label_counter += 1

                    face_count = 0
                    for img_path in person_path.glob("*"):
                        if img_path.suffix.lower() not in (".jpg", ".png", ".jpeg"):
                            continue

                        if self._process_image(img_path, label, all_faces, all_labels):
                            face_count += 1

                    if face_count > 0:
                        logger.info(
                            f"Trained '{person_name}' with {face_count} images")
            else:
                # Flat structure: known_faces/*.jpg (use filename as name)
                for img_path in faces_dir.glob("*"):
                    if img_path.suffix.lower() not in (".jpg", ".png", ".jpeg"):
                        continue

                    person_name = img_path.stem
                    if person_name not in [n for n in self.labels_dict.values()]:
                        label = self.label_counter
                        self.labels_dict[label] = person_name
                        self.label_counter += 1
                    else:
                        label = [k for k, v in self.labels_dict.items()
                                 if v == person_name][0]

                    self._process_image(img_path, label, all_faces, all_labels)

            if len(all_faces) > 0:
                self.face_recognizer.train(all_faces, np.array(all_labels))
                self.is_trained = True
                logger.info(
                    f"Recognizer trained with {len(all_faces)} faces total")
                return True
            else:
                logger.warning("No valid training data found")
                return False

        except Exception as e:
            logger.error(f"Error training recognizer: {e}")
            return False

    def _process_image(self, img_path: Path, label: int, faces_list: list, labels_list: list) -> bool:
        """Process a single image and add to training data."""
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                return False

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

            if len(faces) == 0:
                logger.debug(f"No face in {img_path.name}")
                return False

            # Use largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))
            face_roi = cv2.equalizeHist(face_roi)

            faces_list.append(face_roi)
            labels_list.append(label)
            return True
        except Exception as e:
            logger.warning(f"Error processing {img_path.name}: {e}")
            return False

    def recognize_face(self, image: np.ndarray, face_box: tuple) -> str:
        """Recognize a face and return name."""
        if not self.is_trained:
            return "Unknown"

        x, y, w, h = face_box
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (200, 200))
        face_roi = cv2.equalizeHist(face_roi)

        try:
            label, distance = self.face_recognizer.predict(face_roi)

            if label in self.labels_dict:
                name = self.labels_dict[label]
                if distance < FACE_DISTANCE_THRESHOLD:
                    return name

            return "Unknown"
        except Exception as e:
            logger.debug(f"Recognition error: {e}")
            return "Unknown"

    def detect_faces(self, image: np.ndarray) -> list:
        """Detect faces in image using Haar Cascade."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 1.1, 4, minSize=(30, 30))
        return faces


class FaceRecognitionApp(QWidget):
    """Face recognition application with PyQt GUI using OpenCV DNN."""

    def __init__(self) -> None:
        """Initialize the face recognition application."""
        super().__init__()
        self.setWindowTitle("Face Detection & Recognition (DNN)")
        self.setGeometry(100, 100, 600, 400)

        # Initialize recognizer
        self.recognizer = DNNFaceRecognizer()
        self._train_recognizer()

        # UI Elements
        self.image_label = QLabel()
        self.image_label.setFixedSize(600, 300)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px solid #444;
                background-image: url('known_faces/sarah.jpg');
                background-repeat: no-repeat;
                background-position: center;
                background-color: #000;
            }
        """)

        self.start_btn = QPushButton("Start Camera")
        self.snap_btn = QPushButton("📸 Take Snapshot")
        self.stop_btn = QPushButton("Stop Camera")

        for btn in [self.start_btn, self.snap_btn, self.stop_btn]:
            btn.setStyleSheet(
                "padding: 10px; font-size: 16px; background-color: #0b5ed7; color: white; border-radius: 5px;")
            btn.setFont(QFont("Arial", 12))

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.snap_btn)
        layout.addWidget(self.stop_btn)
        self.setLayout(layout)
        self.setStyleSheet("background-color: #1e1e1e;")

        # Events
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.snap_btn.clicked.connect(self.take_snapshot)

        # Camera & Timer
        self.cap: cv2.VideoCapture | None = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def _train_recognizer(self) -> None:
        """Train the recognizer with known faces."""
        faces_dir = Path(KNOWN_FACES_DIR)
        if not faces_dir.exists():
            logger.warning(
                f"Directory {KNOWN_FACES_DIR} not found. Creating...")
            faces_dir.mkdir(exist_ok=True)
            return

        if not self.recognizer.train_recognizer(faces_dir):
            logger.warning("Failed to train recognizer")

    def start_camera(self) -> None:
        """Start the camera feed."""
        if self.cap is not None:
            logger.warning("Camera already running")
            return
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            logger.error("Failed to open camera")
            self.cap = None
            return
        self.image_label.setStyleSheet(
            "border: 2px solid #444; background-color: #000;")
        self.timer.start(TIMER_INTERVAL_MS)
        logger.info("Camera started")

    def stop_camera(self) -> None:
        """Stop the camera feed."""
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.image_label.clear()
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px solid #444;
                background-image: url('known_faces/sarah.jpg');
                background-repeat: no-repeat;
                background-position: center;
                background-color: #000;
            }
        """)
        logger.info("Camera stopped")

    def take_snapshot(self) -> None:
        """Capture and save a snapshot."""
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if ret:
            filename, _ = QFileDialog.getSaveFileName(
                self, "Save Snapshot", "", "Images (*.png *.jpg *.bmp)"
            )
            if filename:
                cv2.imwrite(filename, frame)
                logger.info(f"Snapshot saved: {filename}")

    def update_frame(self) -> None:
        """Update the displayed frame with face recognition."""
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret:
            logger.debug("Failed to read frame")
            return

        try:
            # Detect faces
            faces = self.recognizer.detect_faces(frame)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            for (x, y, w, h) in faces:
                # Recognize face
                name = self.recognizer.recognize_face(frame, (x, y, w, h))

                # Color: green for known, red for unknown
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(rgb_frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(rgb_frame, name, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            # Display image
            self._display_image(rgb_frame)
        except Exception as e:
            logger.error(f"Error processing frame: {e}")

    def _display_image(self, image: np.ndarray) -> None:
        """Display image in the label widget."""
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qt_image = QImage(image.data, w, h,
                          bytes_per_line, QImage.Format.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

    def closeEvent(self, event: Any) -> None:
        """Handle window close event."""
        self.stop_camera()
        event.accept()


def main() -> int:
    """Main entry point for the application."""
    try:
        app = QApplication(sys.argv)
        window = FaceRecognitionApp()
        window.show()
        return app.exec() if hasattr(app, 'exec') else app.exec_()
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
