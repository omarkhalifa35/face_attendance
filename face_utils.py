"""Face detection helpers shared by registration and attendance (Member 5)."""
import cv2
import numpy as np


def get_detector():
    """Haar cascade from OpenCV; falls back to the LBP cascade bundled with scikit-image."""
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if det.empty():
        try:
            from skimage import data
            det = cv2.CascadeClassifier(data.lbp_frontal_face_cascade_filename())
        except Exception:
            pass
    return det


def decode_image(file_bytes):
    """Uploaded / camera bytes -> BGR numpy array (or None)."""
    arr = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def detect_faces(frame_bgr, detector):
    if detector is None or detector.empty():
        raise RuntimeError("Face detector not available - reinstall opencv-python")
    gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
    boxes = detector.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
    return [tuple(int(v) for v in b) for b in boxes]


def largest_face(boxes):
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None


def crop_with_margin(frame_bgr, box, margin=0.6):
    """The training faces (LFW) include hair/background, so crops are widened by `margin`."""
    H, W = frame_bgr.shape[:2]
    x, y, w, h = box
    dx, dy = int(w * margin / 2), int(h * margin / 2)
    return frame_bgr[max(0, y - dy):min(H, y + h + dy), max(0, x - dx):min(W, x + w + dx)]
