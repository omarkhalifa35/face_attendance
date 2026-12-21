"""Train + use the recognition model for the REGISTERED students (Member 5).

Why: the team's best_model.pkl knows LFW celebrities. The attendance system must know the
real students, so we train the same pipeline (HOG+LBP -> scaler -> PCA -> Logistic Regression) on the
students' registration photos. Faces of non-students ("Unknown" class) come from the LFW
faces prepared by Member 1 plus any extra photos added in the app.
"""
import joblib
import numpy as np
import cv2
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from config import ARTIFACTS, APP_MODEL_PATH, APP_THRESHOLD, FACES_DIR, SEED
from face_utils import crop_with_margin, detect_faces, get_detector, largest_face
from member4_evaluation_recognition import (extract_features_single, preprocess_face,
                                            predict_with_confidence)

UNKNOWN = "Unknown"
UNKNOWN_DIR = FACES_DIR / "_unknown"
IMG_EXT = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------- data
def student_dir(code):
    return FACES_DIR / code


def list_images(folder):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT) if folder.exists() else []


def save_face_photo(frame_bgr, folder, index, detector=None):
    """Detect the largest face, save a widened crop. Returns True if saved."""
    detector = detector or get_detector()
    box = largest_face(detect_faces(frame_bgr, detector))
    if box is None:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{index:03d}.jpg"), crop_with_margin(frame_bgr, box))
    return True


def next_index(folder):
    return len(list_images(folder)) + 1


def _augment(gray):
    """original + mirror + darker + brighter."""
    return [gray, np.fliplr(gray), np.clip(gray * 0.8, 0, 1), np.clip(gray * 1.2, 0, 1)]


def _collect(max_unknown_lfw=200):
    """Returns feats, labels, groups (augmented copies share a group id)."""
    feats, labels, groups, g = [], [], [], 0
    def add(gray, label):
        nonlocal g
        for im in _augment(gray):
            feats.append(extract_features_single(im)); labels.append(label); groups.append(g)
        g += 1

    for d in sorted(p for p in FACES_DIR.iterdir() if p.is_dir() and p.name != "_unknown"):
        for p in list_images(d):
            img = cv2.imread(str(p))
            if img is not None:
                add(preprocess_face(img), d.name)

    rng = np.random.default_rng(SEED)
    lfw = ARTIFACTS / "X_train_images.npy"
    if lfw.exists():                                  # prepared by Member 1 (step 1)
        X = np.load(lfw)
        for i in rng.choice(len(X), size=min(max_unknown_lfw, len(X)), replace=False):
            add(preprocess_face(X[i]), UNKNOWN)
    for p in list_images(UNKNOWN_DIR):                # extra "not a student" photos
        img = cv2.imread(str(p))
        if img is not None:
            add(preprocess_face(img), UNKNOWN)
    return np.array(feats), np.array(labels), np.array(groups)


def _fit(X, y):
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=0.95, svd_solver="full").fit(scaler.transform(X))
    model = LogisticRegression(C=10, max_iter=3000, class_weight="balanced",
                               random_state=SEED).fit(pca.transform(scaler.transform(X)), y)
    return scaler, pca, model


# ------------------------------------------------------------ training
def train_student_model():
    """Returns a dict with training info. Raises ValueError with a clear message if impossible."""
    X, y, groups = _collect()
    students = sorted(set(y) - {UNKNOWN})
    if not students:
        raise ValueError("No registered students with photos yet.")
    if len(set(y)) < 2:
        raise ValueError("Need at least 2 classes. Run step1_prepare_data.py (adds Unknown faces) "
                         "or register at least 2 students.")

    # hold-out check on ORIGINAL images (20% of groups per class, never seen in training)
    rng = np.random.default_rng(SEED)
    test_mask = np.zeros(len(y), bool)
    for cls in set(y):
        gs = np.unique(groups[y == cls])
        if len(gs) >= 5:
            test_mask |= np.isin(groups, rng.choice(gs, max(1, len(gs) // 5), replace=False))
    holdout = None
    if test_mask.any():
        # evaluate only the un-augmented image of each held-out group (first of every 4 rows)
        first_of_group = np.zeros(len(y), bool)
        first_of_group[np.unique(groups, return_index=True)[1]] = True
        ev = test_mask & first_of_group
        tr = ~test_mask
        if len(set(y[tr])) >= 2 and ev.any():
            sc, pc, m = _fit(X[tr], y[tr])
            pred = m.predict(pc.transform(sc.transform(X[ev])))
            holdout = float((pred == y[ev]).mean())

    scaler, pca, model = _fit(X, y)
    joblib.dump({"scaler": scaler, "pca": pca, "model": model,
                 "threshold": APP_THRESHOLD, "students": students}, APP_MODEL_PATH)
    return {"students": len(students), "photos": int(len(np.unique(groups))),
            "unknown_samples": int(len(np.unique(groups[y == UNKNOWN]))),
            "holdout_accuracy": holdout}


# ---------------------------------------------------------- recognition
def model_ready():
    return APP_MODEL_PATH.exists()


class AppRecognizer:
    """rec = AppRecognizer();  rec.recognize_frame(frame_bgr)
    -> [{"code": "S001" or None, "confidence": 0.93, "box": (x, y, w, h)}]"""

    def __init__(self, detector=None):
        b = joblib.load(APP_MODEL_PATH)
        self.scaler, self.pca, self.model = b["scaler"], b["pca"], b["model"]
        self.threshold = b.get("threshold", APP_THRESHOLD)
        self.detector = detector or get_detector()

    def recognize_crop(self, crop_bgr):
        f = extract_features_single(preprocess_face(crop_bgr)).reshape(1, -1)
        pred, conf = predict_with_confidence(self.model, self.pca.transform(self.scaler.transform(f)))
        label, conf = str(pred[0]), float(conf[0])
        if label == UNKNOWN or conf < self.threshold:
            return None, conf
        return label, conf

    def recognize_frame(self, frame_bgr, draw=False, names=None):
        out = []
        for box in detect_faces(frame_bgr, self.detector):
            code, conf = self.recognize_crop(crop_with_margin(frame_bgr, box))
            out.append({"code": code, "confidence": conf, "box": box})
            if draw:
                x, y, w, h = box
                text = f"{(names or {}).get(code, code)} {conf:.2f}" if code else f"Unknown {conf:.2f}"
                color = (0, 200, 0) if code else (0, 0, 255)
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame_bgr, text, (x, max(15, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out
