"""
Member 4: Model Evaluation & Face Recognition
=============================================
Matches the team notebook (Members 1-3):
  images 100x100 grayscale /255  ->  HOG(9, 8x8, 2x2) + LBP hist(10 bins)
  ->  StandardScaler (feature_scaler.pkl)  ->  PCA (pca_model.pkl)  ->  model

Files read (same folder as the notebook):
  X_test_final.npy, y_test_final.npy
  knn.pkl, svm.pkl, decision_tree.pkl, random_forest.pkl, logistic_regression.pkl
  feature_scaler.pkl, pca_model.pkl
  label_names.pkl        (optional but needed for real names - see notebook cell 0)
  X_test_images.npy      (optional, only for the lighting/robustness test)
Files written:
  reports/metrics_comparison.csv, reports/confusion_matrix_*.png,
  reports/comparison_chart.png, reports/robustness_results.csv,
  best_model.pkl, recognition_config.json
"""
import json
from pathlib import Path

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

# ----------------------------------------------------------------- CONFIG
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "artifacts"
MODEL_DIR = BASE / "artifacts"
REPORT_DIR = BASE / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL_FILES = {
    "KNN": "knn.pkl",
    "SVM": "svm.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Logistic Regression": "logistic_regression.pkl",
}
IMG_SIZE = (100, 100)          # same as Member 1
DEFAULT_UNKNOWN_THRESHOLD = 0.50


# ------------------------------------------- same pipeline as Members 1 & 2
def preprocess_face(img):
    """Any face image (BGR uint8 from OpenCV, gray uint8, or gray float 0-1)
    -> gray float64 in [0,1] with shape 100x100 (like Member 1)."""
    img = np.asarray(img)
    if img.ndim == 3:                                   # color (OpenCV = BGR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = np.array(Image.fromarray(rgb).resize(IMG_SIZE))   # PIL, as in notebook
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return gray / 255.0
    if img.dtype == np.uint8 or img.max() > 1.0:
        img = img / 255.0
    if img.shape != IMG_SIZE:
        img = cv2.resize(img.astype(np.float32), IMG_SIZE)
    return img.astype(np.float64)


def extract_features_single(gray01):
    """Exactly Member 2's extract_features for ONE image -> 1D vector."""
    img = (gray01 * 255).astype(np.uint8)
    h = hog(img, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm="L2-Hys")
    lbp = local_binary_pattern(img, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11),
                               range=(0, 10), density=True)
    return np.concatenate([h, lbp_hist])


# ------------------------------------------------------------- helpers
def load_label_names(n_classes=None):
    p = MODEL_DIR / "label_names.pkl"
    if p.exists():
        return list(joblib.load(p))
    return [f"Person_{i}" for i in range(n_classes or 0)]


def predict_with_confidence(model, X):
    """(predicted labels, confidence 0-1) for any sklearn classifier.
    SVC without probability=True falls back to softmax over decision scores."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
    else:
        d = model.decision_function(X)
        d = d if d.ndim > 1 else np.stack([-d, d], axis=1)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        proba = e / e.sum(axis=1, keepdims=True)
    return model.classes_[proba.argmax(axis=1)], proba.max(axis=1)


def calibrate_threshold(model, X, y, keep=0.90):
    """Confidence cutoff that still accepts `keep` of correctly-recognized known faces."""
    pred, conf = predict_with_confidence(model, X)
    ok = conf[pred == y]
    if len(ok) == 0:
        return DEFAULT_UNKNOWN_THRESHOLD
    return float(min(max(np.quantile(ok, 1 - keep), 0.20), 0.95))


# ------------------------------------------------------------- evaluation
def evaluate_all(show=True):
    X_test = np.load(DATA_DIR / "X_test_final.npy")
    y_test = np.load(DATA_DIR / "y_test_final.npy")
    names = load_label_names(len(np.unique(y_test)))

    rows, models = [], {}
    for name, fname in MODEL_FILES.items():
        model = joblib.load(MODEL_DIR / fname)
        models[name] = model
        y_pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-Macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        })

        # confusion matrix (readable even with ~60 classes)
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        n = len(model.classes_)
        fig, ax = plt.subplots(figsize=(max(7, n * 0.35), max(6, n * 0.35)))
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Confusion Matrix - {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        if n <= 30:
            lab = [names[c] if c < len(names) else str(c) for c in model.classes_]
            ax.set_xticks(range(n)); ax.set_xticklabels(lab, rotation=90)
            ax.set_yticks(range(n)); ax.set_yticklabels(lab)
            for i in range(n):
                for j in range(n):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    df = (pd.DataFrame(rows)
          .sort_values(["F1-Score", "Accuracy"], ascending=False)
          .reset_index(drop=True))
    df.to_csv(REPORT_DIR / "metrics_comparison.csv", index=False)

    ax = df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]].plot.bar(
        figsize=(10, 5), ylim=(0, 1.05), rot=20)
    ax.set_title("Model Comparison")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "comparison_chart.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    best = df.iloc[0]["Model"]
    best_model = models[best]
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
    thr = calibrate_threshold(best_model, X_test, y_test)
    (MODEL_DIR / "recognition_config.json").write_text(
        json.dumps({"best_model": best, "unknown_threshold": thr}, indent=2))
    print(f"\nBest model: {best}   |   Unknown threshold: {thr:.3f}")
    return df


# ----------------------------------------------------- recognition module
class FaceRecognizer:
    """For Member 5:
        rec = FaceRecognizer()
        name, conf = rec.recognize(face_crop_bgr)
        results = rec.recognize_frame(frame_bgr, draw=True)
    name == "Unknown" when confidence < threshold."""

    def __init__(self, threshold=None):
        self.model = joblib.load(MODEL_DIR / "best_model.pkl")
        self.scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")
        self.pca = joblib.load(MODEL_DIR / "pca_model.pkl")
        self.names = load_label_names(len(self.model.classes_))
        cfg_path = MODEL_DIR / "recognition_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.threshold = threshold if threshold is not None else cfg.get(
            "unknown_threshold", DEFAULT_UNKNOWN_THRESHOLD)
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.detector.empty():             # fallback cascade bundled with scikit-image
            try:
                from skimage import data as _sk
                self.detector = cv2.CascadeClassifier(_sk.lbp_frontal_face_cascade_filename())
            except Exception:
                pass

    def _to_pca_space(self, face_img):
        feats = extract_features_single(preprocess_face(face_img)).reshape(1, -1)
        return self.pca.transform(self.scaler.transform(feats))

    def recognize(self, face_img):
        pred, conf = predict_with_confidence(self.model, self._to_pca_space(face_img))
        conf = float(conf[0])
        if conf < self.threshold:
            return "Unknown", conf
        label = int(pred[0])
        return (self.names[label] if label < len(self.names) else str(label)), conf

    def detect_faces(self, frame_bgr):
        if self.detector.empty():
            raise RuntimeError("Haar cascade not found - reinstall opencv-python")
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        return self.detector.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

    def recognize_frame(self, frame_bgr, draw=False, margin=0.6):
        """LFW training images contain forehead/hair/background around the face,
        while Haar boxes are tight, so each box is enlarged by `margin`."""
        H, W = frame_bgr.shape[:2]
        out = []
        for (x, y, w, h) in self.detect_faces(frame_bgr):
            dx, dy = int(w * margin / 2), int(h * margin / 2)
            x0, y0 = max(0, x - dx), max(0, y - dy)
            x1, y1 = min(W, x + w + dx), min(H, y + h + dy)
            name, conf = self.recognize(frame_bgr[y0:y1, x0:x1])
            out.append({"name": name, "confidence": conf, "box": (x, y, w, h)})
            if draw:
                color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame_bgr, f"{name} {conf:.2f}", (x, max(15, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out


# -------------------------------------------------- robustness / lighting
def _shadow(img):
    return np.clip(img * np.linspace(0.3, 1.0, img.shape[1])[None, :], 0, 1)

CONDITIONS = {
    "Original": lambda im: im,
    "Dark (x0.5)": lambda im: np.clip(im * 0.5, 0, 1),
    "Bright (x1.5)": lambda im: np.clip(im * 1.5, 0, 1),
    "Low contrast": lambda im: np.clip((im - im.mean()) * 0.5 + im.mean(), 0, 1),
    "High contrast": lambda im: np.clip((im - im.mean()) * 1.6 + im.mean(), 0, 1),
    "Gamma 0.6": lambda im: im ** 0.6,
    "Gamma 1.8": lambda im: im ** 1.8,
    "Side shadow": _shadow,
    "Gaussian noise": lambda im: np.clip(im + np.random.normal(0, 0.05, im.shape), 0, 1),
    "Blur": lambda im: cv2.GaussianBlur(im, (5, 5), 0),
}


def robustness_test(show=True):
    """Best model accuracy under simulated lighting / quality changes.
    Needs X_test_images.npy = X_test (normalized 100x100 images) from Member 1."""
    imgs = np.load(DATA_DIR / "X_test_images.npy")
    y = np.load(DATA_DIR / "y_test_final.npy")
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")
    pca = joblib.load(MODEL_DIR / "pca_model.pkl")
    thr = json.loads((MODEL_DIR / "recognition_config.json").read_text())["unknown_threshold"]
    np.random.seed(42)

    rows = []
    for cond, fn in CONDITIONS.items():
        F = np.stack([extract_features_single(fn(im.astype(np.float64))) for im in imgs])
        pred, conf = predict_with_confidence(model, pca.transform(scaler.transform(F)))
        rows.append({"Condition": cond,
                     "Accuracy": accuracy_score(y, pred),
                     "Marked Unknown %": 100 * float((conf < thr).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "robustness_results.csv", index=False)

    ax = df.set_index("Condition")["Accuracy"].plot.barh(figsize=(8, 5), xlim=(0, 1))
    ax.set_title("Best model accuracy under different conditions")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "robustness_chart.png", dpi=150)
    if show:
        plt.show()
    plt.close()
    return df
