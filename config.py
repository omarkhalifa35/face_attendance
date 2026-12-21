from pathlib import Path

BASE = Path(__file__).resolve().parent
ZIP_PATH = BASE / "data" / "archive.zip"      # the LFW zip (contains people.csv + images)
ARTIFACTS = BASE / "artifacts"                # models, scalers, npy files
REPORTS = BASE / "reports"                    # charts and csv reports
MIN_IMAGES = 20                               # keep people with at least this many images
IMG_SIZE = (100, 100)
TEST_SIZE = 0.2
SEED = 42

ARTIFACTS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# ---------------- Member 5: attendance app ----------------
DB_PATH = BASE / "data" / "attendance.db"
FACES_DIR = BASE / "data" / "student_faces"      # one folder per registered student
APP_MODEL_PATH = ARTIFACTS / "app_model.joblib"  # model trained on the registered students
MIN_PHOTOS = 5                                   # minimum face photos per student
APP_THRESHOLD = 0.60                             # below this confidence -> Unknown
FACES_DIR.mkdir(parents=True, exist_ok=True)
