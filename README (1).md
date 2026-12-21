# 🎓 Smart Face Recognition Attendance System

A Machine Learning–based attendance system that **detects and recognizes students' faces from a camera and records their attendance automatically**. It combines classical computer vision (HOG + LBP features, PCA) with five ML classifiers, and a **Streamlit** web app backed by a **SQLite** database.

> Built by a team of 5 as a university project: data preparation → feature extraction → model training → evaluation → final application.

---

## ✨ What the project does

- 📷 Takes a photo (camera or upload) or a **live webcam feed** and finds every face in it.
- 🧠 Recognizes each face and matches it to a registered student; faces that don't match are labelled **Unknown** and are never recorded.
- 🗓️ Records attendance **automatically**, once per student per day (duplicates are blocked at the database level).
- 🧑‍🎓 Lets you **register new students** with a few face photos and retrain the model from the app.
- 📊 Shows attendance **history** and generates **attendance / absence reports** (exportable to CSV).
- 🔬 Compares five ML algorithms and tests the best one under different lighting and image-quality conditions.

---

## 🖼️ Screenshots

### Dashboard
Overview of registered students, who is present or absent today, model status and the last 7 days.

![Dashboard](screenshots/01_dashboard.png)

### Student registration
Add a student with a code, a name and several face photos (camera or upload). Only photos with a detectable face are kept.

![Register student](screenshots/02_register_student.png)

### Model training
Train the recognition model on the registered students and see the evaluation results of the ML team.

![Model training](screenshots/03_model_training.png)

### Taking attendance
A recognized student is marked present automatically, with the confidence score.

![Attendance recognized](screenshots/04_attendance_recognized.png)

### Duplicate and unknown faces
A student already marked today is not recorded twice, and unknown faces are rejected.

| Duplicate blocked | Unknown face |
|---|---|
| ![Duplicate](screenshots/05_duplicate_blocked.png) | ![Unknown](screenshots/06_unknown_face.png) |

### Attendance history
Filter by date range and student, and download the records as CSV.

![History](screenshots/07_history.png)

### Reports
Daily present / absent lists and a per-student summary for any period.

| Daily report | Period summary |
|---|---|
| ![Daily report](screenshots/08_report_daily.png) | ![Summary](screenshots/09_report_summary.png) |

---

## 🧬 How it works

```
Camera / image
      │
      ▼
Face detection (OpenCV cascade) ──► crop the face
      │
      ▼
Preprocessing: resize 100×100 → grayscale → normalize (0–1)
      │
      ▼
Features: HOG (shape/edges) + LBP histogram (texture)
      │
      ▼
StandardScaler → PCA (keeps 95% of the variance)
      │
      ▼
Classifier ──► name + confidence
      │
      ├─ confidence below threshold  → "Unknown"  (not recorded)
      └─ recognized student          → saved in SQLite (one record per day)
```

### The ML pipeline

| Stage | What is done |
|---|---|
| **Data** | LFW (Labeled Faces in the Wild). Only people with at least 20 images are kept, then split into train / test (80 / 20, stratified). |
| **Features** | HOG (9 orientations, 8×8 cells, 2×2 blocks) concatenated with a uniform LBP histogram. |
| **Dimensionality reduction** | StandardScaler followed by PCA keeping 95% of the variance. |
| **Models** | KNN, SVM, Decision Tree, Random Forest and Logistic Regression, each tuned with GridSearchCV (3-fold stratified, macro F1). |
| **Evaluation** | Accuracy, Precision, Recall, F1-score, a confusion matrix per model and a comparison chart. The best model is picked by weighted F1. |
| **Unknown detection** | A confidence threshold calibrated on the test set (it keeps about 90% of correctly recognized known faces). |
| **Robustness test** | The best model is evaluated on test images made darker, brighter, lower contrast, shadowed, noisy and blurred. |

### Evaluation charts

| Model comparison | Robustness to lighting |
|---|---|
| ![Comparison](screenshots/comparison_chart.png) | ![Robustness](screenshots/robustness_chart.png) |

| Images per person | PCA dimensions |
|---|---|
| ![Distribution](screenshots/images_distribution.png) | ![PCA](screenshots/pca_dimensions.png) |

### How the app recognizes the real students
The pre-trained LFW models know celebrities, not your classmates. So when students are registered, the app trains a model **with the same pipeline** (same preprocessing, HOG + LBP, scaler, PCA) on their registration photos. Faces of people who are not students form an **Unknown** class, which is what makes unknown-face rejection work.

---

## 🗂️ Project structure

```
face_attendance/
├── config.py                          # paths and settings
├── step1_prepare_data.py              # Member 1 – analysis, preprocessing, split
├── step2_extract_features.py          # Member 2 – HOG, LBP, scaler, PCA
├── step3_train_models.py              # Member 3 – 5 models + hyper-parameter tuning
├── step4_evaluate.py                  # Member 4 – evaluation, comparison, tests
├── member4_evaluation_recognition.py  # Member 4 – metrics + FaceRecognizer module
├── run_all.py                         # runs steps 1–4
├── database.py                        # Member 5 – SQLite + reports
├── face_utils.py                      # face detection and cropping helpers
├── student_model.py                   # Member 5 – model for registered students
├── app.py                             # Member 5 – Streamlit application
└── screenshots/                       # images used in this README
```

### Database

| Table | Columns |
|---|---|
| `students` | id, student_code (unique), name, created_at |
| `attendance` | id, student_id → students, date, time, confidence, method — **UNIQUE(student_id, date)** |

---

## 👥 Team

| Member | Responsibility |
|---|---|
| **Member 1** | Dataset analysis and preprocessing |
| **Member 2** | Feature extraction (HOG, LBP) and PCA |
| **Member 3** | Training and tuning the ML models |
| **Member 4** | Evaluation, model comparison, face recognition and Unknown detection |
| **Member 5** | Streamlit application and attendance database |

---

## ⚠️ Limitations

- Accuracy depends on the quality of the registration photos: clear, front-facing, with varied angles and lighting.
- Unknown-face detection improves when photos of non-students are added as *Unknown* samples.
- Classical features (HOG + LBP) are lighter than deep-learning embeddings but less robust to large pose and lighting changes.
- Face photos and attendance data are personal data and are intentionally **not** included in this repository.

## 🛠️ Built with

Python · OpenCV · scikit-learn · scikit-image · Streamlit · SQLite · pandas · matplotlib
