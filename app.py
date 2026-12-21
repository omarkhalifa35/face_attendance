"""Smart Face Recognition Attendance System - Streamlit app (Member 5).
Run:  streamlit run app.py
"""
import shutil
import time
from datetime import date, datetime, timedelta

import cv2
import pandas as pd
import streamlit as st

import database as db
from config import APP_MODEL_PATH, FACES_DIR, MIN_PHOTOS, REPORTS
from face_utils import decode_image, detect_faces, get_detector
from student_model import (UNKNOWN_DIR, AppRecognizer, list_images, model_ready,
                           next_index, save_face_photo, student_dir, train_student_model)

st.set_page_config(page_title="Smart Attendance", page_icon="🎓", layout="wide")
db.init_db()


# ------------------------------------------------------------------ helpers
@st.cache_resource
def detector():
    return get_detector()


def load_recognizer():
    """Reload the recognizer whenever the model file changes."""
    stamp = APP_MODEL_PATH.stat().st_mtime if model_ready() else None
    return _recognizer(stamp) if stamp else None


@st.cache_resource
def _recognizer(_stamp):
    return AppRecognizer(detector())


def names_map():
    s = db.get_students()
    return dict(zip(s["student_code"], s["name"]))


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def process_frame(frame, rec, names, method="camera"):
    """Recognize faces in a BGR frame and record attendance. Returns (annotated, events)."""
    results = rec.recognize_frame(frame, draw=True, names=names)
    events = []
    for r in results:
        if r["code"] is None:
            events.append(("unknown", "Unknown face", r["confidence"]))
            continue
        stu = db.get_student_by_code(r["code"])
        if stu is None:
            events.append(("unknown", f"{r['code']} (deleted student)", r["confidence"]))
            continue
        if db.mark_attendance(stu["id"], r["confidence"], method=method):
            events.append(("new", stu["name"], r["confidence"]))
        else:
            events.append(("dup", stu["name"], r["confidence"]))
    return frame, events


def show_events(events):
    if not events:
        st.warning("No face detected. Face the camera in good light and try again.")
    for kind, name, conf in events:
        if kind == "new":
            st.success(f"✅ Attendance recorded: **{name}** (confidence {conf:.2f})")
        elif kind == "dup":
            st.info(f"ℹ️ **{name}** is already marked present today.")
        else:
            st.error(f"❓ {name} (confidence {conf:.2f}) - attendance NOT recorded.")


# -------------------------------------------------------------------- pages
def page_dashboard():
    st.title("🎓 Smart Attendance Dashboard")
    students = db.get_students()
    today = date.today()
    present = db.present_on(today)
    absent = db.absent_on(today)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered students", len(students))
    c2.metric("Present today", len(present))
    c3.metric("Absent today", len(absent) if len(students) else 0)
    c4.metric("Recognition model", "Ready ✅" if model_ready() else "Not trained ⚠️")

    if not model_ready():
        st.warning("Register students, then open **Model Training** and click *Train model*.")

    left, right = st.columns(2)
    with left:
        st.subheader("Today's attendance")
        st.dataframe(present, hide_index=True)
    with right:
        st.subheader("Last 7 days")
        per_day = db.attendance_per_day(today - timedelta(days=6), today)
        st.bar_chart(per_day.set_index("date")["present"])


def page_take_attendance():
    st.title("📷 Take Attendance")
    if not model_ready():
        st.error("The recognition model is not trained yet. Go to **Model Training**.")
        return
    rec, names = load_recognizer(), names_map()
    tab_photo, tab_live = st.tabs(["Photo (camera / upload)", "Live camera (OpenCV)"])

    with tab_photo:
        mode = st.radio("Source", ["Camera", "Upload image"], horizontal=True)
        shot = (st.camera_input("Take a photo") if mode == "Camera"
                else st.file_uploader("Image", type=["jpg", "jpeg", "png"]))
        if shot:
            frame = decode_image(shot.getvalue())
            frame, events = process_frame(frame, rec, names, "camera" if mode == "Camera" else "upload")
            st.image(frame, channels="BGR")
            show_events(events)

    with tab_live:
        st.caption("Uses the computer's webcam through OpenCV (works when the app runs locally). "
                   "Untick the box to stop.")
        cam_index = st.number_input("Camera index", 0, 5, 0)
        run = st.checkbox("Start live camera")
        frame_box, log_box = st.empty(), st.empty()
        if run:
            cap = cv2.VideoCapture(int(cam_index))
            if not cap.isOpened():
                st.error("Cannot open the camera. Try another index or close other apps using it.")
            else:
                log, n = [], 0
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        n += 1
                        if n % 3 == 0:                      # recognize every 3rd frame
                            frame, events = process_frame(frame, rec, names, "live")
                            for kind, name, conf in events:
                                if kind == "new":
                                    log.append(f"{datetime.now():%H:%M:%S}  ✅ {name} ({conf:.2f})")
                        frame_box.image(frame, channels="BGR")
                        if log:
                            log_box.code("\n".join(log[-10:]))
                        time.sleep(0.03)
                finally:
                    cap.release()


def page_register():
    st.title("🧑‍🎓 Student Registration")
    st.write(f"Add at least **{MIN_PHOTOS}** clear face photos (10+ recommended: different angles "
             "and lighting). Each photo must contain one visible face.")
    ss = st.session_state
    ss.setdefault("reg_photos", [])

    c1, c2 = st.columns(2)
    code = c1.text_input("Student code / ID")
    name = c2.text_input("Full name")

    t_cam, t_up = st.tabs(["Capture with camera", "Upload photos"])
    with t_cam:
        shot = st.camera_input("Take a photo", key=f"reg_cam_{len(ss.reg_photos)}")
        if shot and st.button("➕ Add this photo"):
            ss.reg_photos.append(shot.getvalue())
            st.rerun()
    with t_up:
        uploaded = st.file_uploader("Photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    photos = list(ss.reg_photos) + [u.getvalue() for u in (uploaded or [])]
    st.write(f"Photos ready: **{len(photos)}**")
    if ss.reg_photos and st.button("Clear camera photos"):
        ss.reg_photos = []
        st.rerun()

    if st.button("Register student", type="primary"):
        code, name = code.strip(), name.strip()
        if not code or not name:
            st.error("Enter the student code and name.")
        elif len(photos) < MIN_PHOTOS:
            st.error(f"At least {MIN_PHOTOS} photos are required.")
        elif db.get_student_by_code(code):
            st.error(f"Student code '{code}' already exists.")
        else:
            folder, saved = student_dir(code), 0
            if folder.exists():
                shutil.rmtree(folder)
            with st.spinner("Detecting faces..."):
                for raw in photos:
                    frame = decode_image(raw)
                    if frame is not None and save_face_photo(frame, folder, next_index(folder), detector()):
                        saved += 1
            if saved < MIN_PHOTOS:
                shutil.rmtree(folder, ignore_errors=True)
                st.error(f"Only {saved} photo(s) had a detectable face (need {MIN_PHOTOS}). "
                         "Use clearer, front-facing photos.")
            else:
                db.add_student(code, name)
                ss.reg_photos = []
                st.success(f"Registered **{name}** with {saved} face photos. "
                           "Now open **Model Training** and train the model.")

    st.divider()
    st.subheader("Registered students")
    students = db.get_students()
    if students.empty:
        st.info("No students yet.")
        return
    students["Photos"] = [len(list_images(student_dir(c))) for c in students["student_code"]]
    st.dataframe(students.drop(columns=["id"]), hide_index=True)
    with st.expander("Delete a student"):
        pick = st.selectbox("Student", students["student_code"] + " - " + students["name"])
        if st.button("Delete (also removes attendance records and photos)"):
            row = students[students["student_code"] == pick.split(" - ")[0]].iloc[0]
            db.delete_student(int(row["id"]))
            shutil.rmtree(student_dir(row["student_code"]), ignore_errors=True)
            st.success("Deleted. Retrain the model.")
            st.rerun()


def page_model():
    st.title("🧠 Model Training")
    students = db.get_students()
    st.write(f"Registered students: **{len(students)}**  |  Model: "
             f"**{'trained' if model_ready() else 'not trained'}**")
    if model_ready():
        st.caption(f"Last trained: {datetime.fromtimestamp(APP_MODEL_PATH.stat().st_mtime):%Y-%m-%d %H:%M}")
    st.write("Pipeline: face crop → grayscale 100×100 → HOG + LBP → scaler → PCA → Logistic Regression "
             "(trained on the registered students' photos; non-student faces form the *Unknown* class).")

    if st.button("Train model", type="primary"):
        if students.empty:
            st.error("Register at least one student first.")
        else:
            with st.spinner("Training..."):
                try:
                    info = train_student_model()
                    st.cache_resource.clear()
                    st.success(f"Model trained on {info['students']} student(s), "
                               f"{info['photos']} photos, {info['unknown_samples']} Unknown samples.")
                    if info["holdout_accuracy"] is not None:
                        st.metric("Hold-out accuracy", f"{info['holdout_accuracy'] * 100:.1f}%")
                    else:
                        st.info("Not enough photos per class for a hold-out accuracy estimate.")
                except ValueError as e:
                    st.error(str(e))

    with st.expander("Improve Unknown detection: add photos of people who are NOT students"):
        extra = st.file_uploader("Photos of non-students", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True, key="unk")
        if extra and st.button("Add as Unknown samples"):
            ok = sum(save_face_photo(decode_image(f.getvalue()), UNKNOWN_DIR,
                                     next_index(UNKNOWN_DIR), detector()) for f in extra)
            st.success(f"Added {ok} Unknown face(s). Retrain the model.")

    st.divider()
    st.subheader("ML team evaluation (Members 1-4)")
    metrics = REPORTS / "metrics_comparison.csv"
    if metrics.exists():
        st.dataframe(pd.read_csv(metrics).round(4), hide_index=True)
        for img in ["comparison_chart.png", "robustness_chart.png"]:
            if (REPORTS / img).exists():
                st.image(str(REPORTS / img), caption=img)
    else:
        st.info("Run `python run_all.py` to generate the evaluation reports.")


def page_history():
    st.title("🗂️ Attendance History")
    students = db.get_students()
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("From", date.today() - timedelta(days=30))
    end = c2.date_input("To", date.today())
    options = ["All students"] + (students["student_code"] + " - " + students["name"]).tolist()
    pick = c3.selectbox("Student", options)
    sid = None
    if pick != options[0]:
        sid = int(students[students["student_code"] == pick.split(" - ")[0]].iloc[0]["id"])
    df = db.get_attendance(start, end, sid)
    st.write(f"{len(df)} record(s)")
    st.dataframe(df, hide_index=True)
    st.download_button("⬇️ Download CSV", to_csv(df), "attendance_history.csv", "text/csv")

    with st.expander("Manual attendance (teacher override)"):
        if students.empty:
            st.info("No students.")
        else:
            who = st.selectbox("Student ", options[1:], key="man_who")
            day = st.date_input("Date", date.today(), key="man_day")
            m1, m2 = st.columns(2)
            row = students[students["student_code"] == who.split(" - ")[0]].iloc[0]
            if m1.button("Mark present"):
                when = datetime.combine(day, datetime.now().time())
                st.success("Recorded.") if db.mark_attendance(int(row["id"]), None, when, "manual") \
                    else st.info("Already marked for that day.")
            if m2.button("Remove record"):
                db.remove_attendance(int(row["id"]), day)
                st.success("Removed (if it existed).")


def page_reports():
    st.title("📊 Attendance & Absence Reports")
    t_day, t_range = st.tabs(["Daily report", "Period summary"])

    with t_day:
        day = st.date_input("Day", date.today(), key="rep_day")
        present, absent = db.present_on(day), db.absent_on(day)
        a, b = st.columns(2)
        a.metric("Present", len(present))
        b.metric("Absent", len(absent))
        a.subheader("Present")
        a.dataframe(present, hide_index=True)
        a.download_button("⬇️ Attendance CSV", to_csv(present), f"attendance_{day}.csv", "text/csv")
        b.subheader("Absent")
        b.dataframe(absent, hide_index=True)
        b.download_button("⬇️ Absence CSV", to_csv(absent), f"absence_{day}.csv", "text/csv")

    with t_range:
        c1, c2 = st.columns(2)
        start = c1.date_input("From", date.today() - timedelta(days=30), key="rep_start")
        end = c2.date_input("To", date.today(), key="rep_end")
        df, sessions = db.range_report(start, end)
        st.write(f"Session days in this period (days with at least one record): **{sessions}**")
        st.dataframe(df, hide_index=True)
        if sessions and not df.empty:
            st.bar_chart(df.set_index("Name")["Attendance %"])
        st.download_button("⬇️ Summary CSV", to_csv(df), f"summary_{start}_{end}.csv", "text/csv")


PAGES = {
    "🏠 Dashboard": page_dashboard,
    "📷 Take Attendance": page_take_attendance,
    "🧑‍🎓 Register Student": page_register,
    "🧠 Model Training": page_model,
    "🗂️ History": page_history,
    "📊 Reports": page_reports,
}
choice = st.sidebar.radio("Menu", list(PAGES))
st.sidebar.caption("Smart Face Recognition Attendance System")
PAGES[choice]()
