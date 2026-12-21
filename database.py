"""SQLite database: students + attendance (Member 5)."""
import sqlite3
from datetime import date, datetime, timedelta

import pandas as pd

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    student_code TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    date       TEXT NOT NULL,
    time       TEXT NOT NULL,
    confidence REAL,
    method     TEXT DEFAULT 'camera',
    UNIQUE(student_id, date)          -- one record per student per day (no duplicates)
);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);
"""


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA)


# ------------------------------------------------------------- students
def add_student(code, name):
    code, name = code.strip(), name.strip()
    if not code or not name:
        raise ValueError("Student code and name are required")
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO students (student_code, name, created_at) VALUES (?, ?, ?)",
                (code, name, datetime.now().isoformat(timespec="seconds")))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError(f"Student code '{code}' already exists")


def delete_student(student_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))


def get_students():
    with get_conn() as conn:
        return pd.read_sql_query(
            "SELECT id, student_code, name, created_at FROM students ORDER BY name", conn)


def get_student_by_code(code):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM students WHERE student_code = ?", (code,)).fetchone()
    return dict(row) if row else None


# ----------------------------------------------------------- attendance
def mark_attendance(student_id, confidence=None, when=None, method="camera"):
    """Returns True if recorded, False if the student already has a record that day."""
    when = when or datetime.now()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO attendance (student_id, date, time, confidence, method) "
            "VALUES (?, ?, ?, ?, ?)",
            (student_id, when.date().isoformat(), when.strftime("%H:%M:%S"), confidence, method))
        return cur.rowcount == 1


def remove_attendance(student_id, day):
    with get_conn() as conn:
        conn.execute("DELETE FROM attendance WHERE student_id = ? AND date = ?",
                     (student_id, str(day)))


def get_attendance(start, end, student_id=None):
    q = ("SELECT a.date AS Date, a.time AS Time, s.student_code AS Code, s.name AS Name, "
         "ROUND(a.confidence, 3) AS Confidence, a.method AS Method "
         "FROM attendance a JOIN students s ON s.id = a.student_id "
         "WHERE a.date BETWEEN ? AND ?")
    params = [str(start), str(end)]
    if student_id is not None:
        q += " AND a.student_id = ?"
        params.append(student_id)
    q += " ORDER BY a.date DESC, a.time DESC"
    with get_conn() as conn:
        return pd.read_sql_query(q, conn, params=params)


def attendance_per_day(start, end):
    """Number of students present on each day of the range (zeros included)."""
    with get_conn() as conn:
        df = pd.read_sql_query(
            "SELECT date, COUNT(*) AS present FROM attendance WHERE date BETWEEN ? AND ? "
            "GROUP BY date", conn, params=[str(start), str(end)])
    days = pd.date_range(start, end).strftime("%Y-%m-%d")
    out = pd.DataFrame({"date": days}).merge(df, on="date", how="left").fillna(0)
    out["present"] = out["present"].astype(int)
    return out


def present_on(day):
    return get_attendance(day, day)


def absent_on(day):
    """Students with no attendance record on `day`."""
    with get_conn() as conn:
        return pd.read_sql_query(
            "SELECT s.student_code AS Code, s.name AS Name FROM students s "
            "WHERE s.id NOT IN (SELECT student_id FROM attendance WHERE date = ?) "
            "ORDER BY s.name", conn, params=[str(day)])


def range_report(start, end):
    """Per-student summary. Session days = days in the range with at least one record."""
    with get_conn() as conn:
        sessions = conn.execute(
            "SELECT COUNT(DISTINCT date) FROM attendance WHERE date BETWEEN ? AND ?",
            (str(start), str(end))).fetchone()[0]
        df = pd.read_sql_query(
            "SELECT s.student_code AS Code, s.name AS Name, "
            "COUNT(a.id) AS Present FROM students s "
            "LEFT JOIN attendance a ON a.student_id = s.id AND a.date BETWEEN ? AND ? "
            "GROUP BY s.id ORDER BY s.name", conn, params=[str(start), str(end)])
    df["Absent"] = sessions - df["Present"]
    df["Attendance %"] = (100 * df["Present"] / sessions).round(1) if sessions else 0.0
    return df, sessions
