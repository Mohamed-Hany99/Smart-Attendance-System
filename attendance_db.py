import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    department TEXT
);

CREATE TABLE IF NOT EXISTS lectures (
    lecture_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    course_name  TEXT NOT NULL,
    lecture_date TEXT NOT NULL,
    start_time   TEXT,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed'))
);

CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT    NOT NULL REFERENCES students(student_id),
    lecture_id INTEGER NOT NULL REFERENCES lectures(lecture_id),
    status     TEXT    NOT NULL CHECK (status IN ('Present','Absent')),
    date       TEXT    NOT NULL,
    time       TEXT,
    confidence REAL,
    UNIQUE (student_id, lecture_id)
);
"""


def get_connection(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=DB_PATH):
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


# ---------- الطلاب ----------
def add_student(student_id, name, department="", db_path=DB_PATH):
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO students (student_id, name, department) VALUES (?,?,?)
               ON CONFLICT(student_id) DO UPDATE SET name=excluded.name,
                                                     department=excluded.department""",
            (str(student_id), name, department),
        )


def sync_students_from_embeddings(embeddings_db, db_path=DB_PATH):
    """تحمّل كل الطلاب اللي في embeddings.pkl جوه جدول students."""
    for sid, data in embeddings_db.items():
        add_student(sid, data["name"], data.get("department", ""), db_path)


# ---------- المحاضرات ----------
def create_lecture(course_name, db_path=DB_PATH):
    now = datetime.now()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO lectures (course_name, lecture_date, start_time) VALUES (?,?,?)",
            (course_name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")),
        )
        return cur.lastrowid


def _lecture_is_open(conn, lecture_id):
    row = conn.execute(
        "SELECT status FROM lectures WHERE lecture_id=?", (lecture_id,)
    ).fetchone()
    return row is not None and row["status"] == "open"


# ---------- تسجيل الحضور ----------
def mark_present(student_id, lecture_id, confidence=None, db_path=DB_PATH):
    """بترجع True لو دي أول مرة يتسجل فيها حضور، False لو متسجل قبل كده."""
    now = datetime.now()
    with get_connection(db_path) as conn:
        if not _lecture_is_open(conn, lecture_id):
            raise ValueError(f"Lecture {lecture_id} غير موجودة أو مقفولة")
        cur = conn.execute(
            """INSERT INTO attendance
                   (student_id, lecture_id, status, date, time, confidence)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(student_id, lecture_id) DO UPDATE SET
                   status='Present', date=excluded.date,
                   time=excluded.time, confidence=excluded.confidence
               WHERE attendance.status='Absent'""",
            (str(student_id), lecture_id, "Present",
             now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), confidence),
        )
        return cur.rowcount == 1


def process_recognition_results(results, lecture_id, db_path=DB_PATH):
    """
    results = ناتج recognize_frame().
    بتسجل بس الطلاب matched، وبترجع لستة الطلاب اللي اتسجلوا لأول مرة.
    """
    newly_marked = []
    for r in results:
        if not r.get("matched") or not r.get("student_id"):
            continue
        # نتأكد إن الطالب موجود في جدول students
        add_student(r["student_id"], r["name"], r.get("department", ""), db_path)
        if mark_present(r["student_id"], lecture_id, r["confidence"], db_path):
            newly_marked.append({"student_id": r["student_id"], "name": r["name"],
                                 "confidence": r["confidence"]})
    return newly_marked


def close_lecture(lecture_id, db_path=DB_PATH):
    """بتقفل المحاضرة وتسجل Absent لكل طالب ملوش سجل."""
    now = datetime.now()
    with get_connection(db_path) as conn:
        lec = conn.execute(
            "SELECT lecture_date FROM lectures WHERE lecture_id=?", (lecture_id,)
        ).fetchone()
        if lec is None:
            raise ValueError("Lecture not found")
        conn.execute(
            """INSERT OR IGNORE INTO attendance (student_id, lecture_id, status, date, time)
               SELECT student_id, ?, 'Absent', ?, ? FROM students""",
            (lecture_id, lec["lecture_date"], now.strftime("%H:%M:%S")),
        )
        conn.execute("UPDATE lectures SET status='closed' WHERE lecture_id=?", (lecture_id,))


# ---------- البحث والتقارير ----------
def get_student_attendance(student_id=None, name=None, db_path=DB_PATH):
    """بحث برقم الطالب أو بجزء من الاسم."""
    query = """
        SELECT s.student_id, s.name, l.course_name, l.lecture_id,
               a.status, a.date, a.time, a.confidence
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        JOIN lectures l ON l.lecture_id = a.lecture_id
        WHERE 1=1"""
    params = []
    if student_id:
        query += " AND s.student_id = ?"
        params.append(str(student_id))
    if name:
        query += " AND s.name LIKE ?"
        params.append(f"%{name}%")
    query += " ORDER BY a.date DESC, a.time DESC"
    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def get_lecture_report(lecture_id, db_path=DB_PATH):
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """SELECT s.student_id, s.name, a.status, a.time, a.confidence
               FROM attendance a JOIN students s ON s.student_id = a.student_id
               WHERE a.lecture_id = ? ORDER BY a.status, s.name""",
            (lecture_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_attendance_summary(student_id, db_path=DB_PATH):
    with get_connection(db_path) as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(status='Present') AS present,
                      SUM(status='Absent')  AS absent
               FROM attendance WHERE student_id = ?""",
            (str(student_id),),
        ).fetchone()
    total = row["total"] or 0
    present = row["present"] or 0
    return {"total": total, "present": present, "absent": row["absent"] or 0,
            "percentage": round(100 * present / total, 1) if total else 0.0}

# ---------- Advanced search with filters ----------
def search_attendance(
    student_id=None,
    name=None,
    department=None,
    status=None,
    course_name=None,
    lecture_id=None,
    date=None,
    date_from=None,
    date_to=None,
    min_confidence=None,
    order="desc",
    limit=None,
    db_path=DB_PATH,
):
    """
    Search attendance records using any combination of filters.
    Filters that are left as None are ignored.

    student_id      exact student ID (e.g. "412400038")
    name            part of the student name (case-insensitive)
    department      part of the department name
    status          "Present" or "Absent"
    course_name     part of the course name
    lecture_id      exact lecture number
    date            exact date, format "YYYY-MM-DD"
    date_from/to    date range (inclusive), format "YYYY-MM-DD"
    min_confidence  only records with confidence >= this value
    order           "desc" (newest first) or "asc" (oldest first)
    limit           maximum number of rows to return
    """
    if status is not None:
        status = status.capitalize()
        if status not in ("Present", "Absent"):
            raise ValueError("status must be 'Present' or 'Absent'")

    query = """
        SELECT s.student_id, s.name, s.department,
               l.lecture_id, l.course_name,
               a.status, a.date, a.time, a.confidence
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        JOIN lectures l ON l.lecture_id = a.lecture_id
        WHERE 1=1"""
    params = []

    if student_id:
        query += " AND s.student_id = ?"
        params.append(str(student_id))
    if name:
        query += " AND s.name LIKE ?"
        params.append(f"%{name}%")
    if department:
        query += " AND s.department LIKE ?"
        params.append(f"%{department}%")
    if status:
        query += " AND a.status = ?"
        params.append(status)
    if course_name:
        query += " AND l.course_name LIKE ?"
        params.append(f"%{course_name}%")
    if lecture_id is not None:
        query += " AND a.lecture_id = ?"
        params.append(lecture_id)
    if date:
        query += " AND a.date = ?"
        params.append(date)
    if date_from:
        query += " AND a.date >= ?"
        params.append(date_from)
    if date_to:
        query += " AND a.date <= ?"
        params.append(date_to)
    if min_confidence is not None:
        query += " AND a.confidence >= ?"
        params.append(min_confidence)

    direction = "ASC" if str(order).lower() == "asc" else "DESC"
    query += f" ORDER BY a.date {direction}, a.time {direction}, s.name"

    if limit:
        query += " LIMIT ?"
        params.append(int(limit))

    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def list_lectures(course_name=None, date=None, db_path=DB_PATH):
    """List lectures, optionally filtered by course name or date."""
    query = "SELECT * FROM lectures WHERE 1=1"
    params = []
    if course_name:
        query += " AND course_name LIKE ?"
        params.append(f"%{course_name}%")
    if date:
        query += " AND lecture_date = ?"
        params.append(date)
    query += " ORDER BY lecture_id DESC"
    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def list_students(name=None, department=None, db_path=DB_PATH):
    """List students, optionally filtered by name or department."""
    query = "SELECT * FROM students WHERE 1=1"
    params = []
    if name:
        query += " AND name LIKE ?"
        params.append(f"%{name}%")
    if department:
        query += " AND department LIKE ?"
        params.append(f"%{department}%")
    query += " ORDER BY name"
    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]