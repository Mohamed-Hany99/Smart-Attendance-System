import attendance_db as adb


def show(title, rows):
    print(f"\n--- {title} ({len(rows)} rows) ---")
    for r in rows[:5]:  # print the first 5 only
        print(r)


# 1) All records of one student by ID
show("By student ID", adb.search_attendance(student_id="412400038"))

# 2) Search by part of the name
show("By name 'joao'", adb.search_attendance(name="joao"))

# 3) Only present students
show("Present only", adb.search_attendance(status="Present"))

# 4) Only absent students in lecture 1
show("Absent in lecture 1", adb.search_attendance(status="absent", lecture_id=1))

# 5) By course name
show("By course", adb.search_attendance(course_name="Machine"))

# 6) By exact date (use today's date)
from datetime import date

today = date.today().strftime("%Y-%m-%d")
show("Today", adb.search_attendance(date=today))

# 7) Date range + status + limit
show(
    "Range + Present + limit 3",
    adb.search_attendance(date_from="2026-01-01", date_to=today, status="Present", limit=3),
)

# 8) Combined: one student, present only, oldest first
show(
    "Combined",
    adb.search_attendance(student_id="412400038", status="Present", order="asc"),
)

# 9) Lists
show("Lectures", adb.list_lectures())
show("Students named 'mohamed'", adb.list_students(name="mohamed"))

# 10) Attendance summary for one student
print("\nSummary:", adb.get_attendance_summary("412400038"))