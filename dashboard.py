import io
import os
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

import attendance_db as adb  # attendance_db.py must be in the same folder as this file

st.set_page_config(page_title="Smart Attendance", page_icon="🎓", layout="wide")

COLORS = {"Present": "#1F8A70", "Absent": "#D1495B"}
STUDENT_COLS = ["student_id", "name", "department"]
LECTURE_COLS = ["lecture_id", "course_name", "lecture_date", "start_time", "status"]
RECORD_COLS = ["student_id", "lecture_id", "status", "date", "time", "confidence"]


@st.cache_data(ttl=30)
def load_data():
    """Read-only: everything comes from attendance.db through attendance_db.py."""
    adb.init_db()  # their idempotent CREATE TABLE IF NOT EXISTS, no data is changed
    students = pd.DataFrame(adb.list_students(), columns=STUDENT_COLS)
    lectures = pd.DataFrame(adb.list_lectures(), columns=LECTURE_COLS)
    records = pd.DataFrame(adb.search_attendance(), columns=RECORD_COLS)
    return students, lectures, records


# ---------- sidebar ----------
st.sidebar.title("🎓 Smart Attendance")
page = st.sidebar.radio("Page", ["Home", "Records & Reports"])

if not os.path.exists(adb.DB_PATH):
    st.error(f"attendance.db not found. Put it next to attendance_db.py (expected: {adb.DB_PATH})")
    st.stop()

if st.sidebar.button("Refresh data"):
    load_data.clear()
    st.rerun()

students, lectures, records = load_data()
students["department"] = students["department"].fillna("Unknown")

if students.empty or lectures.empty:
    st.info("The database has no students or lectures yet.")
    st.stop()

lectures["lecture_date"] = lectures["lecture_date"].astype(str)
lo = date.fromisoformat(lectures.lecture_date.min())
hi = date.fromisoformat(lectures.lecture_date.max())
period = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
courses = sorted(lectures.course_name.unique())
chosen = st.sidebar.multiselect("Course", courses, default=courses)

if len(period) != 2:
    st.info("Pick both the start and end date.")
    st.stop()

sel = lectures[lectures.lecture_date.between(period[0].isoformat(), period[1].isoformat())
               & lectures.course_name.isin(chosen)].copy()
if sel.empty:
    st.info("No lectures match these filters.")
    st.stop()

sel["label"] = "#" + sel.lecture_id.astype(str) + " " + sel.lecture_date + " " + sel.course_name

# One row per student per selected lecture. A student with no record is Absent.
# This counts absences correctly even for lectures that are still open.
recs = records[records.lecture_id.isin(sel.lecture_id)]
grid = (students.merge(sel[["lecture_id", "course_name", "lecture_date", "label"]], how="cross")
        .merge(recs[["student_id", "lecture_id", "status", "time", "confidence"]],
               on=["student_id", "lecture_id"], how="left"))
grid["status"] = grid["status"].fillna("Absent")
grid["time"] = grid["time"].fillna("-")
grid["is_present"] = grid["status"].eq("Present")

total = len(grid)
present = int(grid.is_present.sum())
absent = total - present

# ---------- Home ----------
if page == "Home":
    st.title("Attendance overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total students", len(students))
    c2.metric("Present", present)
    c3.metric("Absent", absent)
    c4.metric("Attendance rate", f"{present / total:.1%}")

    left, right = st.columns(2)
    left.plotly_chart(px.pie(grid, names="status", color="status", color_discrete_map=COLORS,
                             hole=0.55, title="Present vs absent"))
    by_dep = grid.groupby(["department", "status"]).size().reset_index(name="count")
    right.plotly_chart(px.bar(by_dep, x="department", y="count", color="status", barmode="group",
                              color_discrete_map=COLORS, title="By department"))

    per_lec = (grid.groupby(["lecture_id", "lecture_date", "label"], as_index=False)["is_present"]
               .mean().sort_values(["lecture_date", "lecture_id"]))
    per_lec["rate"] = per_lec["is_present"] * 100
    fig = px.line(per_lec, x="label", y="rate", markers=True, title="Attendance rate per lecture (%)")
    fig.update_yaxes(range=[0, 105])
    st.plotly_chart(fig)

# ---------- Records & Reports ----------
else:
    st.title("Records and reports")
    c1, c2, c3 = st.columns(3)
    query = c1.text_input("Search by name or student ID").strip()
    dep = c2.selectbox("Department", ["All"] + sorted(students.department.unique()))
    status = c3.selectbox("Status", ["All", "Present", "Absent"])

    view = grid
    if query:
        view = view[view.name.str.contains(query, case=False, regex=False)
                    | view.student_id.str.contains(query, regex=False)]
    if dep != "All":
        view = view[view.department == dep]
    if view.empty:
        st.info("No records match these filters.")
        st.stop()

    # Per-student summary ignores the status filter so the rates stay correct
    summary = (view.groupby(["student_id", "name", "department"], as_index=False)
               .agg(present=("is_present", "sum"), lectures=("is_present", "size")))
    summary["absent"] = summary.lectures - summary.present
    summary["rate %"] = (summary.present / summary.lectures * 100).round(1)

    table = view if status == "All" else view[view.status == status]
    cols = ["lecture_date", "course_name", "student_id", "name", "department", "status", "time", "confidence"]
    table = table[cols].sort_values(["lecture_date", "name"], ascending=[False, True])
    st.dataframe(table, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "attendance.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="Attendance")
    d2.download_button("Download Excel", buf.getvalue(), "attendance.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader("Summary per student")
    st.dataframe(summary, hide_index=True)