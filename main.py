import io
import json
import os
from datetime import date

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import attendance_db as adb
import face_recognition as fr

st.set_page_config(page_title="Smart Attendance System", page_icon="🎓", layout="wide")

COLORS = {"Present": "#1F8A70", "Absent": "#D1495B"}
STUDENT_COLS = ["student_id", "name", "department"]
LECTURE_COLS = ["lecture_id", "course_name", "lecture_date", "start_time", "status"]
RECORD_COLS = ["student_id", "lecture_id", "status", "date", "time", "confidence"]

adb.init_db()
DATASET_DIR = fr.DEFAULT_DATASET_DIR
os.makedirs(DATASET_DIR, exist_ok=True)


@st.cache_resource
def get_embeddings():
    if os.path.exists(fr.DEFAULT_EMBEDDINGS_PATH):
        emb_db = fr.load_embeddings()
    else:
        emb_db = fr.build_embeddings_db()
    adb.sync_students_from_embeddings(emb_db)
    return emb_db


def refresh_embeddings():
    emb_db = fr.build_embeddings_db()
    adb.sync_students_from_embeddings(emb_db)
    get_embeddings.clear()
    load_dashboard_data.clear()
    return emb_db


@st.cache_data(ttl=30)
def load_dashboard_data():
    """Read-only loader from attendance.db via attendance_db.py."""
    adb.init_db()
    students = pd.DataFrame(adb.list_students(), columns=STUDENT_COLS)
    lectures = pd.DataFrame(adb.list_lectures(), columns=LECTURE_COLS)
    records = pd.DataFrame(adb.search_attendance(), columns=RECORD_COLS)
    return students, lectures, records


embeddings_db = get_embeddings()

# ---------- Sidebar Navigation ----------
st.sidebar.title("🎓 Smart Attendance")
page = st.sidebar.radio(
    "Navigation",
    [
        "Take Attendance",
        "Register Student",
        "Dashboard: Home",
        "Dashboard: Records & Reports",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(f"Registered Students: **{len(embeddings_db)}**")

if st.sidebar.button("Refresh Data"):
    load_dashboard_data.clear()
    st.rerun()


# ==========================================
# 1. Take Attendance (Upload / Snapshot / Live)
# ==========================================
if page == "Take Attendance":
    st.title("📸 Lecture Attendance")

    all_lectures = adb.list_lectures()
    open_lectures = [lec for lec in all_lectures if lec["status"] == "open"]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("1. Lecture Session")
        if open_lectures:
            lec_options = {
                f"#{l['lecture_id']} - {l['course_name']} ({l['lecture_date']})": l["lecture_id"]
                for l in open_lectures
            }
            selected_label = st.selectbox("Select an active lecture:", list(lec_options.keys()))
            active_lecture_id = lec_options[selected_label]
        else:
            st.warning("No open lectures found. Start a new lecture session below:")
            active_lecture_id = None

        with st.expander("Start New Lecture", expanded=(active_lecture_id is None)):
            course_name = st.text_input("Course Name:", placeholder="e.g., Machine Learning")
            if st.button("Start Lecture"):
                if course_name.strip():
                    new_id = adb.create_lecture(course_name.strip())
                    load_dashboard_data.clear()
                    st.success(f"Started '{course_name}' (Lecture #{new_id})")
                    st.rerun()
                else:
                    st.error("Please enter a course name.")

    with col2:
        if active_lecture_id:
            st.subheader("Close Session")
            st.write("Closing the lecture automatically marks remaining students as Absent.")
            if st.button("Close Lecture & Finalize", type="primary"):
                adb.close_lecture(active_lecture_id)
                load_dashboard_data.clear()
                st.success(f"Lecture #{active_lecture_id} closed and absences recorded.")
                st.rerun()

    st.markdown("---")

    if active_lecture_id:
        st.subheader(f"2. Mark Attendance for Lecture #{active_lecture_id}")
        tab_upload, tab_snap, tab_live = st.tabs(
            ["Upload Photos", "Camera Snapshot", "Live Camera (OpenCV)"]
        )

        # --- Tab 1: Upload single or group photos ---
        with tab_upload:
            uploaded_files = st.file_uploader(
                "Upload individual or group photos:",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            threshold = st.slider(
                "Recognition Threshold:", 0.30, 0.85, 0.55, 0.05, key="upload_thresh"
            )

            if uploaded_files and st.button("Process Photos & Mark Attendance"):
                for up_file in uploaded_files:
                    file_bytes = np.asarray(bytearray(up_file.read()), dtype=np.uint8)
                    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                    results = fr.recognize_frame(frame, embeddings_db, threshold=threshold)
                    annotated = fr.draw_recognitions(frame, results)
                    newly_marked = adb.process_recognition_results(results, active_lecture_id)

                    c_img, c_res = st.columns([1.5, 1])
                    with c_img:
                        st.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            caption=up_file.name,
                            use_container_width=True,
                        )
                    with c_res:
                        st.write(f"**Detected Faces:** {len(results)}")
                        marked_ids = {x["student_id"] for x in newly_marked}
                        for m in newly_marked:
                            st.success(
                                f"Marked Present: {m['name']} ({m['student_id']}) - {m['confidence']*100:.1f}%"
                            )
                        for r in results:
                            if r["matched"] and r["student_id"] not in marked_ids:
                                st.info(f"Already marked: {r['name']}")
                            elif not r["matched"]:
                                st.warning(f"Unknown person (score: {r['confidence']*100:.1f}%)")
                load_dashboard_data.clear()

        # --- Tab 2: Browser webcam snapshot ---
        with tab_snap:
            cam_photo = st.camera_input("Capture student or group photo")
            if cam_photo is not None:
                file_bytes = np.asarray(bytearray(cam_photo.getvalue()), dtype=np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                results = fr.recognize_frame(frame, embeddings_db)
                annotated = fr.draw_recognitions(frame, results)
                newly_marked = adb.process_recognition_results(results, active_lecture_id)
                load_dashboard_data.clear()

                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                if newly_marked:
                    for m in newly_marked:
                        st.success(f"Marked Present: {m['name']} ({m['student_id']})")
                else:
                    st.info("No new attendance recorded (unknown face or already marked).")

        # --- Tab 3: Continuous OpenCV webcam feed ---
        with tab_live:
            st.write("Opens an external OpenCV window for real-time recognition. Press **Q** to quit.")
            if st.button("Launch Live Camera"):
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("Could not open webcam.")
                else:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        results = fr.recognize_frame(frame, embeddings_db)
                        newly_marked = adb.process_recognition_results(results, active_lecture_id)
                        for m in newly_marked:
                            st.toast(f"Present: {m['name']}")

                        display_frame = fr.draw_recognitions(frame, results)
                        cv2.putText(
                            display_frame,
                            "Press 'Q' to Stop",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 0),
                            2,
                        )
                        cv2.imshow("Smart Attendance - Live", display_frame)

                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    cap.release()
                    cv2.destroyAllWindows()
                    load_dashboard_data.clear()
                    st.rerun()


# ==========================================
# 2. Register New Student
# ==========================================
elif page == "Register Student":
    st.title("➕ Register New Student")
    st.write("Saves student photos, updates `embeddings.pkl`, and syncs with `attendance.db`.")

    with st.form("register_student_form"):
        s_id = st.text_input("University ID (digits only):", placeholder="e.g., 412400072")
        s_name = st.text_input("Full Name:", placeholder="e.g., Mohamed Hany")
        s_dept = st.selectbox(
            "Department:",
            ["Machine Learning", "Intelligent Systems", "Data Science", "Cybersecurity"],
        )
        s_photos = st.file_uploader(
            "Upload clear face photos (1 to 3 recommended):",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Save & Sync Student")

        if submitted:
            if not s_id.strip().isdigit() or not s_name.strip() or not s_photos:
                st.error("Please provide a numeric ID, valid name, and at least one photo.")
            else:
                folder_name = f"{s_name.strip()}_{s_id.strip()}"
                student_dir = os.path.join(DATASET_DIR, folder_name)
                images_dir = os.path.join(student_dir, "images")
                os.makedirs(images_dir, exist_ok=True)

                valid_saved = 0
                for idx, photo in enumerate(s_photos, 1):
                    file_bytes = np.asarray(bytearray(photo.read()), dtype=np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if img is not None:
                        save_path = os.path.join(images_dir, f"image{idx}.jpg")
                        ok, encoded = cv2.imencode(".jpg", img)
                        if ok:
                            encoded.tofile(save_path)
                            valid_saved += 1

                if valid_saved > 0:
                    info_data = {
                        "student_id": s_id.strip(),
                        "name": s_name.strip(),
                        "department": s_dept,
                    }
                    with open(os.path.join(student_dir, "info.json"), "w", encoding="utf-8") as f:
                        json.dump(info_data, f, ensure_ascii=False, indent=4)

                    with st.spinner("Generating face embeddings and updating database..."):
                        refresh_embeddings()
                    st.success(f"Student **{s_name}** registered and synced successfully!")
                else:
                    st.error("Failed to save uploaded images.")


# ==========================================
# 3. Dashboard Pages (Home & Records)
# ==========================================
else:
    if not os.path.exists(adb.DB_PATH):
        st.error(f"attendance.db not found at {adb.DB_PATH}")
        st.stop()

    students, lectures, records = load_dashboard_data()
    students["department"] = students["department"].fillna("Unknown")

    if students.empty or lectures.empty:
        st.info("The database has no students or lectures yet.")
        st.stop()

    # Dashboard sidebar filters
    st.sidebar.markdown("---")
    st.sidebar.subheader("Dashboard Filters")
    lectures["lecture_date"] = lectures["lecture_date"].astype(str)
    lo = date.fromisoformat(lectures.lecture_date.min())
    hi = date.fromisoformat(lectures.lecture_date.max())
    period = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
    courses = sorted(lectures.course_name.unique())
    chosen = st.sidebar.multiselect("Course", courses, default=courses)

    if len(period) != 2:
        st.info("Pick both the start and end date.")
        st.stop()

    sel = lectures[
        lectures.lecture_date.between(period[0].isoformat(), period[1].isoformat())
        & lectures.course_name.isin(chosen)
    ].copy()
    if sel.empty:
        st.info("No lectures match these filters.")
        st.stop()

    sel["label"] = "#" + sel.lecture_id.astype(str) + " " + sel.lecture_date + " " + sel.course_name

    # Cross join ensures unrecorded students count as Absent even for open lectures
    recs = records[records.lecture_id.isin(sel.lecture_id)]
    grid = students.merge(
        sel[["lecture_id", "course_name", "lecture_date", "label"]], how="cross"
    ).merge(
        recs[["student_id", "lecture_id", "status", "time", "confidence"]],
        on=["student_id", "lecture_id"],
        how="left",
    )
    grid["status"] = grid["status"].fillna("Absent")
    grid["time"] = grid["time"].fillna("-")
    grid["is_present"] = grid["status"].eq("Present")

    total = len(grid)
    present = int(grid.is_present.sum())
    absent = total - present

    # ---------- Dashboard: Home ----------
    if page == "Dashboard: Home":
        st.title("Attendance overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total students", len(students))
        c2.metric("Present", present)
        c3.metric("Absent", absent)
        c4.metric("Attendance rate", f"{present / total:.1%}")

        left, right = st.columns(2)
        left.plotly_chart(
            px.pie(
                grid,
                names="status",
                color="status",
                color_discrete_map=COLORS,
                hole=0.55,
                title="Present vs absent",
            ),
            use_container_width=True,
        )
        by_dep = grid.groupby(["department", "status"]).size().reset_index(name="count")
        right.plotly_chart(
            px.bar(
                by_dep,
                x="department",
                y="count",
                color="status",
                barmode="group",
                color_discrete_map=COLORS,
                title="By department",
            ),
            use_container_width=True,
        )

        per_lec = (
            grid.groupby(["lecture_id", "lecture_date", "label"], as_index=False)["is_present"]
            .mean()
            .sort_values(["lecture_date", "lecture_id"])
        )
        per_lec["rate"] = per_lec["is_present"] * 100
        fig = px.line(
            per_lec, x="label", y="rate", markers=True, title="Attendance rate per lecture (%)"
        )
        fig.update_yaxes(range=[0, 105])
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Dashboard: Records & Reports ----------
    elif page == "Dashboard: Records & Reports":
        st.title("Records and reports")
        c1, c2, c3 = st.columns(3)
        query = c1.text_input("Search by name or student ID").strip()
        dep = c2.selectbox("Department", ["All"] + sorted(students.department.unique()))
        status = c3.selectbox("Status", ["All", "Present", "Absent"])

        view = grid
        if query:
            view = view[
                view.name.str.contains(query, case=False, regex=False)
                | view.student_id.str.contains(query, regex=False)
            ]
        if dep != "All":
            view = view[view.department == dep]
        if view.empty:
            st.info("No records match these filters.")
            st.stop()

        summary = view.groupby(["student_id", "name", "department"], as_index=False).agg(
            present=("is_present", "sum"), lectures=("is_present", "size")
        )
        summary["absent"] = summary.lectures - summary.present
        summary["rate %"] = (summary.present / summary.lectures * 100).round(1)

        table = view if status == "All" else view[view.status == status]
        cols = [
            "lecture_date",
            "course_name",
            "student_id",
            "name",
            "department",
            "status",
            "time",
            "confidence",
        ]
        table = table[cols].sort_values(["lecture_date", "name"], ascending=[False, True])
        st.dataframe(table, hide_index=True, use_container_width=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download CSV",
            table.to_csv(index=False).encode("utf-8-sig"),
            "attendance.csv",
            "text/csv",
        )
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            table.to_excel(writer, index=False, sheet_name="Attendance")
        d2.download_button(
            "Download Excel",
            buf.getvalue(),
            "attendance.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        st.subheader("Summary per student")
        st.dataframe(summary, hide_index=True, use_container_width=True)