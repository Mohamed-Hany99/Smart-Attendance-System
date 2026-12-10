import os

import cv2

import attendance_db as adb
from face_recognition import (
    DEFAULT_EMBEDDINGS_PATH,
    build_embeddings_db,
    load_embeddings,
    recognize_frame,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, "true.jpg")

# Set to True to delete the old database before each test run,
# so lectures do not pile up (70 students x number of runs).
RESET_DB = False   

if RESET_DB and os.path.exists(adb.DB_PATH):
    os.remove(adb.DB_PATH)

# 1) Create the database
adb.init_db()

# 2) Load the embeddings, or build them if the file does not exist yet
if os.path.exists(DEFAULT_EMBEDDINGS_PATH):
    db = load_embeddings()
else:
    print("Building embeddings for the first time... please wait")
    db = build_embeddings_db()

adb.sync_students_from_embeddings(db)

# 3) Start a lecture
lecture_id = adb.create_lecture("Machine Learning")

# 4) Read the image and recognize the faces in it
frame = cv2.imread(IMAGE_PATH)
if frame is None:
    raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")
results = recognize_frame(frame, db)

# Show the raw recognition output to understand what the model returned
print(f"\nFaces found in image: {len(results)}")
for r in results:
    print(f"  name={r['name']} | matched={r['matched']} | confidence={r['confidence']}")

# 5) Record attendance
print("\nNewly marked present:", adb.process_recognition_results(results, lecture_id))

# 6) Try again with the same image (nobody should be marked twice)
print("Second run (should be empty):", adb.process_recognition_results(results, lecture_id))

# 7) Close the lecture (everyone else becomes Absent)
adb.close_lecture(lecture_id)

# 8) Print the summary and the Present students
report = adb.get_lecture_report(lecture_id)
present = [row for row in report if row["status"] == "Present"]
absent = [row for row in report if row["status"] == "Absent"]
print(f"\nTotal: {len(report)} | Present: {len(present)} | Absent: {len(absent)}")
for row in present:
    print("  Present:", row)

