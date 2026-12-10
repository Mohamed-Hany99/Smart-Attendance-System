import cv2, glob, json, os, re, shutil, sqlite3
import numpy as np
import tkinter as tk
from tkinter import filedialog

DB_PATH = "students.db"
DATASET_DIR = os.path.join("dataset", "students")  # dataset/students/<name>_<id>/{info.json, images/}
DEPARTMENTS = ["Data Science", "Machine Learning", "Cybersecurity", "Intelligent Systems"]
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def db(query, args=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            return conn.execute(query, args).fetchall()
    finally:
        conn.close()


def init_db():
    db("CREATE TABLE IF NOT EXISTS students ("
       "student_id TEXT PRIMARY KEY, name TEXT NOT NULL, department TEXT NOT NULL)")


def clean_id(text):
    text = text.strip()
    return text if re.fullmatch(r"[0-9]+", text) else None  # digits only


def clean_name(text):
    text = " ".join(text.split())  # letters only (any language), any number of words
    return text if text and all(w.isalpha() for w in text.split(" ")) else None


def student_folder(student_id, name):
    # id after the name, so two students with the same name never share a folder
    return os.path.join(DATASET_DIR, name + "_" + student_id)


def is_registered(student_id):
    # true only if he is in the database AND his folder still exists
    rows = db("SELECT name FROM students WHERE student_id = ?", (student_id,))
    return bool(rows) and os.path.isdir(student_folder(student_id, rows[0][0]))


def ask(prompt, check, error):
    # keeps asking until check() accepts the answer
    while True:
        value = check(input(prompt))
        if value:
            return value
        print(error)


def yes_no(prompt):
    check = lambda s: s.strip().lower() if s.strip().lower() in ("y", "n") else None
    return ask(prompt, check, "Please type y or n.") == "y"


def choose_department():
    menu = "Department:\n" + "".join("  %d - %s\n" % (i, d) for i, d in enumerate(DEPARTMENTS, 1))
    check = lambda s: DEPARTMENTS[int(s) - 1] if s.strip().isdigit() and 1 <= int(s) <= len(DEPARTMENTS) else None
    return ask(menu + "Choose a number: ", check, "Invalid choice. Try again.")


def choose_images():
    # normal file window, so the user picks the images from the computer
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(
        title="Choose student images",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
    root.destroy()
    return list(paths)


def read_image(path):
    # imdecode instead of imread so paths with Arabic letters work on Windows
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


def find_faces(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))


def check_face(image):
    # returns None if the image is good, otherwise the reason it was rejected
    count = len(find_faces(image))
    if count == 0:
        return "Face is not clear, add another image"
    if count > 1:
        return "More than one face in the image, add another image"
    return None


def image_hash(image):
    # tiny fingerprint: the same photo, even resized or re-saved, gives almost the same one
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8))
    return (small[:, 1:] > small[:, :-1]).flatten()


def load_known_hashes():
    # fingerprints of every image already in the dataset, with the folder it belongs to
    known = []
    for path in glob.glob(os.path.join(DATASET_DIR, "*", "images", "*")):
        image = read_image(path)
        if image is not None:
            known.append((image_hash(image), os.path.basename(os.path.dirname(os.path.dirname(path)))))
    return known


def find_duplicate(image, known):
    h = image_hash(image)
    return next((folder for old, folder in known if np.count_nonzero(h != old) <= 5), None)


def capture_from_camera(total=5):
    # returns the good images (kept in memory until the student is registered)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open the camera")
        return []
    images, status = [], ""
    while len(images) < total:
        ok, frame = cap.read()
        if not ok:
            break
        preview = frame.copy()  # draw on a copy so the saved image stays clean
        for (x, y, w, h) in find_faces(frame):
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
        text = "Saved %d/%d  (S = save, Q = quit)" % (len(images), total)
        cv2.putText(preview, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(preview, status, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("Registration", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            status = check_face(frame) or ""
            if status:
                print(status)
            else:
                images.append(frame.copy())
                print("Saved", len(images), "of", total)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return images


def upload_images(paths):
    # returns the good images, and says why any image was rejected
    images, known = [], load_known_hashes()
    for path in paths:
        image = read_image(path)
        problem = "cannot read this file" if image is None else check_face(image)
        if image is not None and not problem:
            owner = find_duplicate(image, known)
            if owner:
                problem = "this image is already in the system (%s), add another image" % owner
        if problem:
            print(os.path.basename(path) + ": " + problem)
            continue
        images.append(image)
        known.append((image_hash(image), "the images you just chose"))
    return images


def add_student(student_id, name, department, images):
    # returns the images folder, or None if something is wrong. No images = no registration.
    student_id, name = clean_id(student_id), clean_name(name)
    if student_id is None or name is None or department not in DEPARTMENTS:
        print("Invalid student data")
        return None
    if not images:
        print("A student cannot be registered without a photo")
        return None
    if is_registered(student_id):
        print("Student already exists")
        return None

    folder = student_folder(student_id, name)
    images_folder = os.path.join(folder, "images")
    os.makedirs(images_folder, exist_ok=True)
    saved = 0
    for image in images:
        ok, data = cv2.imencode(".jpg", image)  # not imwrite, it fails on Arabic folder names on Windows
        if ok:
            saved += 1
            data.tofile(os.path.join(images_folder, "image" + str(saved) + ".jpg"))
    if saved == 0:
        shutil.rmtree(folder, ignore_errors=True)
        print("Could not save the images, student not registered")
        return None

    # database comes last, so nobody is registered unless his images are really saved
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:  # an old record whose folder was deleted by hand is replaced
            conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
            conn.execute("INSERT INTO students (student_id, name, department) VALUES (?, ?, ?)",
                         (student_id, name, department))
    except sqlite3.Error:
        shutil.rmtree(folder, ignore_errors=True)
        print("Database error, student not registered")
        return None
    finally:
        conn.close()

    info = {"student_id": student_id, "name": name, "department": department}
    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)
    return images_folder


def get_images():
    # keeps asking until at least one good image is ready (or the user gives up)
    while True:
        choice = ask("1 = camera, 2 = upload: ", lambda s: s.strip() if s.strip() in ("1", "2") else None,
                     "Please type 1 or 2.")
        if choice == "1":
            images = capture_from_camera()
        else:
            paths = choose_images()
            if not paths:
                print("No images selected")
            images = upload_images(paths)
        if images:
            return images
        print("No good image yet. A student cannot be registered without a photo.")
        if not yes_no("Try again? (y/n): "):
            return []


def register_student():
    student_id = ask("University ID (numbers only): ", clean_id, "Invalid ID, numbers only. Try again.")
    name = ask("Name (letters only): ", clean_name, "Invalid name, letters only. Try again.")
    department = choose_department()
    if is_registered(student_id):  # stop early, before asking for photos
        print("Student already exists")
        return
    images = get_images()
    if not images:
        print("Cancelled, nobody was registered")
        return
    if add_student(student_id, name, department, images):
        print("Done,", len(images), "image(s) saved for", name)


def main():
    init_db()
    while True:
        register_student()
        if not yes_no("Add another student? (y/n): "):
            break
    print("Goodbye")


if __name__ == "__main__":
    main()