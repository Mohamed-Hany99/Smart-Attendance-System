import os
import pickle
import sqlite3
import cv2
import numpy as np

from face_detection import detect_faces

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SFACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "dataset", "students")
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "students.db")
DEFAULT_EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings.pkl")
DEFAULT_THRESHOLD = 0.40

_recognizer = None


def _get_recognizer():
    global _recognizer
    if _recognizer is None:
        if not os.path.exists(SFACE_MODEL_PATH):
            raise FileNotFoundError(f"SFace model not found at: {SFACE_MODEL_PATH}")
        _recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")
    return _recognizer


def get_embedding(face_img):
    if face_img is None or face_img.size == 0:
        return None

    recognizer = _get_recognizer()
    face_resized = cv2.resize(face_img, (112, 112))
    embedding = recognizer.feature(face_resized)
    embedding = embedding.flatten().astype(np.float32)

    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding


def _load_students_info(db_path=DEFAULT_DB_PATH):
    students = {}
    if not os.path.exists(db_path):
        return students

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        rows = cursor.execute(
            "SELECT student_id, name, department FROM students"
        ).fetchall()
        for student_id, name, department in rows:
            students[str(student_id)] = {
                "name": name,
                "department": department,
            }
    finally:
        conn.close()

    return students


def save_embeddings(embeddings_db, save_path=DEFAULT_EMBEDDINGS_PATH):
    with open(save_path, "wb") as f:
        pickle.dump(embeddings_db, f)


def load_embeddings(load_path=DEFAULT_EMBEDDINGS_PATH):
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Embeddings file not found at: {load_path}")
    with open(load_path, "rb") as f:
        return pickle.load(f)


def build_embeddings_db(
    dataset_dir=DEFAULT_DATASET_DIR,
    db_path=DEFAULT_DB_PATH,
    save_path=DEFAULT_EMBEDDINGS_PATH,
):
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset folder not found at: {dataset_dir}")

    students_info = _load_students_info(db_path)
    embeddings_db = {}

    for student_id in sorted(os.listdir(dataset_dir)):
        student_folder = os.path.join(dataset_dir, student_id)
        if not os.path.isdir(student_folder):
            continue

        student_embeddings = []
        for filename in sorted(os.listdir(student_folder)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(student_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            detection = detect_faces(img)
            if len(detection["faces"]) != 1:
                print(f"[SKIP] {img_path}: found {len(detection['faces'])} faces (expected 1)")
                continue

            emb = get_embedding(detection["faces"][0])
            if emb is not None:
                student_embeddings.append(emb)

        if not student_embeddings:
            print(f"[WARN] No valid face images for student '{student_id}'")
            continue

        mean_emb = np.mean(student_embeddings, axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        info = students_info.get(student_id, {"name": student_id, "department": ""})
        embeddings_db[student_id] = {
            "embedding": mean_emb,
            "name": info["name"],
            "department": info["department"],
            "num_images": len(student_embeddings),
        }

    save_embeddings(embeddings_db, save_path)
    return embeddings_db


def recognize_face(face_img, embeddings_db, threshold=DEFAULT_THRESHOLD):
    unknown_result = {
        "student_id": None,
        "name": "Unknown",
        "department": "",
        "confidence": 0.0,
        "matched": False,
    }

    if not embeddings_db:
        return unknown_result

    emb = get_embedding(face_img)
    if emb is None:
        return unknown_result

    best_score = -1.0
    best_id = None
    best_info = None

    for student_id, data in embeddings_db.items():
        score = float(np.dot(emb, data["embedding"]))
        if score > best_score:
            best_score = score
            best_id = student_id
            best_info = data

    if best_id is not None and best_score >= threshold:
        return {
            "student_id": best_id,
            "name": best_info["name"],
            "department": best_info["department"],
            "confidence": round(best_score, 4),
            "matched": True,
        }

    unknown_result["confidence"] = round(max(best_score, 0.0), 4)
    return unknown_result


def recognize_frame(frame, embeddings_db, threshold=DEFAULT_THRESHOLD):
    detection = detect_faces(frame)
    results = []

    for loc, det_conf, face in zip(
        detection["locations"], detection["confidences"], detection["faces"]
    ):
        rec = recognize_face(face, embeddings_db, threshold=threshold)
        rec["location"] = loc
        rec["detection_confidence"] = round(det_conf, 4)
        results.append(rec)

    return results


def draw_recognitions(frame, results):
    output = frame.copy()
    for r in results:
        x, y, w, h = r["location"]
        color = (0, 255, 0) if r["matched"] else (0, 0, 255)
        label = f"{r['name']} ({r['confidence']:.2f})"
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            output,
            label,
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return output
