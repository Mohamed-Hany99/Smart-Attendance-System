import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")
CONFIG_PATH = os.path.join(BASE_DIR, "models", "deploy.prototxt")

_net = None


def _get_net():
    global _net
    if _net is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(CONFIG_PATH)):
            raise FileNotFoundError("Model files not found in /models")
        _net = cv2.dnn.readNetFromCaffe(CONFIG_PATH, MODEL_PATH)
    return _net


def detect_faces(frame, conf_threshold=0.7, nms_threshold=0.1, face_size=(160, 160)):
    result = {"locations": [], "confidences": [], "faces": []}

    if frame is None or frame.size == 0:
        return result

    net = _get_net()
    h_img, w_img = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()

    boxes, confs = [], []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w_img, h_img, w_img, h_img])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        w, h = x2 - x1, y2 - y1
        if w <= 10 or h <= 10:
            continue
        boxes.append([x1, y1, w, h])
        confs.append(conf)

    if not boxes:
        return result

    indices = cv2.dnn.NMSBoxes(boxes, confs, conf_threshold, nms_threshold)
    for idx in np.array(indices).flatten():
        x, y, w, h = boxes[idx]
        face = frame[y:y + h, x:x + w]
        if face.size == 0:
            continue
        result["locations"].append((x, y, w, h))
        result["confidences"].append(confs[idx])
        result["faces"].append(cv2.resize(face, face_size))

    return result


def draw_faces(frame, result):
    for i, ((x, y, w, h), c) in enumerate(
            zip(result["locations"], result["confidences"]), 1):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{i} ({c:.2f})", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame