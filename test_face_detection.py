import cv2

from face_detection import detect_faces, draw_faces

for name in ["single.jpg", "group.jpg"]:
    img = cv2.imread(name)
    if img is None:
        print("Image not found:", name)
        continue

    res = detect_faces(img)
    print(name, "faces:", len(res["locations"]))

    for i, face in enumerate(res["faces"], 1):
        cv2.imshow(f"Face {i}", face)

    cv2.imshow(name, draw_faces(img, res))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Camera could not be opened")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    res = detect_faces(frame)
    cv2.imshow("Camera", draw_faces(frame, res))

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()