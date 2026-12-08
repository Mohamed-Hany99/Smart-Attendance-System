import cv2
from face_recognition import (
    build_embeddings_db,
    load_embeddings,
    recognize_frame,
    draw_recognitions,
)

embeddings_db = build_embeddings_db()
print("Saved students:", list(embeddings_db.keys()))

embeddings_db = load_embeddings()
for sid, info in embeddings_db.items():
    print(f" - {sid}: {info['name']} ({info['department']}) | images={info['num_images']}")


for name in ["single.jpg", "group.jpg"]:
    img = cv2.imread(name)
    if img is None:
        print("Image not found:", name)
        continue

    results = recognize_frame(img, embeddings_db)
    print(f"\nResults for {name}:")
    for r in results:
        print(" ", r)

    cv2.imshow(name, draw_recognitions(img, results))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Camera could not be opened")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = recognize_frame(frame, embeddings_db)
    cv2.imshow("Face Recognition", draw_recognitions(frame, results))

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
