import os

import cv2

from face_detection import detect_faces, draw_faces

FOLDER = "test_images"

for name in sorted(os.listdir(FOLDER)):
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img = cv2.imread(os.path.join(FOLDER, name))
    if img is None:
        print(name, "-> could not read")
        continue

    res = detect_faces(img)
    confs = [round(c, 2) for c in res["confidences"]]
    print(name, "-> faces:", len(res["locations"]), "conf:", confs)

    cv2.imshow(name, draw_faces(img, res))
    key = cv2.waitKey(0)
    cv2.destroyAllWindows()
    if key == ord("q"):
        break