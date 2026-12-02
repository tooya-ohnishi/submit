import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
from ultralytics import YOLO

model = YOLO("best260408.pt")

cap = cv2.VideoCapture("ex5-26.mp4")

prev = {}

while cap.isOpened():
    # 動画から1フレーム読み込む
    success, frame = cap.read()
    # 動画の終わりに達したら終了する
    if not success:
        break

    results = model.track(frame, persist = True, conf=0.7, verbose=False)

    img = results[0].orig_img

    boxes = results[0].boxes

    count = 0
    moving_count = 0
    for box in boxes:
        if int(box.cls[0]) != 0:
            continue
        if box.id is None:
            continue
        track_id = int(box.id[0])
        count += 1
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if track_id in prev:
            px, py = prev[track_id]
            dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if dist >= 4:
                color = (0, 0, 255)
                moving_count += 1
            else:
                color = (0, 255, 0)
        else:
            color = (0, 255, 0)

        prev[track_id] = (cx, cy)

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            thickness=3,
        )


    if moving_count >= 3:
        cv2.putText(
            frame,
            "TEAM MOVING",
            (frame.shape[1]-300, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),                2
        )
    else:
        cv2.putText(
            frame,
            "TEAM STATIONARY",
            (frame.shape[1]-300, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("", img)
    # 'q'が押されたら途中で終了する
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()