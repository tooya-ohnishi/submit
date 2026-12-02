import cv2
from ultralytics import YOLO

model = YOLO("best260408.pt")

cap = cv2.VideoCapture("ex5-26.mp4")

frame_no = 0

while cap.isOpened():
    # 動画から1フレーム読み込む
    success, frame = cap.read()
    # 動画の終わりに達したら終了する
    if not success:
        break
    frame_no += 1

    results = model.predict(frame, conf=0.55, verbose=False)

    img = results[0].orig_img

    boxes = results[0].boxes

    count = 0
    for box in boxes:
        if int(box.cls[0]) != 0:
            continue
        count += 1
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            thickness=3,
        )

    # 30フレームごとに検出数を表示する
    if frame_no % 30 == 0:
        print(f"フレーム{frame_no}: {count}個")

    cv2.imshow("", img)
    # 'q'が押されたら途中で終了する
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()