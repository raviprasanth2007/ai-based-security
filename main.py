import cv2
from ultralytics import YOLO
import winsound
import time
import numpy as np

def find_external_cam():
    for index in range(1, 5):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ External webcam FOUND at index {index}")
                return cap
        cap.release()
    return None

cap = find_external_cam()
if cap is None:
    print("❌ External webcam not working")
    exit()

model = YOLO("yolov8n.pt")

# YOLO → OUR LOGIC MAPPING
KNIFE_ALIASES = ["knife", "scissors", "fork"]
DRONE_ALIASES = ["airplane"]

CONF_THRESHOLD = 0.25

# 🔊 sound control
last_alert_time = 0
ALERT_DELAY = 2  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    results = model(frame, stream=True)

    threat_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < CONF_THRESHOLD:
                continue

            raw_label = model.names[cls].lower()
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 🔴 THREAT OBJECTS
            if raw_label in KNIFE_ALIASES or raw_label in DRONE_ALIASES:
                threat_detected = True

                if raw_label in KNIFE_ALIASES:
                    display_label = "KNIFE"
                else:
                    display_label = "DRONE"

                # Thick red box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)

                # Danger text
                text = f"DANGER : {display_label} {conf*100:.1f}%"
                cv2.putText(
                    frame, text, (x1, y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

                # ⚠ Danger triangle (simple & correct)
                triangle = np.array([
                    [x1, y2],
                    [x1 + 30, y2],
                    [x1 + 15, y2 - 30]
                ], np.int32)

                cv2.fillPoly(frame, [triangle], (0, 0, 255))

            elif raw_label == "person":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"Person {conf*100:.1f}%",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )

            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    frame, f"{raw_label} {conf*100:.1f}%",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
                )

    # 🔊 SOUND ALERT
    current_time = time.time()
    if threat_detected and (current_time - last_alert_time) > ALERT_DELAY:
        winsound.Beep(1000, 500)
        last_alert_time = current_time

    cv2.imshow("EXTERNAL Webcam Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
