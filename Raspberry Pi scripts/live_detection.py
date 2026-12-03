import cv2
import time
import torch
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------

MODEL_PATH = "yolov8n.pt"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

YOLO_SIZE = 320
CONFIDENCE = 0.40
CPU_THREADS = 2
FRAME_SKIP = 1

# ------------------------------------------------

torch.set_num_threads(CPU_THREADS)

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("YOLO model loaded!")

# Initialize Logitech webcam
camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open Logitech camera. Check CAMERA_INDEX."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

# Request MJPEG to reduce USB bandwidth
camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

print("Logitech camera connected!")

window_name = "SMART CAP - OBJECT DETECTION"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 960, 720)

frame_count = 0
inference_count = 0
latest_result = None
inference_time = 0

start_time = time.time()

try:
    while True:

        ret, frame = camera.read()

        if not ret:
            print("Camera frame not received.")
            break

        frame_count += 1

        # Run YOLO on alternate frames
        if frame_count % (FRAME_SKIP + 1) == 1:

            t1 = time.perf_counter()

            results = model.predict(
                source=frame,
                imgsz=YOLO_SIZE,
                conf=CONFIDENCE,
                device="cpu",
                max_det=10,
                verbose=False
            )

            latest_result = results[0]

            inference_time = time.perf_counter() - t1
            inference_count += 1

        display_frame = frame.copy()
        object_count = 0

        if latest_result is not None:

            for box in latest_result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                label = model.names[class_id]

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0]
                )

                cv2.rectangle(
                    display_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"{label} {confidence:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                object_count += 1

        elapsed = max(time.time() - start_time, 0.001)

        camera_fps = frame_count / elapsed
        inference_fps = inference_count / elapsed

        cv2.putText(
            display_frame,
            f"Camera FPS: {camera_fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Inference FPS: {inference_fps:.1f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Inference: {inference_time * 1000:.0f} ms",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Objects: {object_count}",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(window_name, display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

except KeyboardInterrupt:
    print("Detection interrupted.")

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Smart Cap detection stopped.")
