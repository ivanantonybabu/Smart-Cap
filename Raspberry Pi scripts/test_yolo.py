from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Existing RealSense RGB image
image_path = "test/rgb_image.jpg"

print("Running object detection...")

results = model.predict(
    source=image_path,
    imgsz=320,
    conf=0.35,
    device="cpu",
    save=True,
    verbose=False
)

# Display detected objects in terminal
for result in results:
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            label = model.names[class_id]

            print(
                f"Detected: {label} | "
                f"Confidence: {confidence:.2f}"
            )

print("\nDetection completed!")
