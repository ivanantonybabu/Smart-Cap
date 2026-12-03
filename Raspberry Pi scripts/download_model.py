from ultralytics import YOLO

print("Loading YOLOv8n model...")

model = YOLO("yolov8n.pt")

print("\nModel loaded successfully!")
print("Number of object classes:", len(model.names))

print("\nSome supported objects:")
for i in range(10):
    print(i, model.names[i])
