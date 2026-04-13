from ultralytics import YOLO
import cv2

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# Run inference on a sample image
results = model("https://ultralytics.com/images/bus.jpg")

# Show results
for r in results:
    print(r.boxes)