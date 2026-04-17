from ultralytics import YOLO
import cv2
import os

# Load YOLO model
model = YOLO("yolov8n.pt")

# COCO class IDs for vehicles
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

input_folder = "data/raw/sample_images"
output_folder = "data/processed/vehicles"

# Create output directories
for cls_name in VEHICLE_CLASSES.values():
    os.makedirs(os.path.join(output_folder, cls_name), exist_ok=True)

# Process images
image_count = 0
crop_count = 0

for img_name in os.listdir(input_folder):
    img_path = os.path.join(input_folder, img_name)

    # Skip non-images
    if not img_name.lower().endswith((".jpg", ".png")):
        continue

    image = cv2.imread(img_path)
    if image is None:
        print(f"⚠️ Skipping unreadable image: {img_name}")
        continue

    results = model(img_path)

    for r in results:
        boxes = r.boxes

        for box in boxes:
            cls_id = int(box.cls[0])

            if cls_id in VEHICLE_CLASSES:
                label = VEHICLE_CLASSES[cls_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Ensure valid crop
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                save_dir = os.path.join(output_folder, label)
                os.makedirs(save_dir, exist_ok=True)

                save_path = os.path.join(
                    save_dir,
                    f"{img_name.split('.')[0]}_{crop_count}.jpg"
                )

                cv2.imwrite(save_path, crop)
                crop_count += 1

    image_count += 1

print(f" Processed {image_count} images")
print(f" Extracted {crop_count} vehicle crops")