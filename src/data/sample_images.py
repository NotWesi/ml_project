import os
import random
import shutil

# directory paths
SOURCE_DIR = "data/raw/bdd100k/images/100k/train"
TARGET_DIR = "../data/data/raw/sample_images"

NUM_SAMPLES = 300

# Create target folder
os.makedirs(TARGET_DIR, exist_ok=True)

# Get all images
all_images = [
    f for f in os.listdir(SOURCE_DIR)
    if f.lower().endswith((".jpg", ".png"))
]

print(f"Total images available: {len(all_images)}")

# Safety check
if len(all_images) < NUM_SAMPLES:
    raise ValueError("Not enough images to sample from.")

# Random sample
sampled_images = random.sample(all_images, NUM_SAMPLES)

# Copy images
for img in sampled_images:
    src_path = os.path.join(SOURCE_DIR, img)
    dst_path = os.path.join(TARGET_DIR, img)
    shutil.copy(src_path, dst_path)

print(f" Copied {NUM_SAMPLES} images to {TARGET_DIR}")