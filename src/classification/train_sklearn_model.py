import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

DATA_DIR = "data/processed/vehicles"

IMG_SIZE = (64, 64)

X = []
y = []

def extract_features(image):
    # Resize
    image = cv2.resize(image, IMG_SIZE)

    # --- 1. Color Histogram ---
    hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8],
                        [0, 256, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # --- 2. HOG Features ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm="L2-Hys"
    )

    # Combine features
    return np.hstack([hist, hog_features])


# Load images
for label in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, label)

    if not os.path.isdir(class_dir):
        continue

    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        features = extract_features(image)

        X.append(features)
        y.append(label)

# Convert to arrays
X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# Train model (with class balancing)
model = SVC(kernel='linear', class_weight='balanced')

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(
    y_test,
    y_pred,
    labels=range(len(le.classes_)),
    target_names=le.classes_,
    zero_division=0
))