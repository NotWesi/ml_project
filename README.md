# Vehicle Detection and Classification Pipeline

## Overview

This project builds an end-to-end machine learning pipeline for **vehicle detection and classification** using real-world driving data from BDD100K.

The pipeline combines:

* **Object detection (PyTorch + YOLO)** to locate vehicles in images
* **Image classification (TensorFlow CNN)** to classify vehicle types
* **Classical ML (scikit-learn SVM)** as a baseline using engineered features

---

## 🧠 Key Features

* End-to-end ML pipeline: **data → detection → preprocessing → training → evaluation**
* Multi-framework integration:

  * PyTorch (YOLO)
  * TensorFlow (CNN)
  * scikit-learn (SVM)
* Feature engineering using:

  * Histogram of Oriented Gradients (HOG)
  * Color histograms
* Handling real-world challenges:

  * Class imbalance
  * Evaluation inconsistencies
  * Data pipeline automation

---

## Project Structure

```bash
ml_project/
│
├── src/
│   ├── data/
│   │   └── sample_images.py
│   ├── detection/
│   │   ├── test_yolo.py
│   │   └── extract_vehicles.py
│   └── classification/
│       ├── train_tf_model.py
│       └── train_sklearn_model.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   └── models/
│
├── requirements.txt
└── README.md
```

---

## Pipeline

### 1. Data Sampling

Randomly sample images from the BDD100K dataset:

```bash
python src/data/sample_images.py
```

### 2. Vehicle Detection (PyTorch + YOLO)

Detect vehicles and crop bounding boxes:

```bash
python src/detection/extract_vehicles.py
```

### 3. Classification

#### TensorFlow CNN

```bash
python src/classification/train_tf_model.py
```

#### scikit-learn SVM (HOG + Color Histograms)

```bash
python src/classification/train_sklearn_model.py
```

---

## Results

### Model Performance Comparison

| Model                  | Accuracy | Notes                                |
| ---------------------- | -------- | ------------------------------------ |
| TensorFlow CNN         | ~90–91%  | Strong generalization across classes |
| SVM (HOG + Histograms) | ~87–88%  | Struggles with minority classes      |

---

## Key Insights

* Deep learning models outperform classical ML on raw image data.
* Feature engineering (HOG + color histograms) improves classical model performance but is limited compared to CNNs.
* Class imbalance significantly impacts model performance, especially for minority vehicle types.
* Increasing dataset size improves generalization but does not fully solve imbalance issues.

---

## Challenges

* **Class imbalance** (cars dominate dataset)
* Limited samples for certain classes (e.g., motorcycles, buses)
* Evaluation inconsistencies due to uneven class distribution

---

## Future Improvements

* Apply data augmentation for minority classes
* Use transfer learning (e.g., pretrained CNNs)
* Implement more advanced detection models
* Improve dataset balancing strategies

---

## Tech Stack

* Python
* TensorFlow
* PyTorch (YOLO)
* scikit-learn
* OpenCV
* NumPy

---

## Takeaways

This project demonstrates how combining **deep learning, classical ML, and computer vision pipelines** can solve real-world problems while highlighting the importance of **data quality and distribution** in machine learning systems.
