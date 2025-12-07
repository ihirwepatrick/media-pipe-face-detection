# 🎭 MediaPipe + LBPH Face Recognition

> **A cutting-edge real-time face recognition system** that combines Google's **MediaPipe** ML framework for ultra-accurate face detection with **LBPH** (Local Binary Pattern Histogram) for robust face recognition. Experience the power of 468-point facial landmark tracking with real-time recognition!

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install opencv-contrib-python mediapipe numpy scikit-learn
```

### 2. Collect Face Data

```bash
# Collect images for Person 1
python 01_create_dataset_mediapipe.py
# Enter ID: John

# Collect images for Person 2
python 01_create_dataset_mediapipe.py
# Enter ID: Mary

# Collect 50-100+ images per person
```

### 3. Train Model

```bash
python 03_train_model_lbph_mediapipe.py --val-split 0.2
```

### 4. Run Recognition

```bash
# Basic recognition
python 04_predict.py

# With face mesh visualization
python 04_predict.py --show-mesh

# On a single image
python 04_predict.py --image photo.jpg
```

---

## 📋 Complete Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Create Dataset (01_create_dataset.py)                    │
│    └─> MediaPipe detects faces → Auto-captures every 500ms │
│    └─> Saves cropped faces to dataset/{PersonID}/           │
│    └─> Real-time 468-point mesh visualization               │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Review Dataset (02_review_dataset.py) [Optional]         │
│    └─> Browse collected images with MediaPipe detection     │
│    └─> Delete poor quality/blurry images                    │
│    └─> Clean dataset for better training                    │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Train Model (03_train_model.py)                         │
│    └─> Loads all face images from dataset/                  │
│    └─> Preprocesses: Grayscale → Resize 160x160            │
│    └─> Trains LBPH recognizer with texture analysis         │
│    └─> Validates on hold-out set (20% default)             │
│    └─> Saves model to models/lbph_face_model.yml            │
└─────────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Recognize (04_predict.py)                                │
│    └─> MediaPipe detects faces in real-time                 │
│    └─> LBPH recognizes each face                            │
│    └─> Displays: Name, Confidence, Face Mesh (optional)     │
│    └─> Multi-face support with individual recognition       │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎮 Controls

### During Dataset Collection:

- `q` – Quit

### During Recognition:

- `q` – Quit
- `m` – Toggle face mesh overlay

### During Dataset Review:

- `←/→` or `p/n` – Navigate
- `d` – Delete image
- `q` – Quit

---

## ⚙️ Configuration

### Recognition Threshold

```bash
# Stricter matching (lower threshold)
python 04_predict.py --threshold 50

# More lenient matching (higher threshold)
python 04_predict.py --threshold 80
```

### Camera Selection

```bash
# Use different camera
python 04_predict.py --camera 1
```

---

## 📁 Project Structure

```
face_recognition_mediapipe/
├── 01_create_dataset.py    # Collect face images
├── 02_review_dataset.py    # Review and clean dataset
├── 03_train_model.py  # Train LBPH model
├── 04_predict.py                      # Real-time
├── dataset/                           # Training   images
│   ├── John/*.jpg
│   └── Mary/*.jpg
└── models/                            # Trained models
    ├── lbph_face_model.yml
    └── lbph_label_map.pkl
```

---

## ✨ Features

- 🎯 **MediaPipe Detection** – State-of-the-art ML-based face detection using Google's optimized CNN models
- 🕸️ **468-Point Face Mesh** – Real-time 3D facial landmark tracking with tesselation, contours, and iris detection
- ⚡ **Real-time Processing** – Live webcam recognition at 30+ FPS with minimal latency
- 👥 **Multi-Person Support** – Simultaneously detect and recognize multiple faces in a single frame
- 🎨 **Interactive Visualization** – Toggle 468-point face mesh overlay to see the ML pipeline in action
- 🧠 **LBPH Recognition** – Fast, memory-efficient texture-based recognition that works with small datasets
- 📊 **Confidence Scoring** – Real-time confidence metrics for each recognition (lower = better match)
- 🔧 **Highly Configurable** – Adjustable detection confidence, recognition thresholds, and LBPH parameters
- 💾 **Lightweight Models** – Trained models are typically < 1MB, perfect for edge deployment

---

## 💡 Tips

**For Best Results:**

- Collect 50-100+ images per person
- Use good lighting
- Try different angles and expressions
- Position yourself 2-3 feet from camera

**Troubleshooting:**

- If accuracy is low, collect more training images
- If too many false positives, lower the threshold
- If missing detections, raise MediaPipe confidence

---

## 📝 Requirements

```txt
opencv-contrib-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

---

## 🔬 How It Works (Under the Hood)

### The Recognition Pipeline

This system uses a **two-stage hybrid approach** that combines the best of both worlds:

#### Stage 1: Face Detection with MediaPipe 🎯

**MediaPipe** is Google's powerful ML framework that uses deep learning models to detect faces in real-time:

- **Face Detection Model**: Uses a lightweight but highly accurate CNN (Convolutional Neural Network) optimized for mobile and edge devices
- **468-Point Face Mesh**: Once a face is detected, MediaPipe extracts **468 precise 3D facial landmarks** including:
  - Face contours and boundaries
  - Eye contours and iris positions
  - Nose, mouth, and eyebrow positions
  - Full facial topology mesh
- **Real-time Performance**: Processes frames at 30+ FPS on standard hardware
- **Robust Detection**: Works across various lighting conditions, angles, and face sizes

**Inside `01_create_dataset.py`:**
- MediaPipe processes each webcam frame in RGB format
- Detects face bounding boxes with confidence scores (default: 0.7 threshold)
- Automatically crops and saves face regions every 500ms
- Visualizes the 468-point mesh overlay in real-time

#### Stage 2: Face Recognition with LBPH 🧠

**LBPH (Local Binary Pattern Histogram)** is a texture-based recognition algorithm:

- **How LBPH Works**:
  1. Divides the face image into a grid (default: 8x8 cells)
  2. For each cell, computes **Local Binary Patterns** - a texture descriptor that captures local image patterns
  3. Creates histograms of these patterns for each cell
  4. Compares histograms between training and test images
  5. Lower distance = better match (unlike typical ML where higher = better)

- **Why LBPH?**
  - **Robust to lighting changes**: Texture patterns are more stable than pixel values
  - **Fast inference**: No deep learning overhead, runs in milliseconds
  - **Memory efficient**: Stores compact histogram representations
  - **Works with small datasets**: Doesn't require thousands of images per person

**Inside `03_train_model.py`:**
- Loads all cropped face images from the dataset
- Converts to grayscale and resizes to 160x160 pixels
- Trains the LBPH recognizer with configurable parameters:
  - `radius`: Sampling radius (default: 1)
  - `neighbors`: Number of sampling points (default: 8)
  - `grid_x`, `grid_y`: Histogram grid dimensions (default: 8x8)
- Validates on a hold-out set (default: 20% split)
- Saves the trained model and label mapping

**Inside `04_predict.py`:**
- MediaPipe detects faces in real-time
- Each detected face is cropped, converted to grayscale, and resized to 160x160
- LBPH predicts the person's identity and returns a confidence score
- **Confidence interpretation**: Lower values = better match (typical threshold: 50-70)
- If confidence < threshold → Recognized person
- If confidence ≥ threshold → "Unknown"

### The Complete Flow

```
Webcam Frame
    ↓
MediaPipe Face Detection (CNN-based)
    ↓
Face Bounding Box + 468 Landmarks
    ↓
Crop Face Region
    ↓
Preprocess (Grayscale → Resize 160x160)
    ↓
LBPH Recognition (Texture Analysis)
    ↓
Identity + Confidence Score
    ↓
Visual Feedback (Bounding Box + Name + Mesh Overlay)
```

### Technical Highlights

- **Multi-face Support**: Can detect and recognize multiple faces simultaneously
- **Real-time Performance**: ~30 FPS on standard hardware
- **Memory Efficient**: LBPH models are lightweight (typically < 1MB)
- **Robust Recognition**: Works across different expressions, slight angle variations, and lighting conditions
- **Interactive Visualization**: Toggle 468-point face mesh overlay to see the ML magic in action!

---

## 📄 License

MIT License
