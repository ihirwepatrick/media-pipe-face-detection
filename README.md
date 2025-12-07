# 🎭 MediaPipe + LBPH Face Recognition

> **A cutting-edge real-time face recognition system** that combines Google's **MediaPipe** ML framework for ultra-accurate face detection with **LBPH** (Local Binary Pattern Histogram) for robust face recognition. Experience the power of 468-point facial landmark tracking with real-time recognition!

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install opencv-contrib-python mediapipe numpy scikit-learn
```

### 2. Collect Face Data

The dataset collection script uses **MediaPipe** to automatically detect and capture faces:

```bash
# Collect images for Person 1
python 01_create_dataset.py
# Enter ID: John
# Position yourself in front of camera
# MediaPipe will auto-capture faces every 500ms (up to 250 images)

# Collect images for Person 2
python 01_create_dataset.py
# Enter ID: Mary

# Tip: Collect 50-100+ images per person for best accuracy
# Move your head slightly, change expressions, vary angles
```

**What happens inside:**
- MediaPipe processes each frame and detects faces with confidence scores
- When a face is detected (confidence > 0.7), it automatically crops and saves the face region
- The 468-point face mesh is visualized in real-time so you can see MediaPipe working
- Images are saved to `dataset/{PersonID}/` directory

### 3. Train Model

Train the LBPH recognizer on your collected dataset:

```bash
python 03_train_model.py --val-split 0.2
```

**What happens inside:**
- Loads all face images from `dataset/` directory
- Converts to grayscale and resizes to 160x160 pixels (standardization)
- Splits data: 80% training, 20% validation (configurable)
- Trains LBPH recognizer using texture pattern analysis
- Validates on hold-out set and shows per-person accuracy
- Saves trained model to `models/lbph_face_model.yml` and label mapping to `models/lbph_label_map.pkl`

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

## ⚙️ Configuration & Advanced Options

### Recognition Threshold

LBPH returns a **confidence score** where **lower values = better matches**. Adjust the threshold to balance accuracy vs. false positives:

```bash
# Stricter matching (lower threshold = fewer false positives, but may miss some matches)
python 04_predict.py --threshold 50

# Default (balanced)
python 04_predict.py --threshold 70

# More lenient matching (higher threshold = more matches, but may have false positives)
python 04_predict.py --threshold 80
```

**How it works:** If LBPH confidence < threshold → person is recognized. If ≥ threshold → marked as "Unknown".

### MediaPipe Detection Confidence

Control how confident MediaPipe needs to be before detecting a face:

```bash
# More strict (fewer detections, but higher quality)
python 04_predict.py --confidence 0.8

# Default
python 04_predict.py --confidence 0.7

# More lenient (more detections, including partial faces)
python 04_predict.py --confidence 0.5
```

### Camera Selection

```bash
# Use default camera (usually 0)
python 04_predict.py --camera 0

# Use different camera (e.g., external USB camera)
python 04_predict.py --camera 1
```

### LBPH Training Parameters

Fine-tune the LBPH algorithm during training:

```bash
python 03_train_model.py \
    --radius 1 \           # Sampling radius (default: 1)
    --neighbors 8 \         # Number of sampling points (default: 8)
    --grid-x 8 \           # Horizontal grid cells (default: 8)
    --grid-y 8 \           # Vertical grid cells (default: 8)
    --val-split 0.2        # Validation split (default: 0.2)
```

**Parameter explanation:**
- **radius**: How far from each pixel to sample neighbors (affects texture detail)
- **neighbors**: Number of points sampled around each pixel (8 = standard, 16 = more detail)
- **grid-x/y**: How many cells to divide the face into (more cells = more detail but slower)

---

## 📁 Project Structure

```
mediapipe_face_mesh/
├── 01_create_dataset.py          # Dataset collection with MediaPipe
│   └─> Uses MediaPipe Face Detection + Mesh
│   └─> Auto-captures faces every 500ms
│   └─> Saves to dataset/{PersonID}/
│
├── 02_review_dataset.py          # Dataset review and cleanup tool
│   └─> Browse images with MediaPipe detection overlay
│   └─> Delete poor quality images
│   └─> Interactive navigation (arrow keys, play/pause)
│
├── 03_train_model.py             # LBPH model training
│   └─> Loads dataset, preprocesses images
│   └─> Trains LBPH recognizer
│   └─> Validates and saves model
│
├── 04_predict.py                 # Real-time face recognition
│   └─> MediaPipe detection + LBPH recognition
│   └─> Multi-face support
│   └─> Optional 468-point mesh overlay
│
├── dataset/                       # Training images (created by 01)
│   ├── John/
│   │   ├── John_1234567890.jpg
│   │   └── ...
│   └── Mary/
│       └── ...
│
└── models/                        # Trained models (created by 03)
    ├── lbph_face_model.yml        # LBPH recognizer model
    └── lbph_label_map.pkl         # Person ID → Name mapping
```

### Dataset Review Tool (`02_review_dataset.py`)

An interactive tool to review and clean your collected dataset:

- **MediaPipe Integration**: Each image is processed with MediaPipe to show face detection overlays
- **Navigation**: Use arrow keys or `p`/`n` to navigate, `space`/`s` to play/pause
- **Speed Control**: `+`/`-` to adjust autoplay speed
- **Deletion**: Press `d` to permanently delete poor quality images
- **Visual Feedback**: See MediaPipe detection confidence scores on each image

**Why review?** Removing blurry, poorly lit, or incorrectly cropped images improves training quality and recognition accuracy.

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

## 💡 Tips & Best Practices

### For Best Recognition Accuracy

**Dataset Collection:**
- **Quantity**: Collect 50-100+ images per person (more = better, but diminishing returns after ~150)
- **Variety**: Capture different:
  - Facial expressions (smile, neutral, serious)
  - Head angles (slight left/right turns, up/down)
  - Lighting conditions (if possible)
  - Distances (2-3 feet optimal)
- **Quality**: Ensure faces are clearly visible, well-lit, and in focus
- **Consistency**: Keep similar distance and angle during collection

**Training:**
- Review your dataset first (`02_review_dataset.py`) to remove blurry or poor-quality images
- Use validation split (default 20%) to monitor overfitting
- Aim for >85% validation accuracy per person

**Recognition:**
- Position yourself 2-3 feet from camera for optimal detection
- Ensure good lighting (MediaPipe works well in various conditions, but bright, even lighting is best)
- Face the camera directly for best results (LBPH works with slight angles but not extreme profiles)

### Troubleshooting

**Low Recognition Accuracy:**
- ✅ Collect more training images (aim for 100+ per person)
- ✅ Review and clean dataset (remove blurry/poor quality images)
- ✅ Ensure consistent face size in training images
- ✅ Try adjusting LBPH parameters (increase grid size for more detail)

**Too Many False Positives (Unknown faces recognized as known):**
- ✅ Lower the recognition threshold (e.g., `--threshold 50`)
- ✅ Collect more diverse training images
- ✅ Review validation results - if validation accuracy is low, model needs more/better data

**Missing Face Detections:**
- ✅ Lower MediaPipe confidence threshold (e.g., `--confidence 0.5`)
- ✅ Improve lighting conditions
- ✅ Move closer to camera (2-3 feet optimal)
- ✅ Ensure face is clearly visible and not partially occluded

**High False Negatives (Known faces not recognized):**
- ✅ Raise the recognition threshold (e.g., `--threshold 80`)
- ✅ Collect more training images with similar conditions to recognition environment
- ✅ Check if face size/angle in recognition matches training data

---

## 🛠️ Technology Stack

This project leverages cutting-edge computer vision and machine learning technologies:

- **[MediaPipe](https://mediapipe.dev/)** - Google's cross-platform ML framework
  - Face Detection: Lightweight CNN optimized for real-time performance
  - Face Mesh: 468-point 3D facial landmark detection
  - Runs efficiently on CPU without GPU acceleration
  
- **[OpenCV](https://opencv.org/)** - Computer vision library
  - `opencv-contrib-python`: Includes LBPH face recognizer
  - Image processing, camera capture, visualization
  
- **[LBPH (Local Binary Pattern Histogram)](https://docs.opencv.org/4.x/df/d25/classcv_1_1face_1_1LBPHFaceRecognizer.html)** - Texture-based recognition
  - Fast, memory-efficient algorithm
  - Robust to lighting variations
  - No deep learning required (classical CV approach)

- **NumPy** - Numerical computing for image arrays

- **scikit-learn** - Machine learning utilities (used for validation metrics)

## 📝 Requirements

```txt
opencv-contrib-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

**Installation:**
```bash
pip install opencv-contrib-python mediapipe numpy scikit-learn
```

**Note:** `opencv-contrib-python` is required (not just `opencv-python`) because it includes the LBPH face recognizer module.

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

## 🎯 Use Cases & Applications

This face recognition system is perfect for:

- **Access Control Systems** - Door entry, secure area access
- **Attendance Tracking** - Automated attendance for classes/meetings
- **Personal Projects** - Home automation, smart mirrors, personal assistants
- **Research & Education** - Learning computer vision, ML pipelines, face recognition
- **Prototyping** - Quick proof-of-concept for face recognition features
- **Edge Devices** - Runs efficiently on Raspberry Pi, embedded systems (no GPU needed!)

## ⚡ Performance Characteristics

- **Detection Speed**: ~30 FPS on standard hardware (Intel i5/i7, modern CPUs)
- **Recognition Speed**: < 10ms per face (LBPH is extremely fast)
- **Memory Usage**: 
  - Runtime: ~200-500 MB (MediaPipe + OpenCV)
  - Model Size: < 1 MB per trained model
- **Accuracy**: Typically 85-95% with 50-100 images per person
- **Hardware Requirements**: 
  - CPU: Modern multi-core processor (no GPU required!)
  - RAM: 2GB+ recommended
  - Camera: Any USB webcam (720p+ recommended)

**Why this hybrid approach?**
- MediaPipe (ML) for robust detection → Works in various conditions
- LBPH (classical CV) for fast recognition → No GPU needed, runs anywhere
- Best of both worlds: ML accuracy + classical speed!

---

## 📄 License

MIT License
#   m e d i a - p i p e - f a c e - d e t e c t i o n  
 