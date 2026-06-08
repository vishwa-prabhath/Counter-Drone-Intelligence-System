# ⬡ Counter-Drone Intelligence System

**Real-time aerial threat detection using YOLOv8 + Bidirectional LSTM + Kalman Filter**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://ultralytics.com)
[![Accuracy](https://img.shields.io/badge/LSTM_Accuracy-98.6%25-green)]()

---

## Problem Statement

Counter-UAS (Unmanned Aerial System) detection is one of the fastest-growing
areas in defence AI. This system addresses the core challenge:

> *Given radar/visual tracks from multiple aerial objects, classify each as
> **hostile / friendly / bird / unknown** and predict whether it will breach
> a protected zone — in real time.*

---

## System Architecture

```
Video / Radar Input
        │
        ▼
┌─────────────────────┐
│  YOLOv8 Detector    │  Object detection per frame (640×640)
│  (visual channel)   │  Outputs: bbox, confidence, class
└─────────┬───────────┘
          │ detections
          ▼
┌─────────────────────┐
│  Kalman Filter      │  Multi-object tracking
│  Multi-Object       │  State: [x, y, vx, vy, ax, ay]
│  Tracker            │  → smoothed position + 20-frame forecast
└─────────┬───────────┘
          │ track states
          ▼
┌─────────────────────────────────────────┐
│  Bidirectional LSTM + Attention         │
│  Input:  30-frame sequence              │
│  Features: x, y, altitude, speed,      │
│            heading, dist_to_zone,       │
│            approach_rate               │
│  Output: hostile / friendly / bird /   │
│          unknown (+ confidence)         │
└─────────┬───────────────────────────────┘
          │ threat classification
          ▼
┌─────────────────────┐
│  Rule-based Override│  If forecast trajectory breaches zone
│  + Alert Engine     │  → escalate to HOSTILE regardless of class
└─────────┬───────────┘
          │
          ▼
┌─────────────────────────────────────────┐
│  Plotly Dash Real-Time Dashboard        │
│  • Tactical radar map + trajectories   │
│  • LSTM confidence bars per track      │
│  • Threat alert feed                   │
│  • Training history + stats            │
└─────────────────────────────────────────┘
```

---

## Model Performance

| Metric        | Score  |
|---------------|--------|
| Val Accuracy  | 98.6%  |
| Hostile F1    | 1.00   |
| Friendly F1   | 0.98   |
| Bird F1       | 0.99   |
| Unknown F1    | 0.96   |
| Macro F1      | 0.98   |

Architecture: BiLSTM (128 hidden) → Attention → Dense(64) → Softmax(4)

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/counter-drone-detection
cd counter-drone-detection

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Generate synthetic track data
python data/simulate_tracks.py

# Train LSTM classifier
python models/train_lstm.py

# Launch real-time dashboard
python dashboard/app.py
# → http://127.0.0.1:8051
```

---

## Using Real Drone Datasets

### Option 1 — DUT Anti-UAV (recommended)
```bash
# Download from: https://github.com/wangdongdut/DUT-Anti-UAV
# 10,000+ annotated drone frames across 10 scenarios
```

### Option 2 — Roboflow Drone Dataset (easiest)
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
project = rf.workspace().project("drone-detection-xlgz8")
dataset = project.version(1).download("yolov8")
```

### Option 3 — DroneRF (RF signal data)
```
https://www.kaggle.com/datasets/dalpozzolorenzo/dronerf
Includes RF signals from 3 drone models at multiple distances.
```

---

## Training YOLOv8 Drone Detector

```bash
# Install
pip install ultralytics

# Train on your drone dataset
yolo train model=yolov8n.pt data=drone.yaml epochs=100 imgsz=640 batch=16

# Validate
yolo val model=runs/detect/train/weights/best.pt data=drone.yaml

# Run on video
yolo predict model=runs/detect/train/weights/best.pt source=drone_footage.mp4
```

Typical results on DUT Anti-UAV: mAP@50 ≈ 0.87–0.93 with YOLOv8m.

---

## Project Structure

```
drone_detection/
├── data/
│   ├── simulate_tracks.py      # Synthetic trajectory generator
│   ├── tracks.parquet          # 900 tracks × 90 frames
│   └── track_summary.parquet   # Per-track statistics
├── models/
│   ├── train_lstm.py           # BiLSTM + Attention training pipeline
│   ├── lstm_best.pt            # Best trained weights
│   ├── scaler.pkl              # Feature scaler
│   ├── label_encoder.pkl       # Class encoder
│   ├── history.json            # Training curves
│   └── config.json             # Model configuration
├── tracker/
│   ├── kalman_tracker.py       # Kalman filter + multi-object tracker
│   └── threat_engine.py        # LSTM inference + rule-based override
├── dashboard/
│   └── app.py                  # Plotly Dash real-time dashboard
├── utils/
│   └── yolo_detector.py        # YOLOv8 integration + training guide
├── requirements.txt
└── README.md
```

---

## Dashboard Features

| Panel | Description |
|---|---|
| Tactical Radar | Live radar map with track history, Kalman forecast trajectories, protected zone |
| LSTM Confidence | Per-track threat classification probability bars |
| Alert Feed | Rolling log of zone breach warnings with track ID + confidence |
| Training History | BiLSTM train/val accuracy curves |
| Detection Stats | Class distribution donut across all detections |

---

## Tech Stack

| Component | Technology |
|---|---|
| Object detection | YOLOv8 (Ultralytics) |
| Sequence model | Bidirectional LSTM + Attention (PyTorch) |
| Tracking | Kalman Filter (constant acceleration model) |
| Dashboard | Plotly Dash + Bootstrap |
| Simulation | NumPy trajectory generator |

---

## CV Description

> *Built a counter-drone threat detection system combining YOLOv8 object detection,
> constant-acceleration Kalman filter tracking (6D state vector), and a
> Bidirectional LSTM with attention achieving 98.6% classification accuracy
> across hostile / friendly / bird / unknown. Real-time Plotly Dash dashboard
> with trajectory forecasting and zone breach alerting.*

---

## Real-World Context

This system implements the core components used in deployed counter-UAS systems:

- **Detect**: YOLOv8 provides the visual detection layer (same as commercial systems)
- **Track**: Kalman filtering is the industry standard for radar/visual track fusion
- **Classify**: LSTM sequence modelling on kinematic features mirrors DARPA's LASSO programme approach
- **Alert**: Rule-based zone breach override ensures no hostile miss regardless of classifier output

---

*Built by Vishwa Gunathilake — [LinkedIn](https://linkedin.com) · [GitHub](https://github.com)*
