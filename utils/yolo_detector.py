"""
YOLOv8 Drone Detector
Runs YOLOv8 on video frames and feeds detections into the Kalman tracker.

For the portfolio project this module shows the full pipeline design.
To run with real video: provide your own drone footage or use the
DUT Anti-UAV / MAV-VID datasets (see README for download links).

Training your own YOLOv8 drone detector:
  1. Download DUT Anti-UAV dataset (free, Baidu Drive)
  2. Convert annotations to YOLO format with utils/convert_annotations.py
  3. Run: yolo train model=yolov8n.pt data=drone.yaml epochs=50 imgsz=640
  4. Replace model path below with your trained weights
"""

import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class YOLODroneDetector:
    """
    Wraps YOLOv8 for drone detection from video frames or webcam.
    Falls back to simulated detections if YOLO not loaded.

    Usage:
        detector = YOLODroneDetector('runs/detect/drone_yolo/weights/best.pt')
        for frame_detections in detector.stream('video.mp4'):
            tracked = mot.update(frame_detections)
            ...
    """

    # COCO class indices for objects that could be drones in a general model
    # When using a trained drone model, class 0 = drone
    DRONE_CLASSES = [0]  # 0 = person in COCO, replace with drone class in custom model

    CONFIDENCE_THRESHOLD = 0.45
    IOU_THRESHOLD        = 0.45

    def __init__(self, weights_path: str = 'yolov8n.pt'):
        self.weights_path = weights_path
        self.model = None
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO(weights_path)
                print(f"YOLOv8 loaded: {weights_path}")
            except Exception as e:
                print(f"Could not load YOLO weights: {e}. Using simulation mode.")

    def detect_frame(self, frame: np.ndarray) -> list[dict]:
        """
        Process one frame, return list of detection dicts.
        Each dict: {x, y, w, h, conf, class_id, bbox}
        """
        if self.model is None:
            return self._simulate_detections(frame)

        results = self.model(
            frame,
            conf=self.CONFIDENCE_THRESHOLD,
            iou=self.IOU_THRESHOLD,
            verbose=False
        )

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self.DRONE_CLASSES:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                detections.append({
                    'x':    cx,
                    'y':    cy,
                    'w':    x2 - x1,
                    'h':    y2 - y1,
                    'conf': float(box.conf[0]),
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'class': 'drone'
                })
        return detections

    def stream(self, source: str | int = 0):
        """
        Generator that yields detections per frame from video or webcam.
        source: path to video file, or 0 for webcam
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                detections = self.detect_frame(frame)
                yield frame, detections
        finally:
            cap.release()

    def annotate(self, frame: np.ndarray, detections: list[dict],
                 tracked_objects: list[dict]) -> np.ndarray:
        """Draw bounding boxes, track IDs, and threat colours on frame."""
        out = frame.copy()
        COLORS = {'hostile': (68, 68, 255), 'friendly': (50, 205, 50),
                  'bird': (0, 215, 255), 'unknown': (128, 128, 128)}

        for det in detections:
            if 'bbox' in det:
                x1, y1, x2, y2 = det['bbox']
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)

        for t in tracked_objects:
            x, y   = int(t['x']), int(t['y'])
            label  = t.get('label', 'unknown')
            color  = COLORS.get(label, (128, 128, 128))
            conf   = t.get('conf', 0)

            # Draw track history
            hist = t.get('history', [])
            for i in range(1, len(hist)):
                pt1 = (int(hist[i-1][0]), int(hist[i-1][1]))
                pt2 = (int(hist[i][0]),   int(hist[i][1]))
                cv2.line(out, pt1, pt2, color, 1, cv2.LINE_AA)

            # Draw forecast
            for fx, fy in t.get('forecast', [])[:10]:
                cv2.circle(out, (int(fx), int(fy)), 2, color, -1)

            cv2.circle(out, (x, y), 8, color, -1)
            cv2.putText(out, f"T{t['track_id']} {label.upper()} {conf:.0%}",
                        (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)
        return out

    def _simulate_detections(self, frame: np.ndarray) -> list[dict]:
        """Fallback: random detections when no model loaded."""
        n = np.random.randint(1, 4)
        h, w = frame.shape[:2]
        return [{'x': np.random.uniform(50, w-50),
                 'y': np.random.uniform(50, h-50),
                 'conf': np.random.uniform(0.5, 0.95),
                 'class': 'drone'} for _ in range(n)]


# ── Training helper ──────────────────────────────────────────
TRAINING_COMMAND = """
# ── Train your own YOLOv8 drone detector ──────────────────

# 1. Install
pip install ultralytics

# 2. Prepare dataset (YOLO format):
#    dataset/
#      images/train/*.jpg
#      images/val/*.jpg
#      labels/train/*.txt     <- x_center y_center w h (normalised)
#      labels/val/*.txt
#      drone.yaml

# 3. drone.yaml content:
#    path: ./dataset
#    train: images/train
#    val:   images/val
#    names: {0: drone}

# 4. Train
yolo train model=yolov8n.pt data=drone.yaml epochs=100 imgsz=640 batch=16

# 5. Validate
yolo val model=runs/detect/train/weights/best.pt data=drone.yaml

# 6. Inference on video
yolo predict model=runs/detect/train/weights/best.pt source=your_video.mp4

# ── Public drone datasets ──────────────────────────────────
# DUT Anti-UAV:    https://github.com/wangdongdut/DUT-Anti-UAV
# MAV-VID:         https://github.com/phil-bergmann/tracking_wo_bnw
# DroneRF:         https://www.kaggle.com/datasets/dalpozzolorenzo/dronerf
# USC Drone:       https://drone-dataset.usc.edu
# Roboflow Drones: https://universe.roboflow.com/search?q=drone
"""

if __name__ == '__main__':
    print(TRAINING_COMMAND)
