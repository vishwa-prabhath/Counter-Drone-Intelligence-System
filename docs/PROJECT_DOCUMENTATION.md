# Counter-Drone Intelligence System — Project Documentation

Generated: 2026-06-08

This document walks through the entire project, explaining design, data flow,
and every source file. It is intended as a learning resource for developers
who want to understand how the system works end-to-end.

---

## Overview

High-level pipeline:

- YOLOv8 detector extracts object detections per frame (bbox, confidence).
- A constant-acceleration Kalman filter-based `MultiObjectTracker` associates
  detections to tracks, smooths positions and produces short-term forecasts.
- A Bidirectional LSTM with attention classifies per-track sequences into
  `hostile`, `friendly`, `bird`, or `unknown`.
- A rule-based override escalates to `hostile` if forecasted trajectory
  breaches a protected zone.
- A Plotly Dash dashboard visualises tracks, forecasts, LSTM confidences,
  and alerts in real-time.

Files covered in this document:

- `README.md`
- `requirements.txt`
- `data/simulate_tracks.py`
- `models/train_lstm.py`
- `models/config.json`, `models/history.json`
- `tracker/kalman_tracker.py`
- `tracker/threat_engine.py`
- `utils/yolo_detector.py`
- `dashboard/app.py`

---

## README.md (Project summary)

- Contains architecture diagram, quick-start commands, dataset pointers,
  and project structure. Read this first to understand goals: generate
  synthetic tracks, train the LSTM, and run the dashboard.

Key takeaways:

- The classification model is a BiLSTM + Attention with reported val
  accuracy ~98.6%.
- The protected zone is centered at (500, 500) with radius 80 (project
  conventions used across code).

---

## requirements.txt

- Lists core Python dependencies required to run the project locally.
- Notable packages: `torch`, `ultralytics` (YOLOv8), `dash`, `plotly`,
  and `scikit-learn` for preprocessing.

Install note: create and activate a virtual environment, then `pip install -r requirements.txt`.

---

## data/simulate_tracks.py — Synthetic dataset generator

Purpose:

- Generates synthetic multi-frame tracks for four classes: `hostile`,
  `friendly`, `bird`, and `unknown`.
- Saves per-frame data to `data/tracks.parquet` and a per-track summary
  to `data/track_summary.parquet`.

Main functions and behavior:

- `hostile_track`, `friendly_track`, `bird_track`, `unknown_track`:
  Each returns a pandas DataFrame for a single track. Tracks are
  parameterised (start positions, radius, noise, altitude profiles).

- `build_df(track_id, x, y, alt, speed, label, n_frames)`:
  Constructs per-frame rows with columns used by the LSTM and dashboard:
  `['track_id','frame','x','y','altitude','speed','heading','dist_to_zone','approach_rate','label','timestamp']`.

- Generators loop: creates N tracks per label (configurable inside
  `generators`), concatenates them into one DataFrame and writes
  parquet files.

Why it matters:

- The synthetic tracks mimic kinematic behaviour so the LSTM can learn
  temporal patterns (approach rate, heading changes, etc.) without
  needing real annotated drone datasets.

Implementation notes:

- `approach_rate` is computed from distance to zone differences.
- `heading` uses arctan2 of consecutive frame displacements.
- Uses `numpy.random.seed(42)` for reproducibility.

---

## models/train_lstm.py — Training pipeline and model definition

Purpose:

- Prepare sequences from track frames, scale features, train a
  Bidirectional LSTM + Attention model, and save artifacts:
  `lstm_best.pt`, `scaler.pkl`, `label_encoder.pkl`, `history.json`, `config.json`.

Key constants:

- `SEQ_LEN = 30` — window size used for each sequence fed to the LSTM.
- `FEATURES` — `['x','y','altitude','speed','heading','dist_to_zone','approach_rate']`.

Important components:

- `build_sequences(df, scaler=None, fit_scaler=False)`:
  Slides a window of length `SEQ_LEN` using a hop of `SEQ_LEN // 2`.
  It returns arrays of sequences and labels (strings) for each window.

- `DroneTrackDataset` — simple PyTorch Dataset wrapper for sequences and labels.

- `AttentionLSTM(nn.Module)` — the model:
  - Bidirectional LSTM (hidden size 128, 2 layers, dropout)
  - Attention linear layer maps time-step outputs to a single attention score per timestep
  - Context vector is computed as weighted sum of LSTM outputs
  - Dense layers (`fc1` -> ReLU -> dropout -> `fc2`) to logits

- `train()` function:
  - Loads `data/tracks.parquet`.
  - Splits track IDs into train/test to avoid frame-level leakage.
  - Builds sequences, scales features using `StandardScaler` (fit on train only),
    encodes labels with `LabelEncoder`.
  - Trains using Adam, CrossEntropyLoss, gradient clipping and CosineAnnealingLR.
  - Saves the best model checkpoint based on validation accuracy and writes
    `scaler.pkl`, `label_encoder.pkl`, `history.json`, and `config.json`.

Training details and tips for extension:

- The architecture is standard for sequential classification with attention.
- To adapt to real data: ensure timestamps are consistent, add more features
  (e.g., acceleration, object class confidence), and carefully stratify per-track.

---

## models/config.json and models/history.json

- `config.json` stores training metadata: `seq_len`, `features`, `classes`, and `best_val_acc`.
- `history.json` stores epoch-by-epoch metrics (loss, train_acc, val_acc), useful
  to generate training plots in the dashboard.

---

## tracker/kalman_tracker.py — Kalman filter and multi-object tracker

Purpose:

- Implements a constant-acceleration Kalman filter with 6-D state
  vector `[x, y, vx, vy, ax, ay]` and a `MultiObjectTracker` that
  manages multiple `KalmanTracker` instances.

Key classes and methods:

- `KalmanTracker`:
  - `__init__(track_id, x, y)` initializes state with provided position
    and zero velocity/acceleration.
  - `predict()` applies the state transition `F` and updates covariance `P`.
  - `update(x_meas, y_meas)` performs the standard Kalman update step using `H`.
  - `forecast(n_steps)` returns future predicted positions by applying `F` without
    modifying the tracker's internal state (it copies the state for forecasting).
  - `history` stores observed positions; `predicted` stores the last forecast.

- `MultiObjectTracker`:
  - `update(detections)` accepts a list of detections `[{'x','y','conf','class'}]`.
  - Predicts all tracks, matches detections to tracks using nearest-neighbour
    distance (thresholded at 80 units), updates matched tracks, spawns new
    `KalmanTracker` instances for unmatched detections, and prunes lost tracks
    after `max_miss` frames.
  - Returns active tracks with smoothed states and forecasts (if they have
    at least `min_hits` observations).

Design notes:

- The constant-acceleration model captures smooth motion and short-term
  curvature; forecasting helps the threat engine decide if a track will
  enter the protected zone.
- Association strategy is simple nearest-neighbour; for crowded scenes replace
  with Hungarian assignment and a learned motion model if needed.

---

## tracker/threat_engine.py — Per-track inference + rule overrides

Purpose:

- Maintains a sliding buffer of the last `SEQ_LEN` per-track feature vectors,
  calls the trained LSTM to predict class probabilities, and applies rule-based
  overrides based on forecasted trajectories.

Main flow:

- On `classify(track_id, track_data)`:
  - Compute the per-frame feature vector with `_compute_features()` producing
    `[x, y, alt, speed, heading, dist, approach_rate]`.
  - Append to the track's buffer (a `deque` with maxlen = `SEQ_LEN`).
  - If the buffer length is small (< 5), return a rule-based label (`hostile`
    if distance < 150, else `unknown`) with a soft probability distribution.
  - Otherwise, pad the buffer to `SEQ_LEN`, apply the saved `scaler`, feed the
    tensor to the LSTM model, and compute softmax probabilities.
  - Rule override: if any forecast point among the next `N` steps falls inside
    the protected zone (plus margin), escalate the predicted label to `hostile`.

Outputs:

- Returns dict with: `label`, `confidence`, `probs`, `threat_level`, `color`,
  `dist_to_zone`, and `will_breach`.

Notes:

- The engine loads `scaler.pkl`, `label_encoder.pkl`, `lstm_best.pt`, and
  `config.json` at import time — ensure these artifacts exist before running
  the dashboard or inference.

---

## utils/yolo_detector.py — YOLOv8 integration and annotation helpers

Purpose:

- Wraps a YOLOv8 model (if `ultralytics` is installed) to run detection on
  frames; provides fallback simulated detections when the model is unavailable.
  Also contains frame annotation helper functions used for video debugging.

Key API:

- `YOLODroneDetector(weights_path='yolov8n.pt')`:
  - `detect_frame(frame)` → list of detection dicts with `x, y, w, h, conf, bbox, class`.
  - `stream(source)` → generator yielding `(frame, detections)` for video sources.
  - `annotate(frame, detections, tracked_objects)` → returns an annotated image.

Behavior notes:

- If `ultralytics` is not installed or the weights fail to load, the detector
  falls back to `_simulate_detections()` which returns random positions. This is
  useful for testing the downstream tracker and dashboard without a heavy model.

---

## dashboard/app.py — Plotly Dash real-time dashboard

Purpose:

- Runs a simulated real-time demo using `data/tracks.parquet`. The dashboard
  periodically advances a frame, sends detections to the tracker, classifies
  tracks with the `ThreatEngine`, and draws radar maps, confidence bars and
  alert feed entries.

Structure and important pieces:

- Loads `data/tracks.parquet` and picks a sample set of demo tracks for replay.
- Creates `MultiObjectTracker()` and `ThreatEngine()` instances.
- Dash layout defines KPI boxes, radar plot, confidence plot, alert feed,
  training history plot, and detection stats.
- `update` callback (triggered by `dcc.Interval`) does the simulation step:
  - Build per-frame `detections` from the demo DataFrames.
  - Feed to `mot.update(detections)` → get smoothed tracks.
  - For each demo track, extract history/forecast and call `threat_eng.classify()`.
  - Update KPIs, radar traces (history, forecast, current), confidence bars,
    and alert feed. Training history and stats are plotted from `models/history.json`.

Deployment note:

- The app reads files using absolute paths (e.g. `/home/claude/drone_detection/...`) in
  the repository examples. When running locally, ensure the working directory or
  these paths are adjusted to the workspace root, or run from the repository root.

---

## How to reproduce locally

1. Create and activate a Python venv (Python 3.10+ recommended).
2. `pip install -r requirements.txt`.
3. Generate synthetic data: `python data/simulate_tracks.py`.
4. Train the LSTM (optional, pre-trained weights included): `python models/train_lstm.py`.
5. Run the dashboard: `python dashboard/app.py` and open the URL printed (default `http://127.0.0.1:8051`).

Notes on runtimes:

- Training can be CPU or GPU; the training script uses `DEVICE = 'cpu'` by default.
- The dashboard uses demo tracks and does not require a working YOLO model — the
  `YOLODroneDetector` will simulate detections if `ultralytics` is missing.

---

## Recommended learning path (to understand the codebase end-to-end)

1. Run `data/simulate_tracks.py` and inspect `data/tracks.parquet` in a notebook.
2. Step through `tracker/kalman_tracker.py` with small synthetic detections to
   see how state, prediction, and update behave.
3. Study `models/train_lstm.py` — implement a small unit test that builds a
   single sequence and passes it through the `AttentionLSTM` to observe shapes.
4. Inspect `tracker/threat_engine.py` to understand buffering and rule overrides.
5. Run `dashboard/app.py` locally to connect all components and visualise outputs.

---

## Artifacts produced by this repository

- `data/tracks.parquet`, `data/track_summary.parquet`: synthetic dataset
- `models/lstm_best.pt`: model checkpoint
- `models/scaler.pkl`, `models/label_encoder.pkl`: preprocessing artifacts
- `models/history.json`, `models/config.json`: training metadata

---

## Appendix: Quick code walkthroughs (snippets and explanation)

- Kalman filter predict step (from `KalmanTracker.predict`):

  - Applies state transition: `self.x_state = self.F @ self.x_state`.
  - Propagates covariance: `self.P = self.F @ self.P @ self.F.T + self.Q`.

- Kalman update (from `KalmanTracker.update`):

  - Innovation: `y = z - H x`.
  - Innovation covariance: `S = H P H^T + R`.
  - Kalman gain: `K = P H^T S^{-1}`.
  - State update: `x = x + K y` and `P = (I - K H) P`.

- Attention computation (from `AttentionLSTM.forward`):

  - LSTM outputs `out` with shape `(B, T, 2H)`.
  - Attention logits: `self.attention(out)` → `(B, T, 1)`.
  - Normalise: `attn_w = softmax(..., dim=1)`.
  - Context: weighted sum `context = (out * attn_w).sum(dim=1)` → `(B, 2H)`.

---

If you'd like, I can now:

- Generate a single consolidated Markdown (`docs/PROJECT_DOCUMENTATION.md`) — done.
- Convert that Markdown to a PDF in the workspace and provide a download link (requires installing a small Python package for conversion). Please confirm whether you'd like me to attempt the conversion now.

If yes, I will convert the Markdown to a PDF and place it at `/Users/vishwagunathilake/Downloads/drone_detection/docs/Counter-Drone-Documentation.pdf`.
