"""
Drone Threat Inference Engine
Combines:
  - Kalman filter multi-object tracker (smooth + forecast)
  - LSTM classifier (threat classification)
  - Rule-based override (proximity alert)
"""

import sys
sys.path.insert(0, '/home/claude/drone_detection')

import numpy as np
import torch
import joblib
import json
from collections import deque
from models.train_lstm import AttentionLSTM, FEATURES, SEQ_LEN, DEVICE

# ── Load model artifacts ────────────────────────────────────
scaler = joblib.load('/home/claude/drone_detection/models/scaler.pkl')
le     = joblib.load('/home/claude/drone_detection/models/label_encoder.pkl')

with open('/home/claude/drone_detection/models/config.json') as f:
    cfg = json.load(f)

model = AttentionLSTM(
    input_size=len(FEATURES), hidden_size=128,
    num_layers=2, num_classes=len(le.classes_))
model.load_state_dict(
    torch.load('/home/claude/drone_detection/models/lstm_best.pt',
               map_location=DEVICE))
model.eval()

CLASSES      = cfg['classes']
ZONE_CENTER  = (500, 500)
ZONE_RADIUS  = 80
THREAT_COLORS = {
    'hostile':  '#EF4444',
    'friendly': '#22C55E',
    'bird':     '#F59E0B',
    'unknown':  '#6B7280',
}
THREAT_LEVELS = {'hostile': 'CRITICAL', 'unknown': 'CAUTION',
                 'bird': 'CLEAR', 'friendly': 'CLEAR'}


class ThreatEngine:
    """
    Per-track sliding window of features → LSTM classification.
    Maintains a rolling buffer of the last SEQ_LEN frames per track.
    """

    def __init__(self):
        # track_id -> deque of feature vectors
        self.buffers: dict[int, deque] = {}

    def _compute_features(self, track_data: dict) -> list:
        x, y     = track_data['x'], track_data['y']
        vx       = track_data.get('vx', 0)
        vy       = track_data.get('vy', 0)
        alt      = track_data.get('altitude', 80)
        cx, cy   = ZONE_CENTER
        dist     = np.sqrt((x - cx)**2 + (y - cy)**2)
        heading  = np.degrees(np.arctan2(vy, vx)) if (vx or vy) else 0
        speed    = np.sqrt(vx**2 + vy**2)

        hist = track_data.get('history', [])
        if len(hist) >= 2:
            px, py = hist[-2]
            approach_rate = np.sqrt((x-cx)**2 + (y-cy)**2) - np.sqrt((px-cx)**2 + (py-cy)**2)
        else:
            approach_rate = 0.0

        return [x, y, alt, speed, heading, dist, approach_rate]

    def classify(self, track_id: int, track_data: dict) -> dict:
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=SEQ_LEN)

        feat = self._compute_features(track_data)
        self.buffers[track_id].append(feat)

        buf = self.buffers[track_id]
        if len(buf) < 5:
            # Not enough history yet — rule-based fallback
            dist = feat[5]
            label = 'hostile' if dist < 150 else 'unknown'
            probs = {c: 0.25 for c in CLASSES}
            probs[label] = 0.6
        else:
            # Pad to SEQ_LEN if needed
            seq = list(buf)
            while len(seq) < SEQ_LEN:
                seq = [seq[0]] + seq
            seq_arr = np.array(seq, dtype=np.float32)  # (SEQ_LEN, n_feat)
            seq_scaled = scaler.transform(seq_arr).reshape(1, SEQ_LEN, len(FEATURES))
            tensor = torch.FloatTensor(seq_scaled).to(DEVICE)

            with torch.no_grad():
                logits = model(tensor)
                probs_t = torch.softmax(logits, dim=1)[0].numpy()

            probs = {c: float(p) for c, p in zip(CLASSES, probs_t)}
            label = CLASSES[int(np.argmax(probs_t))]

        # Rule override: if forecast hits zone → escalate to hostile
        forecasts = track_data.get('forecast', [])
        cx, cy = ZONE_CENTER
        for fx, fy in forecasts[:10]:
            if np.sqrt((fx - cx)**2 + (fy - cy)**2) < ZONE_RADIUS + 30:
                if label != 'hostile':
                    label = 'hostile'
                    probs['hostile'] = max(probs.get('hostile', 0), 0.75)
                break

        dist_now = feat[5]
        return {
            'label':       label,
            'confidence':  probs.get(label, 0),
            'probs':       probs,
            'threat_level': THREAT_LEVELS[label],
            'color':       THREAT_COLORS[label],
            'dist_to_zone': float(dist_now),
            'will_breach': dist_now < ZONE_RADIUS + 50,
        }
