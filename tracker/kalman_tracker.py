"""
Kalman Filter Tracker
Tracks detected objects across frames, smooths noisy positions,
and predicts future trajectory for threat assessment.

State vector: [x, y, vx, vy, ax, ay]
This is the same algorithm used in real anti-drone systems.
"""

import numpy as np
from collections import defaultdict


class KalmanTracker:
    """
    Constant-acceleration Kalman filter for 2D drone tracking.
    Predicts N frames ahead for trajectory forecasting.
    """

    def __init__(self, track_id: int, x: float, y: float):
        self.track_id   = track_id
        self.age        = 0
        self.hits       = 1
        self.miss_count = 0
        self.history    = []   # (x, y) observed positions
        self.predicted  = []   # (x, y) predicted future positions

        dt = 1.0
        # State transition matrix (x, y, vx, vy, ax, ay)
        self.F = np.array([
            [1, 0, dt, 0,  0.5*dt**2, 0        ],
            [0, 1, 0,  dt, 0,         0.5*dt**2],
            [0, 0, 1,  0,  dt,        0        ],
            [0, 0, 0,  1,  0,         dt       ],
            [0, 0, 0,  0,  1,         0        ],
            [0, 0, 0,  0,  0,         1        ],
        ])
        # Observation matrix (we observe x, y only)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ])
        self.R = np.eye(2) * 10.0    # measurement noise
        self.Q = np.eye(6) * 0.5     # process noise
        self.P = np.eye(6) * 100.0   # initial uncertainty

        # Initial state
        self.x_state = np.array([x, y, 0, 0, 0, 0], dtype=float)

    def predict(self) -> tuple:
        self.x_state = self.F @ self.x_state
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        return float(self.x_state[0]), float(self.x_state[1])

    def update(self, x_meas: float, y_meas: float):
        z = np.array([x_meas, y_meas])
        y_innov = z - self.H @ self.x_state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x_state = self.x_state + K @ y_innov
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.hits += 1
        self.miss_count = 0
        self.history.append((float(self.x_state[0]), float(self.x_state[1])))

    def forecast(self, n_steps: int = 20) -> list:
        """Predict n_steps ahead without updating state."""
        s = self.x_state.copy()
        preds = []
        for _ in range(n_steps):
            s = self.F @ s
            preds.append((float(s[0]), float(s[1])))
        self.predicted = preds
        return preds

    @property
    def velocity(self) -> float:
        return float(np.sqrt(self.x_state[2]**2 + self.x_state[3]**2))

    @property
    def heading(self) -> float:
        return float(np.degrees(np.arctan2(self.x_state[3], self.x_state[2])))


class MultiObjectTracker:
    """
    Manages multiple KalmanTrackers.
    Assigns detections to existing tracks via nearest-neighbour matching.
    """

    def __init__(self, max_miss: int = 5, min_hits: int = 2):
        self.trackers: dict[int, KalmanTracker] = {}
        self.next_id   = 0
        self.max_miss  = max_miss
        self.min_hits  = min_hits

    def update(self, detections: list[dict]) -> list[dict]:
        """
        detections: list of {'x': float, 'y': float, 'conf': float, 'class': str}
        returns:    list of active tracks with smoothed position + forecast
        """
        # Predict all existing tracks
        pred_positions = {}
        for tid, tracker in self.trackers.items():
            px, py = tracker.predict()
            pred_positions[tid] = (px, py)

        # Match detections to nearest track
        unmatched_dets = list(range(len(detections)))
        matched = {}

        for tid, (px, py) in pred_positions.items():
            best_dist, best_det = 999, None
            for di in unmatched_dets:
                d = detections[di]
                dist = np.sqrt((d['x'] - px)**2 + (d['y'] - py)**2)
                if dist < best_dist and dist < 80:  # 80px association threshold
                    best_dist, best_det = dist, di
            if best_det is not None:
                matched[tid] = best_det
                unmatched_dets.remove(best_det)

        # Update matched tracks
        for tid, di in matched.items():
            d = detections[di]
            self.trackers[tid].update(d['x'], d['y'])

        # Create new tracks for unmatched detections
        for di in unmatched_dets:
            d = detections[di]
            self.trackers[self.next_id] = KalmanTracker(self.next_id, d['x'], d['y'])
            self.next_id += 1

        # Remove lost tracks
        lost = [tid for tid, t in self.trackers.items() if tid not in matched and t.miss_count >= self.max_miss]
        for tid in lost:
            del self.trackers[tid]
        for tid in self.trackers:
            if tid not in matched:
                self.trackers[tid].miss_count += 1

        # Build output
        results = []
        for tid, tracker in self.trackers.items():
            if tracker.hits >= self.min_hits:
                forecast = tracker.forecast(20)
                results.append({
                    'track_id':  tid,
                    'x':         tracker.x_state[0],
                    'y':         tracker.x_state[1],
                    'velocity':  tracker.velocity,
                    'heading':   tracker.heading,
                    'history':   tracker.history[-30:],
                    'forecast':  forecast,
                    'hits':      tracker.hits,
                    'age':       tracker.age,
                })
        return results
