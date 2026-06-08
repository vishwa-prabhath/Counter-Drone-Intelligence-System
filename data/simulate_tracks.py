"""
Drone Track Simulator
Generates realistic flight trajectories for training and demo.
In production: replace with DUT Anti-UAV / MAV-VID / DroneRF dataset.

Track types:
  - Hostile:  direct approach toward protected zone, erratic, fast
  - Friendly: perimeter patrol, steady speed, predictable
  - Bird:     random thermal soaring, slow, altitude variation
  - Unknown:  mixed patterns
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

np.random.seed(42)

ZONE_CENTER = (500, 500)   # protected zone centre (pixels / metres)
ZONE_RADIUS = 80

def add_noise(arr, sigma=2.0):
    return arr + np.random.normal(0, sigma, arr.shape)

def hostile_track(track_id, n_frames=90):
    """Drone flying directly toward protected zone — fast, direct, slight zigzag"""
    start = np.array([np.random.uniform(50, 200), np.random.uniform(50, 200)])
    end   = np.array(ZONE_CENTER) + np.random.normal(0, 15, 2)
    t = np.linspace(0, 1, n_frames)
    x = start[0] + (end[0] - start[0]) * t + np.sin(t * 6) * 8
    y = start[1] + (end[1] - start[1]) * t + np.cos(t * 4) * 6
    alt = 120 - t * 80 + np.random.normal(0, 3, n_frames)  # descending
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    speed = np.append(speed, speed[-1])
    return build_df(track_id, x, y, alt, speed, 'hostile', n_frames)

def friendly_track(track_id, n_frames=90):
    """Authorised patrol drone — circular perimeter, steady, slow"""
    cx, cy = ZONE_CENTER
    radius = np.random.uniform(180, 260)
    theta_start = np.random.uniform(0, 2*np.pi)
    theta = np.linspace(theta_start, theta_start + np.random.uniform(np.pi, 2*np.pi), n_frames)
    x = cx + radius * np.cos(theta) + np.random.normal(0, 2, n_frames)
    y = cy + radius * np.sin(theta) + np.random.normal(0, 2, n_frames)
    alt = np.full(n_frames, 80) + np.random.normal(0, 2, n_frames)
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    speed = np.append(speed, speed[-1])
    return build_df(track_id, x, y, alt, speed, 'friendly', n_frames)

def bird_track(track_id, n_frames=90):
    """Bird — random walk, slow, altitude variation (thermals)"""
    x = np.cumsum(np.random.normal(0, 4, n_frames)) + np.random.uniform(100, 800)
    y = np.cumsum(np.random.normal(0, 4, n_frames)) + np.random.uniform(100, 800)
    alt = 60 + np.cumsum(np.random.normal(0, 1.5, n_frames))
    alt = np.clip(alt, 20, 150)
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    speed = np.append(speed, speed[-1])
    return build_df(track_id, x, y, alt, speed, 'bird', n_frames)

def unknown_track(track_id, n_frames=90):
    """Ambiguous trajectory — could be anything"""
    x = np.cumsum(np.random.normal(2, 5, n_frames)) + np.random.uniform(100, 600)
    y = np.cumsum(np.random.normal(1, 5, n_frames)) + np.random.uniform(100, 600)
    alt = 90 + np.cumsum(np.random.normal(0, 2, n_frames))
    alt = np.clip(alt, 10, 200)
    speed = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    speed = np.append(speed, speed[-1])
    return build_df(track_id, x, y, alt, speed, 'unknown', n_frames)

def build_df(track_id, x, y, alt, speed, label, n_frames):
    cx, cy = ZONE_CENTER
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    heading = np.degrees(np.arctan2(np.diff(y, prepend=y[0]),
                                     np.diff(x, prepend=x[0])))
    # Approach rate (negative = closing in)
    approach_rate = np.diff(dist, prepend=dist[0])

    return pd.DataFrame({
        'track_id':     track_id,
        'frame':        range(n_frames),
        'x':            add_noise(x),
        'y':            add_noise(y),
        'altitude':     np.clip(alt, 0, 300),
        'speed':        speed,
        'heading':      heading,
        'dist_to_zone': dist,
        'approach_rate':approach_rate,
        'label':        label,
        'timestamp':    pd.date_range('2026-01-01', periods=n_frames, freq='100ms')
    })

# ── Generate dataset ────────────────────────────────────────
generators = {
    'hostile':  (hostile_track,  300),
    'friendly': (friendly_track, 250),
    'bird':     (bird_track,     200),
    'unknown':  (unknown_track,  150),
}

all_tracks = []
track_id = 0
for label, (gen_fn, count) in generators.items():
    for _ in range(count):
        all_tracks.append(gen_fn(track_id))
        track_id += 1

df = pd.concat(all_tracks, ignore_index=True)
df.to_parquet('/home/claude/drone_detection/data/tracks.parquet', index=False)

# Track-level summary (one row per track)
summary = df.groupby(['track_id', 'label']).agg(
    min_dist=('dist_to_zone', 'min'),
    max_speed=('speed', 'max'),
    mean_speed=('speed', 'mean'),
    mean_alt=('altitude', 'mean'),
    max_approach_rate=('approach_rate', 'min'),  # most negative = fastest approach
    n_frames=('frame', 'count')
).reset_index()
summary.to_parquet('/home/claude/drone_detection/data/track_summary.parquet', index=False)

print(f"Tracks generated: {track_id}")
print(f"Total frames:     {len(df):,}")
print(df.groupby('label')['track_id'].nunique().to_string())
