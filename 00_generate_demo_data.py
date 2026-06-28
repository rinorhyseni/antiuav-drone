"""
Demo Data Generator - Anti-UAV
================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga

Generates synthetic Anti-UAV style trajectories for pipeline testing.
Replace with real Anti-UAV data when available.

Classes:
    1 = Drone (active UAV trajectory)
    0 = No-drone (background / empty frames)
"""

import os
import numpy as np

OUT_DRONE = "data/trajectories/drone"
OUT_BG    = "data/trajectories/background"
N_DRONE   = 200
N_BG      = 200
FPS       = 30.0
SEED      = 42

os.makedirs(OUT_DRONE, exist_ok=True)
os.makedirs(OUT_BG,    exist_ok=True)
np.random.seed(SEED)


def drone_traj(n):
    """UAV: structured path, consistent speed, low angular variance."""
    angle = np.cumsum(np.random.normal(0, 0.04, n))
    speed = np.random.uniform(2.5, 5.0)
    x = np.cumsum(speed * np.cos(angle) + np.random.normal(0, 0.1, n)) + np.random.uniform(200, 800)
    y = np.cumsum(speed * np.sin(angle) + np.random.normal(0, 0.1, n)) + np.random.uniform(100, 600)
    # Some hovering behavior
    if np.random.random() > 0.5:
        h = n // 4
        x[:h] += np.cumsum(np.random.normal(0, 0.2, h))
        y[:h] += np.cumsum(np.random.normal(0, 0.2, h))
    t = np.arange(n) / FPS
    return np.stack([x, y, t], axis=1).astype(np.float32)


def background_traj(n):
    """No-drone: random noise around a near-stationary point (camera jitter)."""
    cx = np.random.uniform(100, 900)
    cy = np.random.uniform(100, 600)
    x  = cx + np.cumsum(np.random.normal(0, 0.3, n))
    y  = cy + np.cumsum(np.random.normal(0, 0.3, n))
    t  = np.arange(n) / FPS
    return np.stack([x, y, t], axis=1).astype(np.float32)


print("Generating Anti-UAV style demo trajectories...")
for i in range(N_DRONE):
    n = np.random.randint(50, 120)
    np.save(os.path.join(OUT_DRONE, f"seq{i:04d}_drone.npy"), drone_traj(n))

for i in range(N_BG):
    n = np.random.randint(50, 120)
    np.save(os.path.join(OUT_BG, f"seq{i:04d}_background.npy"), background_traj(n))

print(f"Generated: {N_DRONE} drone + {N_BG} background trajectories")
print("Replace with real Anti-UAV data: github.com/ZhaoJ9014/Anti-UAV")
