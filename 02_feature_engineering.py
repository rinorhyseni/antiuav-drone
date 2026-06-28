"""
Feature Engineering - Anti-UAV
================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga

Computes kinematic features from (x, y, t) trajectories.
Output shape per trajectory: (64, 7)
Features: x, y, speed, acceleration, angular_velocity, turning_radius, directional_entropy
Labels: 1 = drone, 0 = background
"""

import os
import numpy as np
from pathlib import Path
from scipy.stats import entropy as scipy_entropy
from scipy.signal import savgol_filter

SEQ_LEN   = 64
TRAJ_DIR  = "data/trajectories"
FEAT_DIR  = "data/features"
os.makedirs(FEAT_DIR, exist_ok=True)


def compute_features(xy, t):
    n  = len(xy)
    dt = np.diff(t, prepend=t[0])
    dt = np.where(dt < 1e-6, 1e-6, dt)

    dx = np.diff(xy[:,0], prepend=xy[0,0])
    dy = np.diff(xy[:,1], prepend=xy[0,1])

    speed   = np.sqrt(dx**2 + dy**2) / dt
    accel   = np.diff(speed, prepend=speed[0]) / dt
    angles  = np.arctan2(dy, dx)
    dangle  = (np.diff(angles, prepend=angles[0]) + np.pi) % (2*np.pi) - np.pi
    ang_vel = np.abs(dangle) / dt
    t_rad   = np.clip(speed / np.where(ang_vel < 1e-6, 1e-6, ang_vel), 0, 1000)

    # Directional entropy over sliding window of 10
    dir_entr = np.zeros(n)
    for i in range(n):
        win  = np.degrees(angles[max(0,i-9):i+1]) % 360
        hist, _ = np.histogram(win, bins=16, range=(0,360))
        hist = hist.astype(float) + 1e-9
        dir_entr[i] = scipy_entropy(hist / hist.sum())

    return np.stack([xy[:,0], xy[:,1], speed, accel, ang_vel, t_rad, dir_entr], axis=1)


def pad_or_truncate(arr, length=SEQ_LEN):
    n = len(arr)
    mask = np.zeros(length, dtype=np.float32)
    if n >= length:
        return arr[:length].astype(np.float32), np.ones(length, dtype=np.float32)
    out = np.zeros((length, arr.shape[1]), dtype=np.float32)
    out[:n] = arr
    mask[:n] = 1.0
    return out, mask


def normalize(feat, stats=None):
    if stats is None:
        stats = {}
        for i in range(feat.shape[1]):
            mn, mx = feat[:,i].min(), feat[:,i].max()
            stats[i] = (mn, mx)
    out = feat.copy()
    for i, (mn, mx) in stats.items():
        rng = mx - mn if mx - mn > 1e-9 else 1.0
        out[:,i] = (feat[:,i] - mn) / rng
    return out, stats


def build_dataset():
    drone_paths = sorted(Path(TRAJ_DIR, "drone").glob("*.npy"))
    bg_paths    = sorted(Path(TRAJ_DIR, "background").glob("*.npy"))

    X, M, Y = [], [], []
    for path, label in [(p, 1) for p in drone_paths] + [(p, 0) for p in bg_paths]:
        try:
            arr = np.load(path).astype(np.float32)
            xy, t = arr[:,:2], arr[:,2]
            if len(xy) >= 5:
                xy[:,0] = savgol_filter(xy[:,0], window_length=5, polyorder=2)
                xy[:,1] = savgol_filter(xy[:,1], window_length=5, polyorder=2)
            feat = compute_features(xy, t)
            feat, _ = normalize(feat)
            feat, mask = pad_or_truncate(feat)
            X.append(feat); M.append(mask); Y.append(label)
        except Exception as e:
            print(f"[WARN] {path.name}: {e}")

    X = np.array(X, dtype=np.float32)
    M = np.array(M, dtype=np.float32)
    Y = np.array(Y, dtype=np.int64)

    np.save(os.path.join(FEAT_DIR, "X.npy"), X)
    np.save(os.path.join(FEAT_DIR, "M.npy"), M)
    np.save(os.path.join(FEAT_DIR, "Y.npy"), Y)
    print(f"Dataset: {len(Y)} sequences | Drone: {Y.sum()} | Background: {(Y==0).sum()}")
    print(f"Feature shape: {X.shape}")
    return X, M, Y


if __name__ == "__main__":
    print("=== Feature Engineering ===")
    build_dataset()
