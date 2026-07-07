"""
Trajectory Extraction - Anti-UAV-RGBT Dataset
==============================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga

Reads trajectory coordinates from Anti-UAV-RGBT JSON annotations.
Each sequence folder contains visible.json and infrared.json with:
    {"gt_rect": [[x,y,w,h], ...], "exist": [0/1, ...]}
"""

import os
import json
import numpy as np
from pathlib import Path

DATASET_ROOT = "Anti-UAV-RGBT"
SPLITS       = ("train", "val", "test")
OUTPUT_DRONE = "data/trajectories/drone"
OUTPUT_BG    = "data/trajectories/background"
SPLIT_INFO   = "data/trajectories/split_info.json"
FPS          = 30.0
MIN_LEN      = 30
BG_THRESHOLD = 0.5   # exist ratio below this => background sequence
SEED         = 42

os.makedirs(OUTPUT_DRONE, exist_ok=True)
os.makedirs(OUTPUT_BG,    exist_ok=True)
np.random.seed(SEED)


def extract_from_json(json_path):
    with open(json_path) as f:
        data = json.load(f)

    gt_rect = data.get("gt_rect", [])
    exist   = data.get("exist",   [])

    drone_pts = []
    bg_pts    = []

    for frame_id, (rect, ex) in enumerate(zip(gt_rect, exist)):
        t = frame_id / FPS
        if ex == 1 and rect and len(rect) >= 4:
            cx = rect[0] + rect[2] / 2.0
            cy = rect[1] + rect[3] / 2.0
            drone_pts.append((cx, cy, t))
        else:
            bg_pts.append(t)

    exist_ratio = sum(exist) / max(len(exist), 1)
    return drone_pts, bg_pts, exist_ratio


def build_background_trajectory(bg_frame_times, n_total):
    """Near-stationary trajectory for no-drone sequences (camera jitter)."""
    if bg_frame_times:
        times = bg_frame_times
    else:
        times = [i / FPS for i in range(n_total)]

    if len(times) < MIN_LEN:
        return None

    cx = 640.0
    cy = 360.0
    n  = len(times)
    x  = cx + np.cumsum(np.random.normal(0, 0.3, n))
    y  = cy + np.cumsum(np.random.normal(0, 0.3, n))
    return np.stack([x, y, np.array(times, dtype=np.float32)], axis=1).astype(np.float32)


def process_dataset():
    split_info = {"train": {"drone": [], "background": []},
                  "val":   {"drone": [], "background": []},
                  "test":  {"drone": [], "background": []}}

    drone_count = 0
    bg_count    = 0

    for split in SPLITS:
        split_dir = Path(DATASET_ROOT, split)
        if not split_dir.exists():
            print(f"[WARN] Split directory not found: {split_dir}")
            continue

        for seq_dir in sorted(split_dir.iterdir()):
            if not seq_dir.is_dir():
                continue

            for modality in ("visible", "infrared"):
                json_path = seq_dir / f"{modality}.json"
                if not json_path.exists():
                    continue

                seq_name = f"{seq_dir.name}_{modality}"
                drone_pts, bg_pts, exist_ratio = extract_from_json(json_path)

                if exist_ratio >= BG_THRESHOLD:
                    if len(drone_pts) >= MIN_LEN:
                        fname = f"{seq_name}_drone.npy"
                        arr   = np.array(drone_pts, dtype=np.float32)
                        np.save(os.path.join(OUTPUT_DRONE, fname), arr)
                        split_info[split]["drone"].append(fname)
                        drone_count += 1
                else:
                    bg_arr = build_background_trajectory(bg_pts, len(bg_pts) + len(drone_pts))
                    if bg_arr is not None and len(bg_arr) >= MIN_LEN:
                        fname = f"{seq_name}_background.npy"
                        np.save(os.path.join(OUTPUT_BG, fname), bg_arr)
                        split_info[split]["background"].append(fname)
                        bg_count += 1

    with open(SPLIT_INFO, "w") as f:
        json.dump(split_info, f, indent=2)

    print(f"Extracted: {drone_count} drone sequences, {bg_count} background sequences")
    print(f"Split info saved to: {SPLIT_INFO}")
    for split in SPLITS:
        d = len(split_info[split]["drone"])
        b = len(split_info[split]["background"])
        print(f"  {split}: {d} drone, {b} background")


if __name__ == "__main__":
    print("=== Trajectory Extraction — Anti-UAV-RGBT ===")
    process_dataset()
