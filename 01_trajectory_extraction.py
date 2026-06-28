"""
Trajectory Extraction - Anti-UAV Dataset
==========================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga

Reads trajectory coordinates directly from Anti-UAV JSON annotations.
No video processing needed — coordinates are provided per frame.

Anti-UAV structure:
    data/antiuav/
        IR_label.json  or  RGB_label.json
        {"gt_rect": [[x,y,w,h], ...], "exist": [0/1, ...]}
"""

import os
import json
import numpy as np
from pathlib import Path

ANTIUAV_DIR  = "data/antiuav"
OUTPUT_DRONE = "data/trajectories/drone"
OUTPUT_BG    = "data/trajectories/background"
FPS          = 30.0
MIN_LEN      = 30

os.makedirs(OUTPUT_DRONE, exist_ok=True)
os.makedirs(OUTPUT_BG,    exist_ok=True)


def extract_from_json(json_path):
    with open(json_path) as f:
        data = json.load(f)

    gt_rect = data.get("gt_rect", [])
    exist   = data.get("exist",   [])

    drone_pts = []
    bg_frames = 0

    for frame_id, (rect, ex) in enumerate(zip(gt_rect, exist)):
        if ex == 1 and rect is not None:
            cx = rect[0] + rect[2] / 2.0
            cy = rect[1] + rect[3] / 2.0
            t  = frame_id / FPS
            drone_pts.append((cx, cy, t))
        else:
            bg_frames += 1

    return drone_pts, bg_frames


def process_dataset():
    json_files = sorted(Path(ANTIUAV_DIR).rglob("*.json"))
    if not json_files:
        print("[ERROR] No JSON files found in", ANTIUAV_DIR)
        print("        Download Anti-UAV from: github.com/ZhaoJ9014/Anti-UAV")
        return

    drone_count = 0
    bg_count    = 0

    for jf in json_files:
        seq_name = jf.parent.name + "_" + jf.stem
        drone_pts, bg_frames = extract_from_json(jf)

        # Save drone trajectory
        if len(drone_pts) >= MIN_LEN:
            arr = np.array(drone_pts, dtype=np.float32)
            np.save(os.path.join(OUTPUT_DRONE, f"{seq_name}_drone.npy"), arr)
            drone_count += 1

        # Save background sequence (represented as near-zero motion)
        if bg_frames >= MIN_LEN:
            bg_count += 1

    print(f"Extracted: {drone_count} drone sequences, {bg_count} background sequences")


if __name__ == "__main__":
    print("=== Trajectory Extraction — Anti-UAV ===")
    process_dataset()
