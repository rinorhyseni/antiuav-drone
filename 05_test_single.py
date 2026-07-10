"""
Single-sample inference — Anti-UAV
====================================
Test one trajectory / sequence (not the full dataset).
Results are written to a dedicated folder (default: single_tests/).

Usage:
  python 05_test_single.py --traj data/trajectories/drone/20190925_111757_1_1_visible_drone.npy
  python 05_test_single.py --seq Anti-UAV-RGBT/test/20190925_111757_1_1 --modality visible
  python 05_test_single.py --name 20190925_111757_1_1_visible_drone
  python 05_test_single.py --name 20190925_111757_1_1_visible_drone --outdir single_tests
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DroneRecognitionLSTM
from importlib.util import spec_from_loader, module_from_spec
import importlib.machinery

# Reuse feature helpers from 02_feature_engineering.py
_loader = importlib.machinery.SourceFileLoader(
    "feat", os.path.join(os.path.dirname(__file__), "02_feature_engineering.py")
)
_spec = spec_from_loader(_loader.name, _loader)
_feat = module_from_spec(_spec)
_loader.exec_module(_feat)

compute_features = _feat.compute_features
pad_or_truncate = _feat.pad_or_truncate
normalize = _feat.normalize

CKPT_DIR = "checkpoints"
TRAJ_DIR = "data/trajectories"
OUT_DIR  = "single_tests"
FPS = 30.0
MIN_LEN = 30
BG_THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = {0: "No-Drone", 1: "Drone"}


def extract_from_json(json_path):
    with open(json_path) as f:
        data = json.load(f)
    gt_rect = data.get("gt_rect", [])
    exist = data.get("exist", [])
    drone_pts, bg_pts = [], []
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
    times = bg_frame_times if bg_frame_times else [i / FPS for i in range(n_total)]
    if len(times) < MIN_LEN:
        return None
    cx, cy = 640.0, 360.0
    n = len(times)
    x = cx + np.cumsum(np.random.normal(0, 0.3, n))
    y = cy + np.cumsum(np.random.normal(0, 0.3, n))
    return np.stack([x, y, np.array(times, dtype=np.float32)], axis=1).astype(np.float32)


def load_traj_from_seq(seq_dir, modality="visible"):
    json_path = os.path.join(seq_dir, f"{modality}.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Missing annotation: {json_path}")
    drone_pts, bg_pts, exist_ratio = extract_from_json(json_path)
    if exist_ratio >= BG_THRESHOLD:
        if len(drone_pts) < MIN_LEN:
            raise ValueError(f"Too few drone points ({len(drone_pts)}) in {json_path}")
        arr = np.array(drone_pts, dtype=np.float32)
        true_label = 1
    else:
        arr = build_background_trajectory(bg_pts, len(bg_pts) + len(drone_pts))
        if arr is None or len(arr) < MIN_LEN:
            raise ValueError(f"Background trajectory too short in {json_path}")
        true_label = 0
    return arr, true_label


def resolve_traj_path(name):
    name = name if name.endswith(".npy") else f"{name}.npy"
    for sub in ("drone", "background"):
        path = os.path.join(TRAJ_DIR, sub, name)
        if os.path.exists(path):
            return path, (1 if sub == "drone" else 0)
    raise FileNotFoundError(f"Trajectory not found for name: {name}")


def traj_to_features(arr):
    xy, t = arr[:, :2].copy(), arr[:, 2]
    if len(xy) >= 5:
        xy[:, 0] = savgol_filter(xy[:, 0], window_length=5, polyorder=2)
        xy[:, 1] = savgol_filter(xy[:, 1], window_length=5, polyorder=2)
    feat = compute_features(xy, t)
    feat, _ = normalize(feat)
    feat, _ = pad_or_truncate(feat)
    return feat[np.newaxis, ...]  # (1, 64, 7)


def predict_svm(X):
    path = os.path.join(CKPT_DIR, "svm_model.pkl")
    with open(path, "rb") as f:
        d = pickle.load(f)
    Xin = d["pca"].transform(X.reshape(1, -1))
    prob = float(d["svm"].predict_proba(Xin)[0, 1])
    pred = int(prob >= 0.5)
    return pred, prob


def predict_lstm(X):
    ckpt = os.path.join(CKPT_DIR, "final_lstm.pt")
    if not os.path.exists(ckpt):
        return None, None
    model = DroneRecognitionLSTM().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        prob = float(torch.sigmoid(model(torch.FloatTensor(X).to(DEVICE))).squeeze().cpu())
    return int(prob >= 0.5), prob


def predict_rf(X):
    path = os.path.join(CKPT_DIR, "rf_model.pkl")
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        clf = pickle.load(f)
    prob = float(clf.predict_proba(X.reshape(1, -1))[0, 1])
    return int(prob >= 0.5), prob


def sample_stem(source):
    base = os.path.basename(source)
    if base.endswith(".json"):
        # e.g. .../20190925_111757_1_1/visible.json -> 20190925_111757_1_1_visible
        seq = os.path.basename(os.path.dirname(source))
        mod = base.replace(".json", "")
        return f"{seq}_{mod}"
    return os.path.splitext(base)[0]


def save_trajectory_plot(arr, out_path, title, true_label, results):
    pts = arr[:, :2]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_facecolor("#EEF5FF" if true_label == 1 else "#F5F5F5")
    cmap = plt.cm.Blues if true_label == 1 else plt.cm.Greys
    for k in range(len(pts) - 1):
        c = cmap(0.3 + 0.7 * k / max(len(pts) - 2, 1))
        ax.plot(pts[k:k + 2, 0], pts[k:k + 2, 1], color=c, linewidth=2)
    ax.plot(pts[0, 0], pts[0, 1], "go", ms=8, label="Start", zorder=5)
    ax.plot(pts[-1, 0], pts[-1, 1], "rs", ms=8, label="End", zorder=5)
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="best")
    lines = []
    if true_label is not None:
        lines.append(f"True: {CLASS_NAMES[true_label]}")
    for r in results:
        lines.append(f"{r['model']}: {CLASS_NAMES[r['pred']]} ({r['prob']:.3f})")
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top",
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test one trajectory / sequence")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--traj", help="Path to a .npy trajectory file")
    g.add_argument("--seq", help="Path to Anti-UAV sequence folder (contains visible.json / infrared.json)")
    g.add_argument("--name", help="Trajectory basename under data/trajectories/ (with or without .npy)")
    parser.add_argument("--modality", default="visible", choices=("visible", "infrared"),
                        help="Used with --seq (default: visible)")
    parser.add_argument("--label", type=int, choices=(0, 1), default=None,
                        help="Optional ground-truth label override (0=No-Drone, 1=Drone)")
    parser.add_argument("--outdir", default=OUT_DIR,
                        help=f"Output folder for this test (default: {OUT_DIR})")
    args = parser.parse_args()

    true_label = args.label
    source = None

    if args.traj:
        source = args.traj
        arr = np.load(args.traj).astype(np.float32)
        if true_label is None:
            true_label = 0 if "background" in args.traj else (1 if "drone" in args.traj else None)
    elif args.name:
        path, inferred = resolve_traj_path(args.name)
        source = path
        arr = np.load(path).astype(np.float32)
        if true_label is None:
            true_label = inferred
    else:
        source = os.path.join(args.seq, f"{args.modality}.json")
        arr, inferred = load_traj_from_seq(args.seq, args.modality)
        if true_label is None:
            true_label = inferred

    stem = sample_stem(source)
    run_dir = os.path.join(args.outdir, stem)
    os.makedirs(run_dir, exist_ok=True)

    X = traj_to_features(arr)
    np.save(os.path.join(run_dir, "features.npy"), X)
    np.save(os.path.join(run_dir, "trajectory.npy"), arr)

    print("=== Single-sample test ===")
    print(f"Source:     {source}")
    print(f"Output dir: {run_dir}")
    print(f"Points:     {len(arr)}")
    print(f"Features:   {X.shape}")
    if true_label is not None:
        print(f"True label: {true_label} ({CLASS_NAMES[true_label]})")
    print()

    results = []
    for name, fn in (("SVM (proposed)", predict_svm), ("LSTM", predict_lstm), ("Random Forest", predict_rf)):
        pred, prob = fn(X)
        if pred is None:
            print(f"{name:<18} checkpoint missing — skipped")
            continue
        ok = None if true_label is None else (pred == true_label)
        status = "" if ok is None else ("OK" if ok else "WRONG")
        print(f"{name:<18} pred={pred} ({CLASS_NAMES[pred]})  P(drone)={prob:.4f}  {status}")
        results.append({
            "model": name,
            "pred": pred,
            "label": CLASS_NAMES[pred],
            "prob": round(prob, 6),
            "correct": ok,
        })

    if not results:
        print("[ERROR] No model checkpoints found. Run 03_train.py first.")
        sys.exit(1)

    report = {
        "source": source,
        "output_dir": run_dir,
        "n_points": int(len(arr)),
        "feature_shape": list(X.shape),
        "true_label": true_label,
        "true_class": CLASS_NAMES.get(true_label) if true_label is not None else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "predictions": results,
    }
    report_path = os.path.join(run_dir, "result.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    plot_path = os.path.join(run_dir, "trajectory.png")
    title = f"{stem}\nTrue={CLASS_NAMES.get(true_label, '?')}"
    save_trajectory_plot(arr, plot_path, title, true_label, results)

    print(f"\nSaved: {report_path}")
    print(f"Saved: {plot_path}")
    print(f"Saved: {os.path.join(run_dir, 'features.npy')}")
    print(f"Saved: {os.path.join(run_dir, 'trajectory.npy')}")


if __name__ == "__main__":
    main()
