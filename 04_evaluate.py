"""
Evaluation and Figure Generation - Anti-UAV
=============================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga

Generates all figures from REAL model outputs.
Proposed model: SVM (RBF kernel) with PCA preprocessing.
Baselines: LSTM, Random Forest.
"""

import os, sys, time, pickle
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (f1_score, precision_score, recall_score,
                              roc_auc_score, roc_curve, confusion_matrix)
from sklearn.decomposition import PCA
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DroneRecognitionLSTM, build_random_forest, build_svm

FEAT_DIR = "data/features"
CKPT_DIR = "checkpoints"
FIG_DIR  = "figures"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCA_DIM  = 50
SEED     = 42
os.makedirs(FIG_DIR, exist_ok=True)

CLASS_NAMES = ["No-Drone", "Drone"]   # 0 = No-Drone, 1 = Drone
CM_LABELS   = [["TN", "FP"], ["FN", "TP"]]  # rows=True class, cols=Predicted class


def load_test():
    X = np.load(os.path.join(FEAT_DIR, "X_test.npy"))
    Y = np.load(os.path.join(FEAT_DIR, "Y_test.npy")).astype(int)
    return X, Y


def eval_svm(X, Y):
    path = os.path.join(CKPT_DIR, "svm_model.pkl")
    with open(path, "rb") as f:
        d = pickle.load(f)
    Xf = X.reshape(len(X), -1)
    t0 = time.perf_counter()
    Xin = d["pca"].transform(Xf)
    probs = d["svm"].predict_proba(Xin)[:, 1]
    ms = (time.perf_counter() - t0) * 1000 / len(X)
    preds = (probs >= 0.5).astype(int)
    return {"model": "SVM (proposed)", "probs": probs, "preds": preds,
            "precision": precision_score(Y, preds, zero_division=0),
            "recall": recall_score(Y, preds, zero_division=0),
            "f1": f1_score(Y, preds, zero_division=0),
            "auc": roc_auc_score(Y, probs), "ms": ms}


def eval_lstm(X, Y):
    model = DroneRecognitionLSTM().to(DEVICE)
    ckpt = os.path.join(CKPT_DIR, "final_lstm.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.FloatTensor(X).to(DEVICE))).squeeze(1).cpu().numpy()
    ms = (time.perf_counter() - t0) * 1000 / len(X)
    preds = (probs >= 0.5).astype(int)
    return {"model": "LSTM", "probs": probs, "preds": preds,
            "precision": precision_score(Y, preds, zero_division=0),
            "recall": recall_score(Y, preds, zero_division=0),
            "f1": f1_score(Y, preds, zero_division=0),
            "auc": roc_auc_score(Y, probs), "ms": ms}


def eval_rf(X, Y):
    path = os.path.join(CKPT_DIR, "rf_model.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        clf = pickle.load(f)
    Xf = X.reshape(len(X), -1)
    t0 = time.perf_counter()
    probs = clf.predict_proba(Xf)[:, 1]
    ms = (time.perf_counter() - t0) * 1000 / len(X)
    preds = (probs >= 0.5).astype(int)
    return {"model": "Random Forest", "probs": probs, "preds": preds,
            "precision": precision_score(Y, preds, zero_division=0),
            "recall": recall_score(Y, preds, zero_division=0),
            "f1": f1_score(Y, preds, zero_division=0),
            "auc": roc_auc_score(Y, probs), "ms": ms}


def print_table(results):
    print("\n" + "=" * 72)
    print(f"{'Model':<22}{'Precision':>10}{'Recall':>8}{'F1':>8}{'AUC':>8}{'ms/seq':>8}")
    print("-" * 72)
    for r in results:
        print(f"{r['model']:<22}{r['precision']:>10.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}{r['auc']:>8.4f}{r['ms']:>8.2f}")
    print("=" * 72)


# ── Figure 1: SVM Architecture (thesis Figure 2) ─────────────────────
def fig_architecture():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 5); ax.axis("off")
    fig.patch.set_facecolor("#F8FBFF"); ax.set_facecolor("#F8FBFF")
    blocks = [
        (0.3,  1.5, 2.0, 2.0, "Input\nSequence\n(64 x 7)",      "#E3F2FD", "#1565C0"),
        (2.8,  1.5, 2.0, 2.0, "Flatten\n448-dim\nvector",       "#BBDEFB", "#1565C0"),
        (5.3,  1.5, 2.0, 2.0, "PCA\n50 components",            "#90CAF9", "#0D47A1"),
        (7.8,  1.5, 2.2, 2.0, "SVM\nRBF kernel\nC=10",          "#64B5F6", "#0D47A1"),
        (10.5, 1.5, 1.8, 2.0, "Probability\nScore [0,1]",       "#42A5F5", "#01579B"),
        (12.6, 1.8, 1.2, 1.4, "Drone\nNo-Drone",               "#1E88E5", "#FFFFFF"),
    ]
    for x, y, w, h, lbl, fc, tc in blocks:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
            facecolor=fc, edgecolor="#1565C0", linewidth=2, zorder=2))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center",
                fontsize=10, fontweight="bold", color=tc, zorder=3)
    for x1, x2 in [(2.3, 2.65), (4.8, 5.15), (7.3, 7.65), (10.0, 10.35), (12.3, 12.45)]:
        ax.annotate("", xy=(x2, 2.5), xytext=(x1, 2.5),
            arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2.0, mutation_scale=18), zorder=4)
    ax.text(7.0, 4.5, "Proposed SVM Classifier  |  PCA (50) + RBF-kernel SVM",
            ha="center", fontsize=13, fontweight="bold", color="#0D47A1")
    ax.text(7.0, 0.4, "Input: 64 timesteps x 7 kinematic features  ->  Binary: Drone (1) / No-Drone (0)",
            ha="center", fontsize=9, color="#424242", style="italic")
    plt.tight_layout(pad=0.5)
    path = os.path.join(FIG_DIR, "fig1_svm_architecture.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#F8FBFF"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 2: ROC Curves ──────────────────────────────────────────────
def fig_roc(results, Y):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_facecolor("#FAFAFA")
    colors = ["#1565C0", "#E65100", "#2E7D32"]
    styles = ["-", "--", ":"]
    for r, c, s in zip(results, colors, styles):
        fpr, tpr, _ = roc_curve(Y, r["probs"])
        ax.plot(fpr, tpr, color=c, linewidth=2.5, linestyle=s,
                label=f"{r['model']}  (AUC = {r['auc']:.3f})")
    ax.fill_between(roc_curve(Y, results[0]["probs"])[0],
                    roc_curve(Y, results[0]["probs"])[1], alpha=0.07, color="#1565C0")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.4, label="Random classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Drone Recognition\n(Anti-UAV-RGBT Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 3: Performance Bars ────────────────────────────────────────
def fig_bars(results):
    keys = ["precision", "recall", "f1", "auc"]
    labels = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(keys)); width = 0.25
    colors = ["#1565C0", "#E65100", "#2E7D32"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#FAFAFA")
    for i, (r, c) in enumerate(zip(results, colors)):
        vals = [r[k] for k in keys]
        bars = ax.bar(x + i * width - width, vals, width, label=r["model"], color=c, alpha=0.87, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ymin = max(0.0, min(r[k] for r in results for k in keys) - 0.15)
    ax.set_ylim(ymin, 1.06); ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Classification Performance — Anti-UAV-RGBT Test Set", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3); plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_performance_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 4: Confusion Matrices (thesis Figure 5) ────────────────────
def fig_confusion(results, Y):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    cmaps = ["Blues", "Oranges", "Greens"]
    for ax, r, cmap in zip(axes, results, cmaps):
        cm = confusion_matrix(Y, r["preds"], labels=[0, 1])
        ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(r["model"], fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(CLASS_NAMES, fontsize=10)
        ax.set_yticks([0, 1]); ax.set_yticklabels(CLASS_NAMES, fontsize=10)
        ax.set_xlabel("Predicted  (0=No-Drone, 1=Drone)", fontsize=9)
        ax.set_ylabel("True  (0=No-Drone, 1=Drone)", fontsize=9)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > thresh else "black"
                ax.text(j, i - 0.12, str(val), ha="center", va="center", fontsize=16,
                        fontweight="bold", color=color)
                ax.text(j, i + 0.22, CM_LABELS[i][j], ha="center", va="center", fontsize=9,
                        fontweight="bold", color=color, alpha=0.85)
    fig.suptitle("Confusion Matrices — Anti-UAV-RGBT Test Set  (rows=True, cols=Predicted)",
                 fontsize=12, fontweight="bold", y=1.04)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 5: Trajectories (thesis Figure 3) ──────────────────────────
def fig_trajectories(X, Y, n=4):
    drone_idx = np.where(Y == 1)[0][:n]
    bg_idx = np.where(Y == 0)[0][:n]
    actual = min(len(drone_idx), len(bg_idx), n)
    if actual == 0:
        return
    fig, axes = plt.subplots(2, actual, figsize=(4 * actual, 8))
    if actual == 1:
        axes = axes.reshape(2, 1)
    for col in range(actual):
        for row, (idx, lbl, cmap, bg) in enumerate([
                (drone_idx[col], "Drone", plt.cm.Blues, "#EEF5FF"),
                (bg_idx[col], "No-Drone", plt.cm.Greys, "#F5F5F5")]):
            ax = axes[row][col]; ax.set_facecolor(bg)
            pts = X[idx, :, :2]; mask = np.any(pts != 0, axis=1); pts = pts[mask]
            if len(pts) < 2:
                ax.set_title(f"{lbl} {col + 1}", fontsize=11); continue
            for k in range(len(pts) - 1):
                c = cmap(0.3 + 0.7 * k / max(len(pts) - 2, 1))
                ax.plot(pts[k:k + 2, 0], pts[k:k + 2, 1], color=c, linewidth=2)
            ax.plot(pts[0, 0], pts[0, 1], "go", ms=8, label="Start", zorder=5)
            ax.plot(pts[-1, 0], pts[-1, 1], "rs", ms=8, label="End", zorder=5)
            tc = "#0D47A1" if lbl == "Drone" else "#424242"
            ax.set_title(f"{lbl} — Sample {col + 1}", fontsize=11, color=tc, fontweight="bold")
            ax.set_xlabel("x (px)", fontsize=9); ax.set_ylabel("y (px)", fontsize=9)
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Drone and No-Drone Trajectories — Anti-UAV-RGBT Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig5_trajectories.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 6: System Pipeline (thesis Figure 1) ────────────────────────
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.set_xlim(0, 15); ax.set_ylim(0, 4); ax.axis("off")
    fig.patch.set_facecolor("#F0F4FF"); ax.set_facecolor("#F0F4FF")
    steps = [
        (0.3,  "Anti-UAV-RGBT\nDataset\n(JSON\nannotations)", "#E3F2FD"),
        (2.5,  "Trajectory\nExtraction\n(x, y, t)",            "#BBDEFB"),
        (4.7,  "Smoothing\n(Savitzky-\nGolay)",                "#90CAF9"),
        (6.9,  "Feature\nEngineering\n(64 x 7)",               "#64B5F6"),
        (9.1,  "PCA +\nSVM\nClassifier",                       "#42A5F5"),
        (11.3, "Decision\nDrone /\nNo-Drone",                  "#1E88E5"),
        (13.2, "Security\nAlert",                              "#1565C0"),
    ]
    for i, (x, lbl, fc) in enumerate(steps):
        ax.add_patch(mpatches.FancyBboxPatch((x, 1.0), 1.9, 2.0,
            boxstyle="round,pad=0.12", facecolor=fc, edgecolor="#1565C0", linewidth=1.8, zorder=2))
        tc = "white" if i >= 5 else "#0D47A1"
        ax.text(x + 0.95, 2.0, lbl, ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc, zorder=3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.1, 2.0), xytext=(x + 1.9, 2.0),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2.0, mutation_scale=16), zorder=4)
    ax.text(7.5, 3.6, "End-to-End Drone Recognition Pipeline — Anti-UAV-RGBT Dataset",
            ha="center", fontsize=12, fontweight="bold", color="#0D47A1")
    plt.tight_layout(pad=0.5)
    path = os.path.join(FIG_DIR, "fig6_system_pipeline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#F0F4FF"); plt.close()
    print(f"  Saved: {path}")


# ── Figure 7: Ablation Study (thesis Figure 4) ───────────────────────
def fig_ablation(X_train, Y_train, X_test, Y_test):
    configs = [
        ("Full model\n(all features)", list(range(7))),
        ("No dir.\nentropy (col 6)", list(range(6))),
        ("No angular\nvel. (col 4)", [0, 1, 2, 3, 5, 6]),
        ("No turning\nradius (col 5)", [0, 1, 2, 3, 4, 6]),
        ("Raw coords\nonly (x,y)", [0, 1]),
        ("No speed\n(col 2)", [0, 1, 3, 4, 5, 6]),
    ]
    f1s = []
    print("  Running ablation (proposed SVM)...")
    for name, cols in configs:
        Xtr = X_train[:, :, cols].reshape(len(X_train), -1)
        Xte = X_test[:, :, cols].reshape(len(X_test), -1)
        pca = PCA(n_components=min(PCA_DIM, Xtr.shape[1]), random_state=SEED)
        Xp_tr = pca.fit_transform(Xtr)
        Xp_te = pca.transform(Xte)
        svm = SVC(C=10, kernel="rbf", gamma="scale",
                  class_weight="balanced", probability=True, random_state=SEED)
        svm.fit(Xp_tr, Y_train)
        f1s.append(f1_score(Y_test, svm.predict(Xp_te), zero_division=0))
        print(f"    {name.split(chr(10))[0]}: F1={f1s[-1]:.4f}")
    best = max(f1s)
    colors = ["#1565C0" if v == best else "#90CAF9" for v in f1s]
    labels = [c[0] for c in configs]
    fig, ax = plt.subplots(figsize=(11, 5)); ax.set_facecolor("#FAFAFA")
    bars = ax.bar(labels, f1s, color=colors, edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.axhline(f1s[0], color="#1565C0", linestyle="--", linewidth=1.5,
               alpha=0.6, label=f"Full model (F1 = {f1s[0]:.3f})")
    ax.set_ylim(max(0.0, min(f1s) - 0.10), min(1.05, max(f1s) + 0.08))
    ax.set_ylabel("F1-Score (Test Set)", fontsize=12)
    ax.set_title("Ablation Study — Feature Contribution (Proposed SVM)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig7_ablation_study.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    print(f"=== Evaluation (device: {DEVICE}) ===\n")
    if not os.path.exists(os.path.join(FEAT_DIR, "X_test.npy")):
        print("[ERROR] Run 03_train.py first."); exit(1)

    X_test, Y_test = load_test()
    X_train = np.load(os.path.join(FEAT_DIR, "X_train.npy"))
    Y_train = np.load(os.path.join(FEAT_DIR, "Y_train.npy")).astype(int)

    print(f"Test set: {len(Y_test)} | Drone: {Y_test.sum()} | Background: {(Y_test == 0).sum()}")
    svm_r = eval_svm(X_test, Y_test)
    lstm_r = eval_lstm(X_test, Y_test)
    rf_r = eval_rf(X_test, Y_test)
    all_r = [svm_r, lstm_r, rf_r]
    print_table(all_r)

    print("\nGenerating figures...")
    fig_architecture()
    fig_roc(all_r, Y_test)
    fig_bars(all_r)
    fig_confusion(all_r, Y_test)
    fig_trajectories(X_test, Y_test)
    fig_pipeline()
    fig_ablation(X_train, Y_train, X_test, Y_test)
    print(f"\nAll figures saved to: {FIG_DIR}/")
