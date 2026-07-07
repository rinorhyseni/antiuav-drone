"""
Model Training - Anti-UAV
===========================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga
"""

import os, sys, pickle, json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DroneRecognitionLSTM, build_random_forest, build_svm

FEAT_DIR   = "data/features"
TRAJ_DIR   = "data/trajectories"
SPLIT_INFO = os.path.join(TRAJ_DIR, "split_info.json")
CKPT_DIR   = "checkpoints"
BATCH      = 32
MAX_EPOCHS = 100
PATIENCE   = 10
LR         = 1e-3
N_FOLDS    = 5
SEED       = 42
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(CKPT_DIR, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)


def augment(x):
    x = x.clone()
    j = np.random.randint(-3, 4)
    if j > 0:  x = torch.cat([x[j:],  torch.zeros(j,  x.shape[1])], 0)
    elif j < 0: x = torch.cat([torch.zeros(-j, x.shape[1]), x[:j]], 0)
    x[:, :2] += torch.randn_like(x[:, :2]) * 0.01
    x[:, 2:6] *= np.random.uniform(0.85, 1.15)
    return x


def make_loader(X, M, Y, aug=False, shuffle=True):
    ds = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(M), torch.FloatTensor(Y))
    if aug and shuffle:
        w = 1.0 / np.bincount(Y.astype(int))[Y.astype(int)]
        return DataLoader(ds, BATCH, sampler=WeightedRandomSampler(w, len(w)))
    return DataLoader(ds, BATCH, shuffle=shuffle)


def train_epoch(model, loader, opt, crit):
    model.train(); loss_sum = 0
    for xb, mb, yb in loader:
        xb = torch.stack([augment(x) for x in xb.to(DEVICE)])
        yb = yb.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(xb).squeeze(1), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_sum += loss.item()
    return loss_sum / len(loader)


def evaluate(model, loader):
    model.eval(); probs_all, preds_all, labels_all = [], [], []
    with torch.no_grad():
        for xb, mb, yb in loader:
            p = torch.sigmoid(model(xb.to(DEVICE))).squeeze(1).cpu().numpy()
            probs_all.extend(p); preds_all.extend((p>=0.5).astype(int))
            labels_all.extend(yb.numpy().astype(int))
    return {
        "f1":  f1_score(labels_all, preds_all, zero_division=0),
        "pre": precision_score(labels_all, preds_all, zero_division=0),
        "rec": recall_score(labels_all, preds_all, zero_division=0),
        "auc": roc_auc_score(labels_all, probs_all),
    }


def train_lstm(X_tr, M_tr, Y_tr, X_val, M_val, Y_val, ckpt="best.pt", verbose=True):
    model = DroneRecognitionLSTM().to(DEVICE)
    pw    = torch.tensor([(Y_tr==0).sum() / max((Y_tr==1).sum(),1)], dtype=torch.float32).to(DEVICE)
    crit  = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt   = Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sch   = ReduceLROnPlateau(opt, factor=0.5, patience=5, mode="max")
    tr_ld = make_loader(X_tr, M_tr, Y_tr, aug=True)
    va_ld = make_loader(X_val, M_val, Y_val, aug=False, shuffle=False)
    best_f1, no_imp, best_ep = 0.0, 0, 0
    ckpt_path = os.path.join(CKPT_DIR, ckpt)
    for ep in range(1, MAX_EPOCHS+1):
        tl = train_epoch(model, tr_ld, opt, crit)
        vm = evaluate(model, va_ld)
        sch.step(vm["f1"])
        if vm["f1"] > best_f1:
            best_f1, best_ep, no_imp = vm["f1"], ep, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_imp += 1
        if verbose and ep % 10 == 0:
            print(f"  Epoch {ep:3d} | loss={tl:.4f} | val_F1={vm['f1']:.4f} | val_AUC={vm['auc']:.4f}")
        if no_imp >= PATIENCE:
            if verbose: print(f"  Early stopping at epoch {ep} (best F1={best_f1:.4f} at epoch {best_ep})")
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return model, best_f1


def sequence_names():
    """Match feature order from 02_feature_engineering.py."""
    drone_paths = sorted(Path(TRAJ_DIR, "drone").glob("*.npy"))
    bg_paths    = sorted(Path(TRAJ_DIR, "background").glob("*.npy"))
    return [p.name for p in drone_paths] + [p.name for p in bg_paths]


def load_split_indices():
    with open(SPLIT_INFO) as f:
        split_info = json.load(f)

    name_to_split = {}
    for split in ("train", "val", "test"):
        for label_key in ("drone", "background"):
            for fname in split_info[split][label_key]:
                name_to_split[fname] = split

    names = sequence_names()
    train_idx, val_idx, test_idx = [], [], []
    for i, name in enumerate(names):
        split = name_to_split.get(name)
        if split == "train":
            train_idx.append(i)
        elif split == "val":
            val_idx.append(i)
        elif split == "test":
            test_idx.append(i)
        else:
            print(f"[WARN] No split for {name}")

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def save_split(X, M, Y, train_idx, val_idx, test_idx):
    np.save(os.path.join(FEAT_DIR, "X_train.npy"), X[train_idx])
    np.save(os.path.join(FEAT_DIR, "M_train.npy"), M[train_idx])
    np.save(os.path.join(FEAT_DIR, "Y_train.npy"), Y[train_idx])
    np.save(os.path.join(FEAT_DIR, "X_val.npy"), X[val_idx])
    np.save(os.path.join(FEAT_DIR, "M_val.npy"), M[val_idx])
    np.save(os.path.join(FEAT_DIR, "Y_val.npy"), Y[val_idx])
    np.save(os.path.join(FEAT_DIR, "X_test.npy"), X[test_idx])
    np.save(os.path.join(FEAT_DIR, "M_test.npy"), M[test_idx])
    np.save(os.path.join(FEAT_DIR, "Y_test.npy"), Y[test_idx])
    print(f"Splits saved: train={len(train_idx)} | val={len(val_idx)} | test={len(test_idx)}")


if __name__ == "__main__":
    print(f"=== Training (device: {DEVICE}) ===")
    X = np.load(os.path.join(FEAT_DIR, "X.npy"))
    M = np.load(os.path.join(FEAT_DIR, "M.npy"))
    Y = np.load(os.path.join(FEAT_DIR, "Y.npy"))
    print(f"Loaded: {len(Y)} | Drone: {Y.sum()} | Background: {(Y==0).sum()}")

    train_idx, val_idx, test_idx = load_split_indices()
    save_split(X, M, Y, train_idx, val_idx, test_idx)

    X_tr, M_tr, Y_tr = X[train_idx], M[train_idx], Y[train_idx]
    X_val, M_val, Y_val = X[val_idx], M[val_idx], Y[val_idx]
    X_te, M_te, Y_te = X[test_idx], M[test_idx], Y[test_idx]
    print(f"Using dataset splits: train={len(Y_tr)} | val={len(Y_val)} | test={len(Y_te)}")

    # 5-fold CV
    print("\n=== 5-Fold Cross-Validation ===")
    X_tv = np.concatenate([X_tr, X_val]); M_tv = np.concatenate([M_tr, M_val]); Y_tv = np.concatenate([Y_tr, Y_val])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_f1 = []
    for fold, (ti, vi) in enumerate(skf.split(X_tv, Y_tv), 1):
        print(f"\n--- Fold {fold}/{N_FOLDS} ---")
        _, bf = train_lstm(X_tv[ti], M_tv[ti], Y_tv[ti], X_tv[vi], M_tv[vi], Y_tv[vi], f"fold{fold}.pt", verbose=False)
        fold_f1.append(bf); print(f"  Fold {fold} F1: {bf:.4f}")
    print(f"\nCV: F1 = {np.mean(fold_f1):.4f} +/- {np.std(fold_f1):.4f}")

    # Final training
    print("\n=== Final LSTM Training ===")
    model, _ = train_lstm(X_tr, M_tr, Y_tr, X_val, M_val, Y_val, "final_lstm.pt", verbose=True)

    # Baselines
    print("\n=== Baselines ===")
    Xf_tr = X_tr.reshape(len(X_tr), -1); Xf_te = X_val.reshape(len(X_val), -1)
    pca = PCA(n_components=50, random_state=SEED)
    Xp_tr = pca.fit_transform(Xf_tr); Xp_te = pca.transform(Xf_te)

    rf = build_random_forest(); rf.fit(Xf_tr, Y_tr)
    rp = rf.predict_proba(Xf_te)[:,1]; rpr = (rp>=0.5).astype(int)
    print(f"  RF:  F1={f1_score(Y_val,rpr,zero_division=0):.4f} | AUC={roc_auc_score(Y_val,rp):.4f}")

    svm = build_svm(); svm.fit(Xp_tr, Y_tr)
    sp = svm.predict_proba(Xp_te)[:,1]; spr = (sp>=0.5).astype(int)
    print(f"  SVM: F1={f1_score(Y_val,spr,zero_division=0):.4f} | AUC={roc_auc_score(Y_val,sp):.4f}")

    with open(os.path.join(CKPT_DIR,"rf_model.pkl"),"wb") as f: pickle.dump(rf,f)
    with open(os.path.join(CKPT_DIR,"svm_model.pkl"),"wb") as f: pickle.dump({"svm":svm,"pca":pca},f)
    print("\nTraining complete. Checkpoints saved to:", CKPT_DIR)
