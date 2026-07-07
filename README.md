# Drone Recognition via Trajectory Analysis
## BSc Thesis — Rinor Hyseni | UBT
## Mentor: Prof. Dr. Edmond Jajaga

### Dataset
Anti-UAV-RGBT (ICCV 2021): https://github.com/ZhaoJ9014/Anti-UAV

Place the dataset in the project root:
```
Anti-UAV-RGBT/
  train/
  val/
  test/
```

### Quick Start
```bash
pip install -r requirements.txt

# Real Anti-UAV-RGBT data (recommended)
python 01_trajectory_extraction.py
python 02_feature_engineering.py
python 03_train.py
python 04_evaluate.py

# Optional: synthetic demo data for pipeline testing
python 00_generate_demo_data.py
python 02_feature_engineering.py
python 03_train.py   # requires split_info.json or manual split handling
python 04_evaluate.py
```

### Pipeline
```
01_trajectory_extraction.py -> Read Anti-UAV-RGBT JSON (visible + infrared)
                               Save trajectories + split_info.json
02_feature_engineering.py   -> Compute (64 x 7) kinematic feature matrix
model.py                    -> Proposed SVM + LSTM / RF baselines
03_train.py                 -> Train SVM (PCA + RBF), LSTM baseline, RF baseline
                               Uses original train/val/test splits
04_evaluate.py              -> Metrics, comparison table, 7 figures
00_generate_demo_data.py    -> Optional synthetic trajectories for testing
```

### Models
| Model | Role |
|---|---|
| **SVM (RBF + PCA)** | Proposed classifier |
| LSTM | Deep learning baseline |
| Random Forest | Classical baseline |

### Classes
- 1 = Drone (active UAV trajectory)
- 0 = No-Drone (background / no UAV present)

### Outputs
- `data/trajectories/` — extracted `.npy` trajectories + `split_info.json`
- `data/features/` — `X.npy`, `M.npy`, `Y.npy`, train/val/test splits
- `checkpoints/` — `svm_model.pkl`, `rf_model.pkl`, `final_lstm.pt`
- `figures/` — 7 evaluation figures (architecture, ROC, bars, confusion, trajectories, pipeline, ablation)
