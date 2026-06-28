# Drone Recognition via Trajectory Analysis
## BSc Thesis — Rinor Hyseni | UBT
## Mentor: Prof. Dr. Edmond Jajaga

### Dataset
Anti-UAV (ICCV 2021): https://github.com/ZhaoJ9014/Anti-UAV

### Quick Start
```bash
pip install -r requirements.txt

# Option A: Demo data (no dataset needed)
python 00_generate_demo_data.py

# Option B: Real Anti-UAV data
# Place JSON files in data/antiuav/ then:
python 01_trajectory_extraction.py

# Continue for both options:
python 02_feature_engineering.py
python 03_train.py
python 04_evaluate.py
```

### Pipeline
```
00_generate_demo_data.py  -> Synthetic trajectories for testing
01_trajectory_extraction.py -> Read Anti-UAV JSON annotations
02_feature_engineering.py   -> Compute (64x7) feature matrix
model.py                    -> LSTM + RF + SVM architectures
03_train.py                 -> Train + 5-fold CV + save checkpoints
04_evaluate.py              -> Metrics + 7 figures from real outputs
```

### Classes
- 1 = Drone (active UAV trajectory)
- 0 = No-Drone (background / no UAV present)
