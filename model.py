"""
AI Model Architecture - Anti-UAV
==================================
Drone Recognition via Trajectory Analysis - BSc Thesis
Author: Rinor Hyseni | UBT | Mentor: Prof. Dr. Edmond Jajaga
"""

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


class DroneRecognitionLSTM(nn.Module):
    """
    Two-layer LSTM for binary drone recognition from trajectory data.
    Input:  (batch, 64, 7)
    Output: (batch, 1) — sigmoid probability of drone presence
    """
    def __init__(self, input_size=7, hidden1=128, hidden2=64, fc=32, dropout=0.3):
        super().__init__()
        self.lstm1  = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1  = nn.Dropout(dropout)
        self.lstm2  = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2  = nn.Dropout(dropout)
        self.fc1    = nn.Linear(hidden2, fc)
        self.bn     = nn.BatchNorm1d(fc)
        self.relu   = nn.ReLU()
        self.out    = nn.Linear(fc, 1)

    def forward(self, x):
        o1, _    = self.lstm1(x)
        o1       = self.drop1(o1)
        o2, (h,_)= self.lstm2(o1)
        h        = self.drop2(h.squeeze(0))
        return self.out(self.relu(self.bn(self.fc1(h))))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=500, max_depth=20, class_weight="balanced",
        n_jobs=-1, random_state=42)

def build_svm():
    return SVC(C=10, kernel="rbf", gamma="scale",
               class_weight="balanced", probability=True, random_state=42)


if __name__ == "__main__":
    m = DroneRecognitionLSTM()
    x = torch.randn(4, 64, 7)
    print(f"Output: {tuple(m(x).shape)} | Params: {m.n_params:,}")
