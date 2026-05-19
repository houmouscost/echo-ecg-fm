"""Downstream task heads for ECHO-ECG-FM."""
import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim//2, 1),
        )
    def forward(self, x):
        return self.head(x).squeeze(-1)


class ClassificationHead(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_classes=5):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim//2, num_classes),
        )
    def forward(self, x):
        return self.head(x)


class RetrievalHead(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, query, candidates, top_k=10):
        similarity = torch.mm(query, candidates.T)
        topk_sim, topk_idx = similarity.topk(top_k, dim=-1)
        return topk_idx, topk_sim
