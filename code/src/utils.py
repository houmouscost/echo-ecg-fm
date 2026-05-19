"""Utility functions: metrics, seeding, logging, checkpointing."""
import os
import json
import random
import numpy as np
import torch
from typing import Dict, Optional
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    accuracy_score, mean_absolute_error, r2_score,
    precision_score, recall_score,
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_classification_metrics(y_true, y_pred, y_prob=None, prefix=""):
    metrics = {
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}f1_macro": f1_score(y_true, y_pred, average="macro"),
        f"{prefix}f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        f"{prefix}precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        f"{prefix}recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics[f"{prefix}auroc"] = roc_auc_score(y_true, y_prob)
            metrics[f"{prefix}auprc"] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics[f"{prefix}auroc"] = 0.0
            metrics[f"{prefix}auprc"] = 0.0
    return metrics


def compute_regression_metrics(y_true, y_pred, prefix=""):
    return {
        f"{prefix}mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        f"{prefix}r2": r2_score(y_true, y_pred),
        f"{prefix}pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    return model


def save_metrics(metrics, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
