"""Stage 2: Supervised fine-tuning for downstream tasks."""
import argparse, os, sys, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.echo_ecg_fm import EchoECGFM
from data.echonet import EchoNetDataset
from data.ptbxl import PTBXLDataset
from data.mimic_paired import MIMICPairedDataset
from data.transforms import ECGTransform, EchoVideoTransform
from utils import (seed_everything, AverageMeter, save_checkpoint,
                   compute_classification_metrics, compute_regression_metrics, save_metrics, count_parameters)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="lvef", choices=["lvef", "disease", "retrieval"])
    p.add_argument("--pretrained", required=True)
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_dir", default="results/finetune")
    p.add_argument("--modality", default="multimodal", choices=["multimodal","ecg_only","echo_only","late_fusion"])
    p.add_argument("--eval_mode", default="finetune", choices=["zero_shot","linear_probe","finetune","few_shot"])
    p.add_argument("--few_shot_fraction", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--freeze_encoders", action="store_true")
    p.add_argument("--num_classes", type=int, default=5)
    return p.parse_args()


def build_model(args):
    model = EchoECGFM(num_classes=args.num_classes)
    ckpt = torch.load(args.pretrained, map_location="cpu")
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    if args.eval_mode == "linear_probe" or args.freeze_encoders:
        for name, param in model.named_parameters():
            if "head" not in name and "fusion" not in name:
                param.requires_grad = False
    print(f"Trainable: {count_parameters(model)}")
    return model


def build_dataloaders(args):
    if args.task == "lvef":
        train_ds = EchoNetDataset(args.data_path + "/echonet-dynamic", split="TRAIN")
        val_ds = EchoNetDataset(args.data_path + "/echonet-dynamic", split="VAL")
        test_ds = EchoNetDataset(args.data_path + "/echonet-dynamic", split="TEST")
    elif args.task == "disease":
        train_ds = PTBXLDataset(args.data_path + "/ptb-xl", split="train")
        val_ds = PTBXLDataset(args.data_path + "/ptb-xl", split="val")
        test_ds = PTBXLDataset(args.data_path + "/ptb-xl", split="test")
    else:
        return None, None, None
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    all_preds, all_labels = [], []
    for batch in tqdm(loader, desc="Eval"):
        ecg, echo = batch.get("ecg"), batch.get("echo")
        labels = batch["label"]
        if ecg is not None: ecg = ecg.to(device)
        if echo is not None: echo = echo.to(device)
        outputs = model.forward_finetune(ecg=ecg, echo=echo, task=args.task, modality=args.modality)
        all_preds.append(outputs.cpu()); all_labels.append(labels)
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    if args.task == "lvef":
        return compute_regression_metrics(labels.squeeze(), preds.squeeze())
    else:
        probs = 1 / (1 + np.exp(-preds))
        return compute_classification_metrics(labels.astype(int), (probs > 0.5).astype(int), probs)


def finetune(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    train_loader, val_loader, test_loader = build_dataloaders(args)
    if train_loader is None:
        print("No dataloaders built"); return
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    scaler = GradScaler(enabled=args.fp16)
    best = float("inf") if args.task == "lvef" else 0.0

    for epoch in range(args.num_epochs):
        model.train()
        meter = AverageMeter()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            ecg, echo, labels = batch.get("ecg"), batch.get("echo"), batch["label"].to(device)
            if ecg is not None: ecg = ecg.to(device)
            if echo is not None: echo = echo.to(device)
            optimizer.zero_grad()
            with autocast(enabled=args.fp16):
                out = model.forward_finetune(ecg=ecg, echo=echo, task=args.task, modality=args.modality)
                loss = nn.SmoothL1Loss()(out, labels.squeeze()) if args.task == "lvef" else nn.BCEWithLogitsLoss()(out, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            meter.update(loss.item())
        scheduler.step()

        if val_loader:
            val_metrics = evaluate(model, val_loader, device, args)
            key = "mae" if args.task == "lvef" else "auroc"
            cur = val_metrics.get(key, 0.0)
            improved = (args.task == "lvef" and cur < best) or (args.task != "lvef" and cur > best)
            print(f"Epoch {epoch+1} | Loss: {meter.avg:.4f} | Val {key}: {cur:.4f}")
            if improved:
                best = cur
                save_checkpoint({"model_state_dict": model.state_dict(), "epoch": epoch},
                               os.path.join(args.output_dir, "best_model.pt"))

    if test_loader:
        model = build_model(args).to(device)
        ckpt = torch.load(os.path.join(args.output_dir, "best_model.pt"), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate(model, test_loader, device, args)
        print(f"Test: {json.dumps(test_metrics, indent=2)}")
        save_metrics(test_metrics, os.path.join(args.output_dir, "test_metrics.json"))


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    finetune(args)
