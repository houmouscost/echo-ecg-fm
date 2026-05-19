"""Stage 1: Contrastive pretraining for ECHO-ECG-FM."""
import argparse, os, sys, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.echo_ecg_fm import EchoECGFM
from data.mimic_paired import MIMICPairedDataset
from data.transforms import ECGTransform, EchoVideoTransform, EchoTextTransform
from utils import seed_everything, AverageMeter, save_checkpoint, count_parameters
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="data/mimic")
    p.add_argument("--output_dir", default="results/pretrain")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--contrastive_weight", type=float, default=1.0)
    p.add_argument("--mae_weight", type=float, default=0.5)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--resume", default=None)
    p.add_argument("--ecg_pretrained", default=None)
    p.add_argument("--echo_pretrained", default=None)
    return p.parse_args()


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EchoECGFM(ecg_pretrained=args.ecg_pretrained, echo_pretrained=args.echo_pretrained).to(device)
    print(f"Parameters: {count_parameters(model)}")

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    text_tf = EchoTextTransform(tokenizer)
    train_ds = MIMICPairedDataset(
        os.path.join(args.data_path, "train_paired_index.csv"),
        os.path.join(args.data_path, "mimic_iv_ecg"),
        os.path.join(args.data_path, "mimic_iv_echo"),
        ECGTransform(), EchoVideoTransform(), text_tf,
    )
    loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.learning_rate, total_steps=args.max_steps, pct_start=args.warmup_steps/args.max_steps)
    scaler = GradScaler(enabled=args.fp16)
    meter = AverageMeter()
    step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = ckpt.get("step", 0)

    model.train()
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps: break
            ecg = batch["ecg"].to(device)
            echo = batch["echo"].to(device)
            ids = batch["text"]["input_ids"].to(device)
            mask = batch["text"]["attention_mask"].to(device)
            optimizer.zero_grad()
            with autocast(enabled=args.fp16):
                losses = model.forward_pretrain(ecg, echo, ids, mask, args.contrastive_weight, args.mae_weight)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            meter.update(losses["total"].item()); step += 1
            if step % args.log_every == 0:
                print(f"Step {step}/{args.max_steps} | Loss: {meter.avg:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
                meter.reset()
            if step % args.save_every == 0:
                save_checkpoint({"step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()},
                               os.path.join(args.output_dir, f"checkpoint_{step}.pt"))

    save_checkpoint({"step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()},
                   os.path.join(args.output_dir, "checkpoint_final.pt"))
    print("Pretraining complete!")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)
