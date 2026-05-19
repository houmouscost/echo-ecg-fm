"""Cross-modal retrieval evaluation."""
import argparse, os, sys, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.echo_ecg_fm import EchoECGFM
from data.mimic_paired import MIMICPairedDataset
from data.transforms import ECGTransform, EchoVideoTransform
from utils import seed_everything, save_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", required=True)
    p.add_argument("--data_path", default="data/mimic")
    p.add_argument("--output_dir", default="results/retrieval")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--top_k", nargs="+", type=int, default=[1, 5, 10, 20])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def encode_all(model, loader, device):
    model.eval()
    ecg_embs, echo_embs = [], []
    for batch in tqdm(loader, desc="Encoding"):
        if "ecg" in batch:
            ecg_embs.append(model.ecg_encoder(batch["ecg"].to(device)).cpu())
        if "echo" in batch:
            echo_embs.append(model.echo_encoder(batch["echo"].to(device)).cpu())
    return (torch.cat(ecg_embs) if ecg_embs else None,
            torch.cat(echo_embs) if echo_embs else None)


def compute_metrics(query, gallery, top_k_list):
    sim = torch.mm(query, gallery.T)
    n = query.shape[0]
    results = {}
    for k in top_k_list:
        topk = sim.topk(k, dim=-1).indices
        results[f"top_{k}_acc"] = sum(1 for i in range(n) if i in topk[i].tolist()) / n
    ranks = [(sim.argsort(dim=-1, descending=True)[i] == i).nonzero()[0].item() + 1 for i in range(n)]
    results["mean_rank"] = float(np.mean(ranks))
    return results


def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EchoECGFM()
    ckpt = torch.load(args.pretrained, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model = model.to(device).eval()
    ds = MIMICPairedDataset(
        os.path.join(args.data_path, "test_paired_index.csv"),
        os.path.join(args.data_path, "mimic_iv_ecg"),
        os.path.join(args.data_path, "mimic_iv_echo"),
        ECGTransform(), EchoVideoTransform(), return_text=False,
    )
    loader = DataLoader(ds, args.batch_size, shuffle=False, num_workers=8, pin_memory=True)
    ecg_emb, echo_emb = encode_all(model, loader, device)
    results = {}
    if ecg_emb is not None and echo_emb is not None:
        results["ecg_to_echo"] = compute_metrics(ecg_emb, echo_emb, args.top_k)
        results["echo_to_ecg"] = compute_metrics(echo_emb, ecg_emb, args.top_k)
    os.makedirs(args.output_dir, exist_ok=True)
    save_metrics(results, os.path.join(args.output_dir, "retrieval_metrics.json"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(parse_args())
