"""Ablation experiments for ECHO-ECG-FM."""
import argparse, os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ABLATION_CONFIGS = {
    "fusion": {"multimodal": {}, "late_fusion": {}, "ecg_only": {}, "echo_only": {}},
    "pretrain": {"no_pretrain": {}, "multimodal_pretrain": {}},
    "loss": {"contrastive_only": {"mae_weight": 0.0}, "both": {"mae_weight": 0.5}},
    "mask_ratio": {f"mask_{r}": {"mask_ratio": r} for r in [0.5, 0.65, 0.75, 0.85, 0.9]},
    "proj_dim": {f"proj_{d}": {"projection_dim": d} for d in [256, 512, 768]},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ablation", default="all", choices=list(ABLATION_CONFIGS.keys()) + ["all"])
    p.add_argument("--pretrained", required=True)
    p.add_argument("--output_dir", default="results/ablation")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(os.path.join(args.output_dir, "ablation_plan.json"), "w") as f:
        json.dump(ABLATION_CONFIGS, f, indent=2)
    print("Ablation plan saved.")
