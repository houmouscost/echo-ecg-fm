"""Full evaluation suite: zero-shot, linear probing, fine-tuning, few-shot."""
import argparse, os, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
from train_finetune import finetune
import argparse


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", required=True)
    p.add_argument("--data_path", default="data")
    p.add_argument("--output_dir", default="results/eval_suite")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
