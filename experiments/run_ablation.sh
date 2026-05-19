#!/bin/bash
set -euo pipefail
PRETRAINED=${1:-"results/pretrain/checkpoint_final.pt"}
echo "=== Ablation Experiments ==="
python code/src/run_ablation.py --ablation all --pretrained $PRETRAINED --output_dir results/ablation --task lvef --batch_size 32 --num_epochs 20 --seed 42
echo "Ablations complete!"
