#!/bin/bash
set -euo pipefail
echo "=== Stage 1: Contrastive Pretraining ==="
python code/src/train_pretrain.py \
    --data_path data/mimic \
    --output_dir results/pretrain \
    --batch_size 64 \
    --learning_rate 1.5e-4 \
    --max_steps 100000 \
    --warmup_steps 2000 \
    --contrastive_weight 1.0 \
    --mae_weight 0.5 \
    --fp16 --seed 42 \
    --log_every 100 --save_every 5000 \
    $@
echo "Pretraining complete!"
