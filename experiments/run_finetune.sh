#!/bin/bash
set -euo pipefail
PRETRAINED=${1:-"results/pretrain/checkpoint_final.pt"}
echo "=== Stage 2: Fine-tuning ==="

echo "--- LVEF Multimodal ---"
python code/src/train_finetune.py --task lvef --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/lvef_multimodal --modality multimodal --batch_size 32 --num_epochs 20 --fp16 --seed 42

echo "--- LVEF ECG-only ---"
python code/src/train_finetune.py --task lvef --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/lvef_ecg_only --modality ecg_only --batch_size 32 --num_epochs 20 --fp16 --seed 42

echo "--- LVEF Echo-only ---"
python code/src/train_finetune.py --task lvef --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/lvef_echo_only --modality echo_only --batch_size 32 --num_epochs 20 --fp16 --seed 42

echo "--- LVEF Late Fusion ---"
python code/src/train_finetune.py --task lvef --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/lvef_late_fusion --modality late_fusion --batch_size 32 --num_epochs 20 --fp16 --seed 42

echo "--- Disease Multimodal ---"
python code/src/train_finetune.py --task disease --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/disease_multimodal --modality multimodal --batch_size 32 --num_epochs 20 --fp16 --seed 42

echo "--- LVEF Linear Probe ---"
python code/src/train_finetune.py --task lvef --pretrained $PRETRAINED --data_path data \
    --output_dir results/finetune/lvef_linear_probe --eval_mode linear_probe --modality multimodal --batch_size 32 --num_epochs 10 --fp16 --seed 42

echo "Fine-tuning complete!"
