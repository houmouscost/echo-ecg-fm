#!/bin/bash
set -euo pipefail
echo "============================================"
echo "ECHO-ECG-FM: Full Experiment Pipeline"
echo "============================================"

# Step 0: Build paired index (run once)
if [ ! -f "data/mimic/paired_index.csv" ]; then
    echo "=== Step 0: Building paired index ==="
    python -c "
from code.src.data.mimic_paired import build_paired_index
import pandas as pd, numpy as np
build_paired_index(
    ecg_csv='data/mimic/mimic_iv_ecg/record_list.csv',
    echo_csv='data/mimic/mimic_iv_echo/record_list.csv',
    output_path='data/mimic/paired_index.csv',
    max_time_diff_hours=24.0,
)
df = pd.read_csv('data/mimic/paired_index.csv')
subjects = df['subject_id'].unique()
np.random.seed(42)
np.random.shuffle(subjects)
n = len(subjects)
train_s, val_s, test_s = subjects[:int(0.7*n)], subjects[int(0.7*n):int(0.8*n)], subjects[int(0.8*n):]
df[df['subject_id'].isin(train_s)].to_csv('data/mimic/train_paired_index.csv', index=False)
df[df['subject_id'].isin(val_s)].to_csv('data/mimic/val_paired_index.csv', index=False)
df[df['subject_id'].isin(test_s)].to_csv('data/mimic/test_paired_index.csv', index=False)
print('Index built and split.')
"
fi

bash experiments/run_pretrain.sh
bash experiments/run_finetune.sh results/pretrain/checkpoint_final.pt

echo "=== Retrieval ==="
python code/src/run_retrieval.py --pretrained results/pretrain/checkpoint_final.pt --data_path data/mimic --output_dir results/retrieval

bash experiments/run_ablation.sh results/pretrain/checkpoint_final.pt
echo "All experiments complete!"
