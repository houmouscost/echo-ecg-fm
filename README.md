# ECHO-ECG-FM: Multimodal Foundation Model for Echocardiography + ECG

A multimodal foundation model that fuses echocardiography video and electrocardiogram signals via contrastive learning, enabling enriched cardiac representations for downstream clinical prediction.

## The Gap

No published multimodal foundation model combines **ECG + Echocardiography**. CARDIAC-FM (Li et al., 2026) fuses ECG with MRI — but echo is far more clinically accessible, cheaper, and routinely available worldwide. This is a **global health equity** contribution.

## Architecture

```
ECG (12-lead, 500Hz) ──→ wav2vec 2.0 (ECG-FM init) ──→ 768-d ──→ ┐
                                                                    ├──→ Shared 512-d ──→ Contrastive InfoNCE
Echo Video (112×112) ──→ VideoMAE (tube mask 85%) ──→ 768-d ──→ ┤
                                                                    ├──→ Shared 512-d
Echo Text Report ──→ BioCLIP Text Encoder ──→ 512-d ──→ ┘
```

**Stage 1:** Contrastive pretraining (sum of pairwise InfoNCE losses)
**Stage 2:** Cross-attention fusion fine-tuning for downstream tasks

## Datasets

| Dataset | Modality | Size | Role |
|---------|----------|------|------|
| MIMIC-IV-ECG | 12-lead ECG | ~800K ECGs | ECG pretraining + paired alignment |
| MIMIC-IV-ECHO | Echo video + reports | ~206K studies | Echo pretraining + paired alignment |
| EchoNet-Dynamic | A4C echo | 10K videos | Downstream (LVEF) |
| PTB-XL | 12-lead ECG | 21.8K | Downstream (arrhythmia) |
| TMED | Multi-view echo | ~25K images | Downstream (aortic stenosis) |
| CAMUS | A4C+A2C echo | 500 patients | Downstream (EF) |

**Key insight:** MIMIC-IV-ECG and MIMIC-IV-ECHO share `subject_id` with consistent datetime shifts — same hospital system (BIDMC). Tens of thousands of paired ECG+Echo samples available for contrastive pretraining.

## Downstream Tasks

1. **LVEF estimation** (regression) — primary
2. **Reduced LVEF ≤40%** classification
3. **Aortic stenosis** classification
4. **Structural heart disease** (multi-label)
5. **Atrial fibrillation** detection
6. **Cross-modal retrieval** (ECG↔Echo)

## Evaluation Protocol

- Zero-shot, linear probing, full fine-tuning, few-shot (1/5/10%)
- Patient-level temporal splits (70/10/20)
- Unimodal vs multimodal ablations
- External validation on independent datasets
- Metrics: AUROC, AUPRC, F1, MAE, R²

## File Structure

```
code/
  src/
    config.py           # Configuration management
    data/
      mimic_paired.py   # MIMIC-IV paired ECG+Echo dataset
      echonet.py        # EchoNet-Dynamic dataset
      ptbxl.py          # PTB-XL ECG dataset
      transforms.py     # Data augmentations
    models/
      ecg_encoder.py    # wav2vec 2.0 ECG encoder (ECG-FM)
      echo_encoder.py   # VideoMAE echo encoder
      text_encoder.py   # BioCLIP text encoder
      fusion.py         # Cross-attention fusion module
      heads.py          # Downstream task heads
      echo_ecg_fm.py    # Full multimodal model
    losses.py           # InfoNCE + multi-pair contrastive losses
    train_pretrain.py   # Stage 1: Contrastive pretraining
    train_finetune.py   # Stage 2: Supervised fine-tuning
    evaluate.py         # Full evaluation suite
    run_ablation.py     # Ablation experiments
    run_retrieval.py    # Cross-modal retrieval evaluation
    utils.py            # Metrics, seeding, logging, IO
  configs/
    pretrain.yaml       # Pretraining hyperparameters
    finetune_ef.yaml    # LVEF fine-tuning config
    finetune_disease.yaml # Disease classification config
    ablation.yaml       # Ablation sweep config
experiments/
  run_pretrain.sh       # Stage 1 pipeline
  run_finetune.sh       # Stage 2 pipeline
  run_all.sh            # Full experiment pipeline
  run_ablation.sh       # Ablation sweep
docs/
  LITERATURE_REVIEW.md  # Full literature review
  EXPERIMENT_DESIGN.md  # Detailed experiment design
  CLAUDE_MANUSCRIPT_PROMPT.md # Manuscript generation prompt
```

## Setup

```bash
pip install -r requirements.txt
# Download datasets (requires PhysioNet credentials for MIMIC-IV)
python code/src/data/download_mimic.py --output data/mimic
```

## Compute Requirements

- Pretraining: 4× A100 80GB, ~72 hours
- Fine-tuning: 1× A100 80GB, ~12 hours per task
- Total estimated: ~120 GPU-hours

## Target Venue

NeurIPS 2026 / MICCAI 2026

## License

MIT
