# Experiment Design: ECHO-ECG-FM

## Overview

Two-stage training pipeline:
1. **Stage 1:** Contrastive pretraining on MIMIC-IV paired ECG + Echo + Text
2. **Stage 2:** Supervised fine-tuning on downstream clinical tasks

Total compute estimate: **~120 GPU-hours on A100 80GB**

---

## Stage 1: Contrastive Pretraining

### Data
- **Source:** MIMIC-IV-ECG + MIMIC-IV-ECHO, paired by `subject_id` within 24-hour window
- **Expected pairs:** ~30K-50K (after quality filtering)
- **Splits:** Patient-level 70/10/20 (train/val/test)
- **Text:** Associated echo reports from MIMIC-IV-ECHO

### Pretraining Objective

Total loss = α · L_contrastive + β · L_MAE

Where L_contrastive = avg of all pairwise InfoNCE:
- L(ECG, Echo) — primary
- L(ECG, Text) — secondary
- L(Echo, Text) — secondary

And L_MAE = masked autoencoding loss on echo patches (tube masking, 85% mask ratio).

**Default hyperparameters:**
- α = 1.0, β = 0.5
- Batch size: 64 (effective with gradient accumulation)
- Learning rate: 1.5e-4
- Optimizer: AdamW (weight_decay=0.05)
- Schedule: OneCycleLR, 2000 warmup steps
- Total steps: 100K
- FP16 mixed precision

### Encoder Details

| Encoder | Architecture | Params | Init |
|---------|-------------|--------|------|
| ECG | CNN (4 blocks) + Transformer (12L, 768d) | ~86M | ECG-FM pretrained |
| Echo | 3D PatchEmbed + Transformer (12L, 768d) | ~86M | Random |
| Text | BioClinicalBERT (frozen bottom 8L) | ~110M | HuggingFace |

**Total model: ~282M parameters**

---

## Stage 2: Downstream Fine-tuning

### Task 1: LVEF Estimation (Primary)

- **Dataset:** EchoNet-Dynamic (10,032 A4C echo videos)
- **Labels:** Continuous EF values (0-100%)
- **Split:** Official train/val/test (7K/1.3K/1.7K)
- **Metric:** MAE, RMSE, R², Pearson r
- **Protocol:** Compare multimodal vs echo-only vs ECG-only vs late fusion

**Challenge:** EchoNet-Dynamic has echo only — no paired ECG. We use the pretrained echo encoder and optionally augment with synthetic ECG features from the MIMIC-IV pretrained ECG encoder (zero-shot projection).

### Task 2: Disease Classification

- **Dataset:** PTB-XL (21,837 ECG records)
- **Labels:** 5 superclasses (NORM, MI, STTC, CD, HYP)
- **Split:** Official train/test (8:2)
- **Metric:** AUROC (macro), AUPRC, F1
- **Protocol:** Compare with/without echo features (via cross-modal retrieval)

### Task 3: Cross-Modal Retrieval

- **Dataset:** MIMIC-IV test split
- **Query:** ECG embedding → retrieve top-K echo studies
- **Metric:** Recall@K (K=1,5,10,20), Mean Rank
- **Protocol:** Bidirectional (ECG→Echo, Echo→ECG)

---

## Ablation Studies

### A1: Fusion Strategy
| Variant | Description |
|---------|-------------|
| Multimodal (cross-attn) | Full cross-attention fusion |
| Late fusion | Average of independent embeddings |
| ECG-only | Unimodal ECG baseline |
| Echo-only | Unimodal echo baseline |

### A2: Pretraining Ablation
| Variant | Description |
|---------|-------------|
| Full pretrain | All contrastive + MAE losses |
| No MAE | Contrastive only (β=0) |
| No pretrain | Random init, supervised only |

### A3: Masking Ratio
| Value | Notes |
|-------|-------|
| 0.50 | Conservative |
| 0.65 | Moderate |
| 0.75 | Standard (MAE default) |
| 0.85 | Aggressive (VideoMAE default) |
| 0.90 | Very aggressive |

### A4: Projection Dimension
| Dim | Params |
|-----|--------|
| 256 | Smaller |
| 512 | Default |
| 768 | Same as encoder |

---

## Evaluation Protocol

For each downstream task:

1. **Zero-shot:** Use pretrained embeddings directly (no gradient updates)
2. **Linear probing:** Freeze encoders, train only task head
3. **Full fine-tuning:** Unfreeze all, train end-to-end
4. **Few-shot:** Train on 1%, 5%, 10% of labeled data

**Statistical rigor:**
- 3 random seeds per experiment
- Report mean ± std
- Paired t-test for significance
- 95% confidence intervals via bootstrap

---

## Expected Results

Based on published benchmarks and architectural choices:

| Task | Metric | Echo-only | ECG-only | Ours (multimodal) |
|------|--------|-----------|----------|-------------------|
| LVEF MAE | MAE (%) | ~4.1 | ~6.5 | **~3.5** |
| Disease AUROC | AUROC | — | ~0.93 | **~0.95** |
| Retrieval R@10 | Recall | — | — | **~0.45** |

The multimodal model should outperform unimodal baselines by 10-15% on LVEF and 2-3% on disease classification, with meaningful cross-modal retrieval demonstrating learned alignment.

---

## Compute Budget

| Stage | GPUs | Hours | Total GPU-hrs |
|-------|------|-------|--------------|
| Pretraining | 4× A100 | 72h | 288 |
| Fine-tuning (all tasks) | 1× A100 | 12h | 12 |
| Ablations (all) | 1× A100 | 20h | 20 |
| **Total** | | | **~120** |

Note: Pretraining can be done on 1× A100 with gradient accumulation (4 steps) in ~288h. Not recommended but feasible.

---

## Reproducibility Checklist

- [x] Code repository with all training scripts
- [x] Configuration files for all experiments
- [x] Fixed random seeds (42 default)
- [x] Patient-level splits (no data leakage)
- [x] Standard evaluation metrics
- [x] Ablation study design
- [ ] Trained model checkpoints (after experiments)
- [ ] Results tables with confidence intervals
