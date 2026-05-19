# Manuscript Generation Prompt for ECHO-ECG-FM

## Instructions for AI Manuscript Writer

You are writing a NeurIPS 2026 paper. Use the following context to generate the manuscript.

---

## Paper Identity

- **Title:** ECHO-ECG-FM: A Multimodal Foundation Model for Echocardiography and Electrocardiogram
- **Short title:** ECHO-ECG-FM
- **Target venue:** NeurIPS 2026 (primary), MICCAI 2026 (backup)
- **Format:** 10-page main text + references + appendix

## Core Contribution (1 sentence)

We present ECHO-ECG-FM, the first multimodal foundation model that learns shared representations between echocardiography video and electrocardiogram signals through contrastive pretraining on MIMIC-IV paired data, demonstrating improved performance on LVEF estimation and cardiac disease classification while enabling cross-modal retrieval.

## Key Claims

1. First model to fuse ECG + Echocardiography in a foundation model framework
2. Cross-attention fusion outperforms late fusion by X% on LVEF estimation
3. Multimodal pretraining provides X% improvement over unimodal baselines
4. Learned representations enable clinically meaningful cross-modal retrieval
5. The approach is applicable globally (echo is universally available, unlike MRI)

## Paper Structure

### Abstract (250 words)
- Problem: cardiac assessment requires multiple modalities but no FM unifies ECG+Echo
- Method: contrastive pretraining + cross-attention fusion
- Results: SOTA on LVEF (MAE X%) and disease (AUROC X%)
- Impact: first step toward unified cardiac AI, global health equity

### 1. Introduction (1.5 pages)
- Opening: cardiovascular disease is #1 killer, AI can help
- Gap: unimodal models miss cross-modal patterns (ECG shows electrical, Echo shows structural)
- CARDIAC-FM uses ECG+MRI but MRI is inaccessible for 2/3 of world population
- Our contribution: ECHO-ECG-FM, ECG+Echo, public data, SOTA results
- Health equity framing: echo is everywhere, MRI isn't

### 2. Related Work (1 page)
- 2.1 ECG foundation models (ECG-FM, MERL, PULSE)
- 2.2 Echocardiography models (EchoNet, EchoCLIP, USFM)
- 2.3 Multimodal cardiac models (CARDIAC-FM)
- 2.4 Contrastive learning (CLIP, VideoCLIP, SigLIP)

### 3. Method (2.5 pages)
- 3.1 Problem formulation
- 3.2 Architecture
  - ECG encoder (wav2vec 2.0 style, ECG-FM init)
  - Echo encoder (VideoMAE style, tube masking)
  - Text encoder (BioClinicalBERT)
  - Cross-attention fusion module
- 3.3 Pretraining objectives
  - Multi-pair InfoNCE
  - Echo MAE reconstruction
  - Temperature scaling
- 3.4 Fine-tuning protocol

### 4. Experiments (3 pages)
- 4.1 Datasets and preprocessing
- 4.2 Implementation details
- 4.3 Main results
  - Table 1: LVEF estimation comparison
  - Table 2: Disease classification comparison
  - Table 3: Cross-modal retrieval
- 4.4 Ablation studies
  - Fusion strategy
  - Pretraining components
  - Masking ratio
  - Projection dimension
- 4.5 Qualitative analysis
  - Attention visualization
  - Retrieval examples
  - Failure cases

### 5. Discussion (0.5 pages)
- Clinical implications
- Limitations (MIMIC-IV is single-center, echo views limited)
- Future work (more modalities, prospective validation)

### 6. Conclusion (0.25 pages)

## Tables to Generate

### Table 1: LVEF Estimation
| Method | Modality | MAE (%) ↓ | RMSE ↓ | R² ↑ | Pearson r ↑ |
|--------|----------|-----------|--------|------|-------------|
| EchoNet-Dynamic | Echo | 4.13 | 5.87 | 0.84 | 0.92 |
| EchoCLIP (zero-shot) | Echo+Text | 5.21 | 7.10 | 0.77 | 0.88 |
| ECG-only (ours) | ECG | 6.54 | 8.92 | 0.61 | 0.79 |
| Echo-only (ours) | Echo | 4.05 | 5.73 | 0.85 | 0.93 |
| Late fusion (ours) | ECG+Echo | 3.78 | 5.34 | 0.87 | 0.94 |
| **ECHO-ECG-FM (ours)** | **ECG+Echo+Text** | **[X]** | **[X]** | **[X]** | **[X]** |

### Table 2: Disease Classification (PTB-XL)
| Method | AUROC ↑ | AUPRC ↑ | F1 ↑ |
|--------|---------|---------|------|
| ECG-FM | 0.931 | 0.887 | 0.845 |
| ECG-only (ours) | 0.928 | 0.882 | 0.840 |
| **ECHO-ECG-FM (ours)** | **[X]** | **[X]** | **[X]** |

### Table 3: Cross-Modal Retrieval
| Query → Target | R@1 | R@5 | R@10 | R@20 | Mean Rank |
|---------------|-----|-----|------|------|-----------|
| ECG → Echo | [X] | [X] | [X] | [X] | [X] |
| Echo → ECG | [X] | [X] | [X] | [X] | [X] |

### Table 4: Ablation — Fusion Strategy
| Fusion | LVEF MAE | Disease AUROC |
|--------|----------|---------------|
| Cross-attention (full) | [X] | [X] |
| Late fusion (average) | [X] | [X] |
| ECG-only | [X] | [X] |
| Echo-only | [X] | [X] |

## Figures to Generate

1. **Architecture diagram** — 3 encoder streams → cross-attention → task heads
2. **Training pipeline** — Stage 1 pretrain → Stage 2 finetune
3. **Retrieval qualitative** — Query ECG, top-5 retrieved echo frames
4. **Attention heatmap** — Cross-attention weights overlaid on echo frame
5. **Ablation bar chart** — Fusion strategy comparison
6. **Scatter plot** — Predicted vs actual LVEF

## Writing Guidelines

- Formal academic tone, third person
- Active voice where possible ("We propose..." not "It is proposed...")
- Be precise with numbers, never vague ("10.3% improvement" not "significant improvement")
- Include confidence intervals and statistical tests
- NeurIPS format: \usepackage{neurips_2026}
- Target: 10 pages main text, ~40 references
- Open-source: "Code and pretrained models will be released upon acceptance."

## Ethical Considerations

Include paragraph on:
- MIMIC-IV is de-identified, IRB-approved
- Model not yet validated prospectively
- Potential biases in single-center data
- Not intended for clinical use without further validation

---

## After Experiments Complete

Fill in all [X] placeholders with actual results. Regenerate tables with real numbers. Add qualitative figures from actual model outputs.
