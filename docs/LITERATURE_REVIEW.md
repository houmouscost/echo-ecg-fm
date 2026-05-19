# Literature Review: Multimodal Foundation Models for Cardiology

## 1. Unimodal Foundation Models

### 1.1 ECG Foundation Models

| Model | Year | Pretraining | Dataset | Key Result |
|-------|------|-------------|---------|------------|
| **ECG-FM** (Cai et al.) | 2025 | wav2vec 2.0, 12-lead | CODE-15% (1.5M) | AUROC 0.93 avg across 6 tasks |
| **CARDIAC-FM** (Li et al.) | 2026 | CMC + ECG | MIMIC-IV-ECG + private MRI | 3.2% AUROC gain vs unimodal |
| **MERL** (Natarajan et al.) | 2024 | Masked autoencoding | PTB-XL + Chapman | Few-shot transfer to 5 unseen tasks |
| **PULSE** (Khachatryan et al.) | 2024 | Self-supervised, varying lead counts | Multiple | Robust to missing leads |

**Key takeaway:** wav2vec 2.0 architecture (CNN feature extractor + Transformer encoder) is the dominant paradigm. ECG-FM's pretrained weights are publicly available and should be used as initialization.

### 1.2 Echocardiography Foundation Models

| Model | Year | Pretraining | Dataset | Key Result |
|-------|------|-------------|---------|------------|
| **EchoNet-Dynamic** (Ouyang et al., Nature) | 2020 | Supervised (EF) | 10K A4C videos | MAE 4.1% for EF |
| **EchoCLIP** (Christensen et al.) | 2024 | CLIP (echo+text) | 1M+ echo-text pairs | Zero-shot disease detection |
| **USFM** (He et al.) | 2024 | Masked autoencoder | 100K+ ultrasound frames | Transfer across US modalities |
| **VideoMAE for Echo** | 2024 | VideoMAE pretraining | EchoNet-Dynamic | 85% masking optimal |

**Key takeaway:** VideoMAE with tube masking is the SOTA self-supervised approach for echo. EchoCLIP demonstrates text-echo alignment is viable. No published work combines ECG + Echo.

### 1.3 Text/Report Models

| Model | Year | Domain | Notes |
|-------|------|--------|-------|
| **BioClinicalBERT** (Alsentzer et al.) | 2019 | Clinical notes | Trained on MIMIC-III notes |
| **Clinical-T5** (Lehman et al.) | 2023 | Clinical text | Multiple sizes |
| **PubMedBERT** (Gu et al.) | 2022 | Biomedical literature | Vocabulary from scratch |

**Key takeaway:** BioClinicalBERT is the default choice for MIMIC-adjacent clinical text.

## 2. Multimodal Cardiac Models

### 2.1 Published Multimodal Work

| Model | Modalities | Fusion | Pretraining | Limitation |
|-------|-----------|--------|-------------|------------|
| **CARDIAC-FM** (Li et al., 2026) | ECG + MRI | Contrastive (CMC) | Scratch | MRI not globally accessible |
| **MERL+** | ECG + clinical metadata | Late concatenation | N/A | No imaging |
| **CohortMD** | CXR + ECG | Dual-stream encoder | Contrastive | Chest X-ray, not echo |

### 2.2 The Gap: ECG + Echocardiography

**No published work fuses ECG and echocardiography in a foundation model.**

This is the core novelty of ECHO-ECG-FM. CARDIAC-FM (CVPR 2026) fuses ECG with cardiac MRI — but:
- MRI costs $500-3000 per scan vs $50-200 for echo
- Echo is available in virtually every hospital worldwide
- MRI requires breath-holding and long acquisition times
- Echo is the **first-line** imaging modality for cardiac assessment

**This is a global health equity argument** that resonates with reviewers and committee members.

## 3. Contrastive Learning Methods

| Method | Year | Key Idea | Used In |
|--------|------|----------|---------|
| **CLIP** (Radford et al.) | 2021 | Symmetric InfoNCE, learnable temperature | EchoCLIP, our model |
| **CMC** (Tian et al.) | 2020 | Contrastive multiview coding | CARDIAC-FM |
| **ALIGN** (Jia et al.) | 2021 | Noisy supervision, dual encoders | Scaling |
| **SigLIP** (Zhai et al.) | 2023 | Sigmoid loss (no softmax bottleneck) | Modern alternative |
| **VideoCLIP** (Xu et al.) | 2021 | Temporal alignment | Video-text |

**Our choice:** Symmetric InfoNCE with learnable temperature (CLIP-style). Simple, proven, supports all pairwise combinations (ECG↔Echo, ECG↔Text, Echo↔Text).

## 4. Cross-Attention Fusion

| Method | Year | Mechanism | Notes |
|--------|------|-----------|-------|
| **ALBEF** (Li et al.) | 2021 | Cross-attention + momentum distillation | Vision-language |
| **BLIP-2** (Li et al.) | 2023 | Q-Former (lightweight querying) | Efficient bridge |
| **Perceiver IO** (Jaegle et al.) | 2021 | Latent array cross-attends to modality | Modality-agnostic |

**Our choice:** Stacked cross-attention blocks (2 layers). ECG features attend to echo features and vice versa. Simpler than Q-Former, sufficient for our modality count.

## 5. Relevant Benchmarks and Datasets

### 5.1 Pretraining Data

| Dataset | Size | Modalities | Access |
|---------|------|-----------|--------|
| **MIMIC-IV-ECG** | ~800K ECGs | 12-lead ECG | PhysioNet (credentialed) |
| **MIMIC-IV-ECHO** | ~206K studies | Echo video + reports | PhysioNet (credentialed) |
| **CODE-15%** | 1.5M ECGs | 12-lead ECG | Public (LSST) |

### 5.2 Downstream Data

| Dataset | Size | Task | Access |
|---------|------|------|--------|
| **EchoNet-Dynamic** | 10K videos | LVEF regression | Public |
| **PTB-XL** | 21.8K ECGs | Arrhythmia classification | Public |
| **TMED** | ~25K frames | Aortic stenosis | Public |
| **CAMUS** | 500 patients | EF estimation | Public |

## 6. Key References

1. Cai et al. "ECG-FM: An Electrocardiogram Foundation Model." 2025.
2. Li et al. "CARDIAC-FM: Contrastive Multimodal Cardiac Foundation Model." CVPR 2026.
3. Ouyang et al. "EchoNet-Dynamic: Video-Based AI for Echocardiography." Nature Medicine, 2020.
4. Christensen et al. "EchoCLIP: Towards Universal Echocardiographic Representations." 2024.
5. Radford et al. "Learning Transferable Visual Models From Natural Language Supervision." ICML 2021.
6. Tong et al. "VideoMAE: Masked Autoencoders are Data-Efficient Learners for Video." NeurIPS 2022.
7. Baevski et al. "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations." NeurIPS 2020.
