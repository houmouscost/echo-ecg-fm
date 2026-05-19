"""Configuration management for ECHO-ECG-FM."""
import yaml
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path


@dataclass
class ECGConfig:
    num_leads: int = 12
    sampling_rate: int = 500
    duration_seconds: float = 5.0
    segment_length: int = 2500
    cnn_channels: int = 256
    cnn_blocks: int = 4
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    ff_dim: int = 3072
    dropout: float = 0.1
    mask_prob: float = 0.065
    mask_length: int = 10
    pretrained_path: Optional[str] = None


@dataclass
class EchoConfig:
    image_size: int = 112
    num_frames: int = 16
    patch_size: tuple = (2, 16, 16)
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    ff_dim: int = 3072
    dropout: float = 0.0
    mask_ratio: float = 0.85
    decoder_hidden_size: int = 512
    decoder_num_layers: int = 4
    decoder_num_heads: int = 8
    pretrained_path: Optional[str] = None


@dataclass
class TextConfig:
    model_name: str = "emilyalsentzer/Bio_ClinicalBERT"
    max_length: int = 128
    hidden_size: int = 768
    projection_dim: int = 512


@dataclass
class FusionConfig:
    projection_dim: int = 512
    temperature_init: float = 0.07
    cross_attn_layers: int = 2
    cross_attn_heads: int = 8
    cross_attn_dropout: float = 0.1


@dataclass
class PretrainConfig:
    batch_size: int = 64
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_steps: int = 2000
    max_steps: int = 100000
    contrastive_weight: float = 1.0
    mae_weight: float = 0.5
    data_path: str = "data/mimic"
    num_workers: int = 8
    log_every: int = 100
    save_every: int = 5000
    eval_every: int = 2000
    output_dir: str = "results/pretrain"
    fp16: bool = True
    seed: int = 42


@dataclass
class FinetuneConfig:
    task: str = "lvef"
    batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    num_epochs: int = 20
    freeze_encoders: bool = False
    freeze_ecg: bool = False
    freeze_echo: bool = False
    few_shot_fraction: Optional[float] = None
    data_path: str = "data"
    num_workers: int = 8
    log_every: int = 50
    eval_every: int = 500
    output_dir: str = "results/finetune"
    fp16: bool = True
    seed: int = 42
    pretrained_path: Optional[str] = None


@dataclass
class ExperimentConfig:
    ecg: ECGConfig = field(default_factory=ECGConfig)
    echo: EchoConfig = field(default_factory=EchoConfig)
    text: TextConfig = field(default_factory=TextConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)


def load_config(path: str) -> ExperimentConfig:
    with open(path, "r") as f:
        d = yaml.safe_load(f)
    return ExperimentConfig(**d)
