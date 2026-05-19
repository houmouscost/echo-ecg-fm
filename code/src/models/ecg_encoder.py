"""wav2vec 2.0-style ECG encoder. Compatible with ECG-FM pretrained weights."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvFeatureExtractor(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=256, num_blocks=4):
        super().__init__()
        layers = []
        for i in range(num_blocks):
            in_ch = in_channels if i == 0 else hidden_channels
            layers.extend([
                nn.Conv1d(in_ch, hidden_channels, kernel_size=2, stride=2),
                nn.GELU(),
                nn.LayerNorm([hidden_channels]),
            ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class RelativePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ECGTransformerEncoder(nn.Module):
    def __init__(self, hidden_size=768, num_layers=12, num_heads=12, ff_dim=3072, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoding = RelativePositionalEncoding(hidden_size)

    def forward(self, x, mask=None):
        x = self.pos_encoding(x)
        return self.encoder(x, src_key_padding_mask=mask)


class ECGEncoder(nn.Module):
    """Full ECG encoder: CNN feature extractor + Transformer."""

    def __init__(
        self, num_leads=12, cnn_channels=256, cnn_blocks=4,
        hidden_size=768, num_layers=12, num_heads=12, ff_dim=3072,
        dropout=0.1, projection_dim=512, pretrained_path=None,
    ):
        super().__init__()
        self.feature_extractor = ConvFeatureExtractor(num_leads, cnn_channels, cnn_blocks)
        self.feature_proj = nn.Linear(cnn_channels, hidden_size)
        self.transformer = ECGTransformerEncoder(hidden_size, num_layers, num_heads, ff_dim, dropout)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, projection_dim),
        )
        if pretrained_path:
            self.load_pretrained(pretrained_path)

    def load_pretrained(self, path):
        state_dict = torch.load(path, map_location="cpu")
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        self.load_state_dict(state_dict, strict=False)
        print(f"Loaded ECG pretrained weights from {path}")

    def forward(self, x, return_features=False):
        features = self.feature_extractor(x)
        features = features.transpose(1, 2)
        features = self.feature_proj(features)
        features = self.transformer(features)
        if return_features:
            return features
        pooled = features.mean(dim=1)
        projected = self.projection(pooled)
        return F.normalize(projected, dim=-1)
