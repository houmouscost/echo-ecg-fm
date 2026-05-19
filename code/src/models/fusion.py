"""Cross-attention fusion module for multimodal feature alignment."""
import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim=768, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn_a = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_b = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.ff_a = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim*4, dim), nn.Dropout(dropout))
        self.ff_b = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim*4, dim), nn.Dropout(dropout))
        self.norm_ff_a = nn.LayerNorm(dim)
        self.norm_ff_b = nn.LayerNorm(dim)

    def forward(self, x_a, x_b):
        attn_a, _ = self.cross_attn_a(query=x_a, key=x_b, value=x_b)
        x_a = self.norm_a(x_a + attn_a)
        attn_b, _ = self.cross_attn_b(query=x_b, key=x_a, value=x_a)
        x_b = self.norm_b(x_b + attn_b)
        x_a = self.norm_ff_a(x_a + self.ff_a(x_a))
        x_b = self.norm_ff_b(x_b + self.ff_b(x_b))
        return x_a, x_b


class CrossAttentionFusion(nn.Module):
    def __init__(self, ecg_dim=768, echo_dim=768, fusion_dim=768,
                 num_layers=2, num_heads=8, dropout=0.1, projection_dim=512):
        super().__init__()
        self.ecg_proj = nn.Linear(ecg_dim, fusion_dim) if ecg_dim != fusion_dim else nn.Identity()
        self.echo_proj = nn.Linear(echo_dim, fusion_dim) if echo_dim != fusion_dim else nn.Identity()
        self.layers = nn.ModuleList([CrossAttentionBlock(fusion_dim, num_heads, dropout) for _ in range(num_layers)])
        self.output_proj = nn.Sequential(nn.Linear(fusion_dim*2, fusion_dim), nn.GELU(),
                                         nn.Linear(fusion_dim, projection_dim))

    def forward(self, ecg_features, echo_features):
        x_ecg = self.ecg_proj(ecg_features)
        x_echo = self.echo_proj(echo_features)
        for layer in self.layers:
            x_ecg, x_echo = layer(x_ecg, x_echo)
        ecg_pooled = x_ecg.mean(dim=1)
        echo_pooled = x_echo.mean(dim=1)
        return self.output_proj(torch.cat([ecg_pooled, echo_pooled], dim=-1))
