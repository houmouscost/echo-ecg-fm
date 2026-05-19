"""VideoMAE-based echo video encoder with tube masking."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PatchEmbed3D(nn.Module):
    def __init__(self, num_frames=16, image_size=112, patch_size=(2,16,16), in_channels=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.t_grid = num_frames // patch_size[0]
        self.h_grid = image_size // patch_size[1]
        self.w_grid = image_size // patch_size[2]
        self.num_patches = self.t_grid * self.h_grid * self.w_grid
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, num_layers=12, num_heads=12, ff_dim=3072, dropout=0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        return self.norm(self.encoder(x, src_key_padding_mask=mask))


class VideoMAEDecoder(nn.Module):
    def __init__(self, enc_dim=768, dec_dim=512, num_patches=392, num_layers=4, num_heads=8,
                 patch_dim=3*2*16*16):
        super().__init__()
        self.num_patches = num_patches
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dec_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dec_dim, nhead=num_heads, dim_feedforward=dec_dim*4,
            activation="gelu", batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(dec_dim, patch_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, visible_tokens, visible_ids, all_ids):
        B = visible_tokens.shape[0]
        visible_tokens = self.enc_to_dec(visible_tokens)
        full_tokens = self.mask_token.expand(B, self.num_patches, -1).clone()
        for b in range(B):
            full_tokens[b, visible_ids[b].tolist()] = visible_tokens[b]
        full_tokens = full_tokens + self.pos_embed
        decoded = self.decoder(full_tokens)
        return self.head(decoded)


class EchoEncoder(nn.Module):
    """Echo video encoder with VideoMAE pretraining support."""

    def __init__(
        self, num_frames=16, image_size=112, patch_size=(2,16,16),
        in_channels=3, hidden_size=768, num_layers=12, num_heads=12,
        ff_dim=3072, dropout=0.0, mask_ratio=0.85, projection_dim=512,
        pretrained_path=None,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed3D(num_frames, image_size, patch_size, in_channels, hidden_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, hidden_size))
        self.encoder = TransformerEncoder(hidden_size, num_layers, num_heads, ff_dim, dropout)
        self.decoder = VideoMAEDecoder(hidden_size, 512, self.patch_embed.num_patches)
        self.mask_ratio = mask_ratio
        self.norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, projection_dim),
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if pretrained_path:
            state_dict = torch.load(pretrained_path, map_location="cpu")
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.load_state_dict(state_dict, strict=False)

    def random_masking(self, x):
        B, N, D = x.shape
        num_visible = int(N * (1 - self.mask_ratio))
        ids = torch.rand(B, N, device=x.device).argsort(dim=1)
        visible_ids = ids[:, :num_visible]
        idx = visible_ids.unsqueeze(-1).expand(-1, -1, D)
        visible_tokens = torch.gather(x, dim=1, index=idx)
        return visible_tokens, visible_ids, ids

    def forward_pretrain(self, video):
        x = video.permute(0, 2, 1, 3, 4)
        patches = self.patch_embed(x) + self.pos_embed[:, 1:, :]
        visible_tokens, visible_ids, all_ids = self.random_masking(patches)
        encoded = self.encoder(visible_tokens)
        reconstructed = self.decoder(encoded, visible_ids, all_ids)
        target = self.patch_embed.proj(x).flatten(2).permute(0, 2, 1)
        mask = torch.ones(patches.shape[1], dtype=torch.bool, device=x.device)
        mask[visible_ids[0].tolist()] = False
        loss = F.mse_loss(reconstructed[:, mask], target[:, mask])
        return loss, reconstructed

    def forward(self, video, return_features=False):
        x = video.permute(0, 2, 1, 3, 4)
        patches = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embed
        encoded = self.encoder(tokens)
        if return_features:
            return encoded[:, 1:]
        cls_out = self.norm(encoded[:, 0])
        return F.normalize(self.projection(cls_out), dim=-1)
