"""ECHO-ECG-FM: Full multimodal foundation model."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from .ecg_encoder import ECGEncoder
from .echo_encoder import EchoEncoder
from .text_encoder import TextEncoder
from .fusion import CrossAttentionFusion
from .heads import RegressionHead, ClassificationHead, RetrievalHead


class EchoECGFM(nn.Module):
    """ECHO-ECG-FM: Multimodal foundation model for Echo + ECG + Text."""

    def __init__(
        self, ecg_num_leads=12, ecg_cnn_channels=256, ecg_hidden_size=768,
        ecg_num_layers=12, ecg_num_heads=12,
        echo_num_frames=16, echo_image_size=112, echo_hidden_size=768,
        echo_num_layers=12, echo_num_heads=12, echo_mask_ratio=0.85,
        text_model_name="emilyalsentzer/Bio_ClinicalBERT", text_hidden_size=768,
        projection_dim=512, temperature_init=0.07,
        fusion_num_layers=2, fusion_num_heads=8,
        num_classes=5, ecg_pretrained=None, echo_pretrained=None,
    ):
        super().__init__()
        self.ecg_encoder = ECGEncoder(
            num_leads=ecg_num_leads, hidden_size=ecg_hidden_size,
            num_layers=ecg_num_layers, num_heads=ecg_num_heads,
            cnn_channels=ecg_cnn_channels, projection_dim=projection_dim,
            pretrained_path=ecg_pretrained,
        )
        self.echo_encoder = EchoEncoder(
            num_frames=echo_num_frames, image_size=echo_image_size,
            hidden_size=echo_hidden_size, num_layers=echo_num_layers,
            num_heads=echo_num_heads, mask_ratio=echo_mask_ratio,
            projection_dim=projection_dim, pretrained_path=echo_pretrained,
        )
        self.text_encoder = TextEncoder(
            model_name=text_model_name, hidden_size=text_hidden_size,
            projection_dim=projection_dim,
        )
        self.logit_scale = nn.Parameter(
            torch.ones(1) * torch.log(torch.tensor(1.0 / temperature_init))
        )
        self.fusion = CrossAttentionFusion(
            ecg_dim=ecg_hidden_size, echo_dim=echo_hidden_size,
            fusion_dim=ecg_hidden_size, num_layers=fusion_num_layers,
            num_heads=fusion_num_heads, projection_dim=projection_dim,
        )
        self.ef_head = RegressionHead(projection_dim)
        self.disease_head = ClassificationHead(projection_dim, num_classes=num_classes)
        self.retrieval_head = RetrievalHead()

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(max=100.0)

    def _contrastive_loss(self, emb_a, emb_b, scale):
        logits = scale * torch.mm(emb_a, emb_b.T)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    def forward_contrastive(self, ecg, echo, input_ids=None, attention_mask=None):
        ecg_emb = self.ecg_encoder(ecg)
        echo_emb = self.echo_encoder(echo)
        losses = {}
        scale = self.scale
        losses["ecg_echo"] = self._contrastive_loss(ecg_emb, echo_emb, scale)
        if input_ids is not None and attention_mask is not None:
            text_emb = self.text_encoder(input_ids, attention_mask)
            losses["ecg_text"] = self._contrastive_loss(ecg_emb, text_emb, scale)
            losses["echo_text"] = self._contrastive_loss(echo_emb, text_emb, scale)
        mae_loss, _ = self.echo_encoder.forward_pretrain(echo)
        losses["echo_mae"] = mae_loss
        return losses

    def forward_pretrain(self, ecg, echo, input_ids=None, attention_mask=None,
                         contrastive_weight=1.0, mae_weight=0.5):
        losses = self.forward_contrastive(ecg, echo, input_ids, attention_mask)
        total = torch.tensor(0.0, device=ecg.device)
        for key, val in losses.items():
            if key == "echo_mae":
                total = total + mae_weight * val
            else:
                total = total + contrastive_weight * val
        losses["total"] = total
        return losses

    def forward_finetune(self, ecg=None, echo=None, input_ids=None,
                         attention_mask=None, task="lvef", modality="multimodal"):
        if modality == "multimodal" and ecg is not None and echo is not None:
            ecg_feat = self.ecg_encoder(ecg, return_features=True)
            echo_feat = self.echo_encoder(echo, return_features=True)
            fused = self.fusion(ecg_feat, echo_feat)
        elif modality == "late_fusion" and ecg is not None and echo is not None:
            fused = (self.ecg_encoder(ecg) + self.echo_encoder(echo)) / 2
        elif modality == "ecg_only" and ecg is not None:
            fused = self.ecg_encoder(ecg)
        elif modality == "echo_only" and echo is not None:
            fused = self.echo_encoder(echo)
        else:
            raise ValueError(f"Invalid modality: {modality}")
        if task == "lvef":
            return self.ef_head(fused)
        elif task == "disease":
            return self.disease_head(fused)
        elif task == "retrieval":
            return fused
        else:
            raise ValueError(f"Unknown task: {task}")
