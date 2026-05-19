"""Loss functions for ECHO-ECG-FM."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, temperature_init=0.07, learnable=True):
        super().__init__()
        if learnable:
            self.logit_scale = nn.Parameter(torch.ones(1) * torch.log(torch.tensor(1.0 / temperature_init)))
        else:
            self.register_buffer("logit_scale", torch.ones(1) * torch.log(torch.tensor(1.0 / temperature_init)))

    @property
    def scale(self):
        return self.logit_scale.exp().clamp(max=100.0)

    def forward(self, emb_a, emb_b):
        scale = self.scale
        logits = scale * torch.mm(emb_a, emb_b.T)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


class MultiPairContrastiveLoss(nn.Module):
    def __init__(self, temperature_init=0.07):
        super().__init__()
        self.infonce = InfoNCELoss(temperature_init, learnable=True)

    def forward(self, embeddings):
        keys = list(embeddings.keys())
        total_loss = torch.tensor(0.0, device=next(iter(embeddings.values())).device)
        num_pairs = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                total_loss = total_loss + self.infonce(embeddings[keys[i]], embeddings[keys[j]])
                num_pairs += 1
        return total_loss / max(num_pairs, 1)
