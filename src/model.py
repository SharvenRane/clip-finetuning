"""A small, configurable CLIP style dual encoder.

The model has two towers, one for images and one for text. Each tower maps
its input to a shared embedding space. Embeddings are L2 normalized and
compared with a temperature scaled cosine similarity, exactly as in the
original CLIP formulation. The towers here are deliberately tiny so that the
whole thing trains in milliseconds on CPU and never downloads weights.

The image tower accepts a feature vector (for example the pooled output of a
frozen vision backbone, or in tests a synthetic feature). The text tower
accepts token id sequences and embeds them with a learned table followed by
mean pooling. This keeps the contract identical to a real CLIP while staying
trivially testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CLIPConfig:
    """Configuration for the tiny dual encoder."""

    image_feature_dim: int = 32
    vocab_size: int = 64
    text_seq_len: int = 8
    text_embed_dim: int = 32
    projection_dim: int = 16
    hidden_dim: int = 64
    init_logit_scale: float = math.log(1.0 / 0.07)
    max_logit_scale: float = math.log(100.0)


class ImageEncoder(nn.Module):
    """Maps a precomputed image feature vector to the shared space."""

    def __init__(self, config: CLIPConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.image_feature_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.projection_dim),
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.net(image_features)


class TextEncoder(nn.Module):
    """Embeds token ids with a table, mean pools, then projects."""

    def __init__(self, config: CLIPConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.text_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(config.text_embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.projection_dim),
        )

    def forward(self, token_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        embedded = self.token_embedding(token_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(embedded.dtype)
            summed = (embedded * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        else:
            pooled = embedded.mean(dim=1)
        return self.net(pooled)


class CLIPModel(nn.Module):
    """Dual encoder with a learned temperature.

    The forward pass returns L2 normalized embeddings for both modalities and
    the current logit scale. A helper computes the symmetric similarity logits
    used by the contrastive loss and by zero shot classification.
    """

    def __init__(self, config: CLIPConfig | None = None):
        super().__init__()
        self.config = config or CLIPConfig()
        self.image_encoder = ImageEncoder(self.config)
        self.text_encoder = TextEncoder(self.config)
        self.logit_scale = nn.Parameter(torch.tensor(float(self.config.init_logit_scale)))

    def encode_image(self, image_features: torch.Tensor) -> torch.Tensor:
        embeddings = self.image_encoder(image_features)
        return F.normalize(embeddings, dim=-1)

    def encode_text(self, token_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        embeddings = self.text_encoder(token_ids, attention_mask)
        return F.normalize(embeddings, dim=-1)

    def clamped_logit_scale(self) -> torch.Tensor:
        """Temperature clamped to a sane range, then exponentiated."""
        return self.logit_scale.clamp(max=self.config.max_logit_scale).exp()

    def forward(
        self,
        image_features: torch.Tensor,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        image_embeds = self.encode_image(image_features)
        text_embeds = self.encode_text(token_ids, attention_mask)
        logit_scale = self.clamped_logit_scale()
        logits_per_image = logit_scale * image_embeds @ text_embeds.t()
        logits_per_text = logits_per_image.t()
        return {
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "logits_per_image": logits_per_image,
            "logits_per_text": logits_per_text,
            "logit_scale": logit_scale,
        }
