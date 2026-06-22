"""Contrastive (InfoNCE) loss for the CLIP dual encoder.

For a batch of paired image and text embeddings the loss treats the matched
pair on the diagonal as the positive and every other pair in the batch as a
negative. It is the symmetric cross entropy over image to text and text to
image similarity, which is the standard CLIP objective.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_contrastive_loss(
    logits_per_image: torch.Tensor,
    logits_per_text: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE loss.

    Args:
        logits_per_image: (B, B) temperature scaled similarities, image rows.
        logits_per_text: (B, B) the transpose, text rows.

    Returns:
        Scalar loss, the mean of the two cross entropy directions.
    """
    batch_size = logits_per_image.shape[0]
    targets = torch.arange(batch_size, device=logits_per_image.device)
    image_loss = F.cross_entropy(logits_per_image, targets)
    text_loss = F.cross_entropy(logits_per_text, targets)
    return 0.5 * (image_loss + text_loss)


def contrastive_accuracy(logits_per_image: torch.Tensor) -> torch.Tensor:
    """Fraction of images whose top scoring text is the correct pair.

    A quick retrieval style diagnostic, useful for tracking that the model is
    actually learning to align matched pairs during finetuning.
    """
    batch_size = logits_per_image.shape[0]
    targets = torch.arange(batch_size, device=logits_per_image.device)
    predictions = logits_per_image.argmax(dim=1)
    return (predictions == targets).float().mean()
