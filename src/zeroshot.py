"""Zero shot classification with class prompts.

Given a trained dual encoder, classify images by comparing each image
embedding to the embedding of every class prompt and taking the most similar
class. This is the same procedure CLIP uses for open vocabulary recognition.
"""

from __future__ import annotations

import torch

from .data import ZeroShotDataset
from .model import CLIPModel


@torch.no_grad()
def zero_shot_predict(model: CLIPModel, dataset: ZeroShotDataset) -> torch.Tensor:
    """Return predicted class indices for every image in the dataset."""
    model.eval()
    image_embeds = model.encode_image(dataset.image_features)
    class_embeds = model.encode_text(dataset.class_token_ids, dataset.class_attention_mask)
    logits = image_embeds @ class_embeds.t()
    return logits.argmax(dim=1)


@torch.no_grad()
def zero_shot_accuracy(model: CLIPModel, dataset: ZeroShotDataset) -> float:
    """Top 1 zero shot accuracy over the dataset."""
    predictions = zero_shot_predict(model, dataset)
    correct = (predictions == dataset.labels).float().mean().item()
    return correct
