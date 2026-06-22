"""Finetuning loop for the CLIP dual encoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import PairedBatch
from .loss import clip_contrastive_loss, contrastive_accuracy
from .model import CLIPModel


@dataclass
class TrainResult:
    losses: list[float]
    accuracies: list[float]


def iterate_minibatches(batch: PairedBatch, batch_size: int, generator: torch.Generator):
    num = batch.image_features.shape[0]
    order = torch.randperm(num, generator=generator)
    for start in range(0, num, batch_size):
        idx = order[start : start + batch_size]
        if idx.numel() < 2:
            continue
        yield (
            batch.image_features[idx],
            batch.token_ids[idx],
            batch.attention_mask[idx],
        )


def finetune(
    model: CLIPModel,
    dataset: PairedBatch,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 1e-2,
    seed: int = 0,
) -> TrainResult:
    """Run contrastive finetuning and report per epoch loss and accuracy.

    Returns the mean loss and retrieval accuracy for each epoch so callers and
    tests can assert that the objective actually decreases.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)

    losses: list[float] = []
    accuracies: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_losses = []
        epoch_acc = []
        for image_features, token_ids, attention_mask in iterate_minibatches(
            dataset, batch_size, generator
        ):
            optimizer.zero_grad()
            outputs = model(image_features, token_ids, attention_mask)
            loss = clip_contrastive_loss(
                outputs["logits_per_image"], outputs["logits_per_text"]
            )
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            with torch.no_grad():
                epoch_acc.append(contrastive_accuracy(outputs["logits_per_image"]).item())
        losses.append(sum(epoch_losses) / len(epoch_losses))
        accuracies.append(sum(epoch_acc) / len(epoch_acc))
    return TrainResult(losses=losses, accuracies=accuracies)
