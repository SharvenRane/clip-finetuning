"""Synthetic paired data for testing and demos.

Two generators live here. The first produces random but consistently paired
image features and token sequences so that the contrastive loss has a real
signal to fit. The second produces a separable classification dataset where
each class lives in its own region of feature space and is described by a
short class prompt, which is what the zero shot evaluation consumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PairedBatch:
    image_features: torch.Tensor
    token_ids: torch.Tensor
    attention_mask: torch.Tensor


def make_paired_dataset(
    num_samples: int,
    image_feature_dim: int,
    vocab_size: int,
    text_seq_len: int,
    seed: int = 0,
) -> PairedBatch:
    """Build a dataset where image i and caption i share a latent code.

    Each sample draws a latent vector. The image feature is a linear mixing of
    that latent plus noise. The caption tokens are a deterministic function of
    the latent quantized into the vocabulary. Because both modalities derive
    from the same latent, a contrastive model can learn to align them, so the
    loss is genuinely reducible.
    """
    generator = torch.Generator().manual_seed(seed)
    latent_dim = max(4, image_feature_dim // 4)
    latents = torch.randn(num_samples, latent_dim, generator=generator)

    image_mix = torch.randn(latent_dim, image_feature_dim, generator=generator)
    image_features = latents @ image_mix
    image_features = image_features + 0.05 * torch.randn(
        num_samples, image_feature_dim, generator=generator
    )

    # Quantize each latent dimension into a token bucket, tile to seq length.
    buckets = torch.clamp(
        ((latents - latents.min()) / (latents.max() - latents.min() + 1e-6) * (vocab_size - 1)).long(),
        0,
        vocab_size - 1,
    )
    if buckets.shape[1] >= text_seq_len:
        token_ids = buckets[:, :text_seq_len]
    else:
        repeats = (text_seq_len + buckets.shape[1] - 1) // buckets.shape[1]
        token_ids = buckets.repeat(1, repeats)[:, :text_seq_len]
    attention_mask = torch.ones_like(token_ids)
    return PairedBatch(image_features.float(), token_ids.long(), attention_mask.long())


@dataclass
class ZeroShotDataset:
    image_features: torch.Tensor
    labels: torch.Tensor
    class_token_ids: torch.Tensor
    class_attention_mask: torch.Tensor
    num_classes: int


def make_separable_zeroshot_dataset(
    num_classes: int,
    samples_per_class: int,
    image_feature_dim: int,
    vocab_size: int,
    text_seq_len: int,
    separation: float = 6.0,
    seed: int = 0,
) -> ZeroShotDataset:
    """Build a clearly separable classification dataset with class prompts.

    Each class is assigned a fixed prototype direction in feature space and a
    distinct class prompt (a unique token pattern). Image features are the
    class prototype plus small noise, and class prompts share the same latent
    pattern as their class images. With separation large relative to noise a
    trained encoder can classify these well above chance.
    """
    generator = torch.Generator().manual_seed(seed)
    latent_dim = max(4, image_feature_dim // 4)

    class_latents = torch.randn(num_classes, latent_dim, generator=generator)
    # Push class latents apart so regions do not overlap.
    class_latents = separation * torch.nn.functional.normalize(class_latents, dim=-1)
    image_mix = torch.randn(latent_dim, image_feature_dim, generator=generator)

    all_features = []
    all_labels = []
    for class_index in range(num_classes):
        latent = class_latents[class_index].unsqueeze(0).repeat(samples_per_class, 1)
        latent = latent + 0.25 * torch.randn(samples_per_class, latent_dim, generator=generator)
        features = latent @ image_mix
        all_features.append(features)
        all_labels.append(torch.full((samples_per_class,), class_index, dtype=torch.long))

    image_features = torch.cat(all_features, dim=0).float()
    labels = torch.cat(all_labels, dim=0).long()

    # Class prompts: quantize the class prototype latent into tokens.
    norm = (class_latents - class_latents.min()) / (class_latents.max() - class_latents.min() + 1e-6)
    buckets = torch.clamp((norm * (vocab_size - 1)).long(), 0, vocab_size - 1)
    if buckets.shape[1] >= text_seq_len:
        class_token_ids = buckets[:, :text_seq_len]
    else:
        repeats = (text_seq_len + buckets.shape[1] - 1) // buckets.shape[1]
        class_token_ids = buckets.repeat(1, repeats)[:, :text_seq_len]
    class_attention_mask = torch.ones_like(class_token_ids)

    return ZeroShotDataset(
        image_features=image_features,
        labels=labels,
        class_token_ids=class_token_ids.long(),
        class_attention_mask=class_attention_mask.long(),
        num_classes=num_classes,
    )


def zeroshot_to_paired(dataset: ZeroShotDataset) -> PairedBatch:
    """Pair each image with its own class prompt for contrastive finetuning.

    This mirrors realistic domain finetuning: you hold (image, class prompt)
    pairs from the target domain and finetune the dual encoder on them, then
    run zero shot recognition on held out images using the same class prompts.
    """
    token_ids = dataset.class_token_ids[dataset.labels]
    attention_mask = dataset.class_attention_mask[dataset.labels]
    return PairedBatch(
        image_features=dataset.image_features,
        token_ids=token_ids.long(),
        attention_mask=attention_mask.long(),
    )


def split_zeroshot(
    dataset: ZeroShotDataset, train_fraction: float = 0.6, seed: int = 0
) -> tuple[ZeroShotDataset, ZeroShotDataset]:
    """Split images into train and test halves, sharing the class prompts."""
    generator = torch.Generator().manual_seed(seed)
    num = dataset.image_features.shape[0]
    order = torch.randperm(num, generator=generator)
    cut = int(num * train_fraction)
    train_idx, test_idx = order[:cut], order[cut:]

    def subset(idx: torch.Tensor) -> ZeroShotDataset:
        return ZeroShotDataset(
            image_features=dataset.image_features[idx],
            labels=dataset.labels[idx],
            class_token_ids=dataset.class_token_ids,
            class_attention_mask=dataset.class_attention_mask,
            num_classes=dataset.num_classes,
        )

    return subset(train_idx), subset(test_idx)
