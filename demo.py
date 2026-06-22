"""Small end to end demo: finetune the dual encoder, then run zero shot.

Run with:
    python demo.py
"""

import torch

from src.data import (
    make_separable_zeroshot_dataset,
    split_zeroshot,
    zeroshot_to_paired,
)
from src.model import CLIPConfig, CLIPModel
from src.trainer import finetune
from src.zeroshot import zero_shot_accuracy


def main() -> None:
    torch.manual_seed(0)
    config = CLIPConfig(image_feature_dim=24, vocab_size=48, text_seq_len=6, projection_dim=16)
    model = CLIPModel(config)

    num_classes = 5
    full = make_separable_zeroshot_dataset(
        num_classes=num_classes,
        samples_per_class=40,
        image_feature_dim=config.image_feature_dim,
        vocab_size=config.vocab_size,
        text_seq_len=config.text_seq_len,
        separation=6.0,
        seed=12,
    )
    train_set, test_set = split_zeroshot(full, train_fraction=0.6, seed=7)

    before = zero_shot_accuracy(model, test_set)
    result = finetune(model, zeroshot_to_paired(train_set), epochs=80, batch_size=20, learning_rate=1e-2)
    after = zero_shot_accuracy(model, test_set)

    print(f"first epoch loss     : {result.losses[0]:.4f}")
    print(f"last epoch loss      : {result.losses[-1]:.4f}")
    print(f"chance accuracy      : {1.0 / num_classes:.4f}")
    print(f"zero shot before     : {before:.4f}")
    print(f"zero shot after      : {after:.4f}")


if __name__ == "__main__":
    main()
