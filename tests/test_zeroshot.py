import torch

from src.data import (
    make_separable_zeroshot_dataset,
    split_zeroshot,
    zeroshot_to_paired,
)
from src.model import CLIPConfig, CLIPModel
from src.trainer import finetune
from src.zeroshot import zero_shot_accuracy, zero_shot_predict


def test_zero_shot_beats_chance_after_finetuning():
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
    # Finetune on (image, class prompt) pairs from the train half, then run
    # zero shot recognition on the held out test half with the same prompts.
    train_set, test_set = split_zeroshot(full, train_fraction=0.6, seed=7)
    paired = zeroshot_to_paired(train_set)
    finetune(model, paired, epochs=80, batch_size=20, learning_rate=1e-2, seed=11)

    acc = zero_shot_accuracy(model, test_set)
    chance = 1.0 / num_classes
    # Must clearly beat random guessing on separable held out data.
    assert acc > chance + 0.2


def test_zero_shot_predictions_have_valid_shape_and_range():
    config = CLIPConfig(image_feature_dim=16, vocab_size=32, text_seq_len=6, projection_dim=12)
    model = CLIPModel(config)
    eval_set = make_separable_zeroshot_dataset(
        num_classes=4,
        samples_per_class=10,
        image_feature_dim=config.image_feature_dim,
        vocab_size=config.vocab_size,
        text_seq_len=config.text_seq_len,
        seed=5,
    )
    preds = zero_shot_predict(model, eval_set)
    assert preds.shape[0] == eval_set.image_features.shape[0]
    assert int(preds.min()) >= 0
    assert int(preds.max()) < eval_set.num_classes
