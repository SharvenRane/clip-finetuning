import torch

from src.data import make_paired_dataset
from src.model import CLIPConfig, CLIPModel
from src.trainer import finetune


def test_contrastive_loss_decreases():
    torch.manual_seed(0)
    config = CLIPConfig(image_feature_dim=24, vocab_size=48, text_seq_len=6, projection_dim=16)
    model = CLIPModel(config)
    dataset = make_paired_dataset(
        num_samples=128,
        image_feature_dim=config.image_feature_dim,
        vocab_size=config.vocab_size,
        text_seq_len=config.text_seq_len,
        seed=1,
    )
    result = finetune(model, dataset, epochs=40, batch_size=16, learning_rate=1e-2, seed=2)

    first = sum(result.losses[:3]) / 3
    last = sum(result.losses[-3:]) / 3
    # The objective must genuinely fall over training.
    assert last < first
    # And it should make meaningful progress, not a rounding wobble.
    assert last < first - 0.2


def test_retrieval_accuracy_improves():
    torch.manual_seed(0)
    config = CLIPConfig(image_feature_dim=24, vocab_size=48, text_seq_len=6, projection_dim=16)
    model = CLIPModel(config)
    dataset = make_paired_dataset(
        num_samples=128,
        image_feature_dim=config.image_feature_dim,
        vocab_size=config.vocab_size,
        text_seq_len=config.text_seq_len,
        seed=3,
    )
    result = finetune(model, dataset, epochs=40, batch_size=16, learning_rate=1e-2, seed=4)
    assert result.accuracies[-1] > result.accuracies[0]
