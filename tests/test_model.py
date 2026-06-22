import torch

from src.model import CLIPConfig, CLIPModel
from src.loss import clip_contrastive_loss, contrastive_accuracy


def build():
    config = CLIPConfig(image_feature_dim=16, vocab_size=32, text_seq_len=6, projection_dim=12)
    return CLIPModel(config), config


def test_embeddings_are_unit_norm():
    model, config = build()
    image_features = torch.randn(5, config.image_feature_dim)
    token_ids = torch.randint(0, config.vocab_size, (5, config.text_seq_len))
    out = model(image_features, token_ids)
    image_norms = out["image_embeds"].norm(dim=-1)
    text_norms = out["text_embeds"].norm(dim=-1)
    assert torch.allclose(image_norms, torch.ones(5), atol=1e-5)
    assert torch.allclose(text_norms, torch.ones(5), atol=1e-5)


def test_logits_are_symmetric_transpose():
    model, config = build()
    image_features = torch.randn(4, config.image_feature_dim)
    token_ids = torch.randint(0, config.vocab_size, (4, config.text_seq_len))
    out = model(image_features, token_ids)
    assert torch.allclose(out["logits_per_image"], out["logits_per_text"].t(), atol=1e-6)


def test_logit_scale_is_clamped():
    model, config = build()
    with torch.no_grad():
        model.logit_scale.fill_(1000.0)
    scale = model.clamped_logit_scale()
    assert scale.item() <= torch.tensor(config.max_logit_scale).exp().item() + 1e-3


def test_attention_mask_changes_pooling():
    model, config = build()
    token_ids = torch.randint(1, config.vocab_size, (1, config.text_seq_len))
    full_mask = torch.ones_like(token_ids)
    partial_mask = full_mask.clone()
    partial_mask[0, -2:] = 0
    full = model.encode_text(token_ids, full_mask)
    partial = model.encode_text(token_ids, partial_mask)
    assert not torch.allclose(full, partial)


def test_perfect_alignment_gives_zero_loss():
    # When logits put all mass on the diagonal, the loss approaches zero.
    logits = torch.eye(4) * 50.0
    loss = clip_contrastive_loss(logits, logits.t())
    assert loss.item() < 1e-3
    assert contrastive_accuracy(logits).item() == 1.0
