import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from captcha_ocr.ablations import VARIANTS, MeanContext, build_model
from captcha_ocr.decoding import predict
from captcha_ocr.model import AdditiveAttention, CaptchaModel
from captcha_ocr.runtime import load_checkpoint, save_checkpoint
from captcha_ocr.train import fit


def settings_for(config, variant):
    return {**config["model"], "variant": variant}


def test_full_factory_is_original_model(small_config):
    torch.manual_seed(42)
    original = CaptchaModel(**small_config["model"]).eval()
    torch.manual_seed(42)
    full = build_model(settings_for(small_config, "full")).eval()
    assert type(full) is CaptchaModel
    images, targets = torch.rand(2, 3, 24, 32), torch.randint(0, 62, (2, 10))
    with torch.inference_mode():
        torch.testing.assert_close(original(images, targets)[0], full(images, targets)[0],
                                   rtol=0, atol=0)


@pytest.mark.parametrize("variant", VARIANTS[1:])
def test_shared_initialization_shapes_gradients_and_roundtrip(small_config, tmp_path, variant):
    torch.manual_seed(42)
    original = CaptchaModel(**small_config["model"])
    rng_after_original = torch.random.get_rng_state()
    torch.manual_seed(42)
    model = build_model(settings_for(small_config, variant))
    assert torch.equal(torch.random.get_rng_state(), rng_after_original)
    for name, value in original.state_dict().items():
        if variant == "cnn_only" and name.startswith("output."):
            continue  # Direct per-position classifier replaces the full decoder output head.
        if name in model.state_dict() and value.shape == model.state_dict()[name].shape:
            assert torch.equal(value, model.state_dict()[name]), name
    images, targets = torch.rand(2, 3, 24, 32), torch.randint(0, 62, (2, 10))
    logits, attention = model(images, targets)
    assert logits.shape == (2, 10, 62)
    assert attention.shape == ((2, 0, 8) if variant == "cnn_only" else (2, 10, 8))
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    config = copy.deepcopy(small_config)
    config["model"]["variant"] = variant
    path = tmp_path / f"{variant}.pt"
    save_checkpoint(path, model, config, 1, float(loss.detach()), "validation")
    restored, _ = load_checkpoint(path, torch.device("cpu"))
    assert predict(model, images) == predict(restored, images)


def test_no_attention_is_uniform_and_order_invariant(small_config):
    model = build_model(settings_for(small_config, "no_attention")).eval()
    assert isinstance(model.attention, MeanContext)
    assert not any(isinstance(m, AdditiveAttention) for m in model.modules())
    memory = torch.rand(2, 8, small_config["model"]["memory_dim"])
    inputs = torch.randint(0, 62, (2, 10))
    with torch.inference_mode():
        left, weights = model._decode(memory, inputs)
        right, _ = model._decode(memory.flip(1), inputs)
    torch.testing.assert_close(left, right)
    torch.testing.assert_close(weights, torch.full((2, 10, 8), 1 / 8))


@pytest.mark.parametrize("variant", ["no_previous_token", "cnn_only"])
def test_target_values_cannot_leak_into_removed_token_path(small_config, variant):
    model = build_model(settings_for(small_config, variant)).eval()
    assert not any(isinstance(m, nn.Embedding) for m in model.modules())
    images = torch.rand(2, 3, 24, 32)
    targets = torch.randint(0, 62, (2, 10))
    with torch.inference_mode():
        left, _ = model(images, targets)
        right, _ = model(images, (targets + 17) % 62)
        ids, _ = model.generate(images)
    torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.equal(ids, left.argmax(-1))


def test_no_lstm_has_no_recurrent_state(small_config):
    model = build_model(settings_for(small_config, "no_lstm")).eval()
    assert not any(isinstance(m, (nn.LSTM, nn.LSTMCell)) for m in model.modules())
    images, targets = torch.rand(2, 3, 24, 32), torch.randint(0, 62, (2, 10))
    altered = targets.clone()
    altered[:, 0] = (altered[:, 0] + 1) % 62
    with torch.inference_mode():
        left, _ = model(images, targets)
        right, _ = model(images, altered)
    # Changing y_1 affects the immediate next query, but cannot propagate in hidden state.
    assert not torch.allclose(left[:, 1], right[:, 1])
    torch.testing.assert_close(left[:, 2:], right[:, 2:], rtol=0, atol=0)


def test_cnn_only_is_fixed_pooling_classifier(small_config):
    model = build_model(settings_for(small_config, "cnn_only")).eval()
    assert not any(isinstance(m, (nn.LSTM, nn.LSTMCell, AdditiveAttention, nn.Embedding))
                   for m in model.modules())
    memory = torch.rand(2, 13, small_config["model"]["memory_dim"])
    with torch.inference_mode():
        logits, attention = model._decode(memory, None)
        pooled = F.adaptive_avg_pool1d(memory.transpose(1, 2), 10).transpose(1, 2)
        torch.testing.assert_close(logits, model.output(pooled))
    assert attention.shape == (2, 0, 13)


@pytest.mark.parametrize("variant", VARIANTS[1:])
def test_training_evaluation_smoke(small_config, tmp_path, variant):
    config = copy.deepcopy(small_config)
    config["model"]["variant"] = variant
    scores = fit(config, tmp_path / variant, "cpu", train_limit=4, val_limit=3)
    assert scores["scope"] == "validation" and scores["samples"] == 3
    assert 0 <= scores["exact_match"] <= 1
