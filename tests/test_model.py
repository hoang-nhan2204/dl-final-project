import torch
from torch.nn import functional as F

from captcha_ocr.decoding import predict
from captcha_ocr.model import CaptchaModel, column_sequence
from captcha_ocr.runtime import load_checkpoint, save_checkpoint


def test_column_order_values():
    features = torch.arange(2 * 3 * 4).reshape(1, 2, 3, 4).float()
    sequence = column_sequence(features)
    assert sequence.shape == (1, 4, 2)
    for column in range(4):
        assert torch.equal(sequence[0, column], features[0, :, :, column].mean(dim=1))


def test_shapes_attention_and_backward(small_config):
    model = CaptchaModel(**small_config["model"])
    images = torch.rand(2, 3, 24, 32)
    targets = torch.randint(0, 62, (2, 10))
    logits, attention = model(images, targets)
    assert logits.shape == (2, 10, 62)
    assert attention.shape == (2, 10, 8)
    torch.testing.assert_close(attention.sum(-1), torch.ones(2, 10))
    assert torch.all(attention >= 0)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.encoder.cnn[0].body[0].weight.grad.abs().sum() > 0


def test_teacher_forcing_is_causal(small_config):
    model = CaptchaModel(**small_config["model"]).eval()
    images = torch.rand(2, 3, 24, 32)
    targets = torch.randint(0, 62, (2, 10))
    changed = targets.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 62
    with torch.inference_mode():
        left, _ = model(images, targets)
        right, _ = model(images, changed)
    torch.testing.assert_close(left[:, :6], right[:, :6])


def test_greedy_feedback_encodes_once(small_config):
    model = CaptchaModel(**small_config["model"]).eval()
    images = torch.rand(2, 3, 24, 32)
    calls, tokens = [], []
    handle = model.encoder.register_forward_hook(lambda *args: calls.append(1))
    embedding_handle = model.embedding.register_forward_pre_hook(
        lambda module, args: tokens.append(args[0].clone())
    )
    with torch.inference_mode():
        predicted, _ = model.generate(images)
    handle.remove()
    embedding_handle.remove()
    assert len(calls) == 1
    assert len(tokens) == 10
    assert torch.all(tokens[0] == 62)
    for step in range(1, 10):
        assert torch.equal(tokens[step], predicted[:, step - 1])


def test_checkpoint_roundtrip(small_config, tmp_path):
    model = CaptchaModel(**small_config["model"]).eval()
    images = torch.rand(2, 3, 24, 32)
    targets = torch.randint(0, 62, (2, 10))
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, small_config, 1, 4.0, "validation")
    restored, metadata = load_checkpoint(path, torch.device("cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(model(images, targets)[0], restored(images, targets)[0])
    assert predict(model, images) == predict(restored, images)
    assert metadata["selection_loss"] == 4.0
