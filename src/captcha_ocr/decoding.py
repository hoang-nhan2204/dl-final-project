"""Inference deliberately accepts only images, never ground-truth tokens."""

import torch

from .model import CaptchaModel
from .tokens import decode


@torch.inference_mode()
def predict(model: CaptchaModel, images: torch.Tensor) -> list[str]:
    model.eval()
    ids, _ = model.generate(images)
    return [decode(row) for row in ids.cpu()]
