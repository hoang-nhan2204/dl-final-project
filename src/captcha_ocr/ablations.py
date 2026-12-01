"""Explicit ablation replacements; the original CaptchaModel remains unchanged."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import CaptchaModel
from .tokens import ALPHABET, LABEL_LENGTH, SOS_ID

VARIANTS = ("full", "no_attention", "no_previous_token", "no_lstm", "cnn_only")


class MeanContext(nn.Module):
    """Fixed uniform aggregation, with no learned attention parameters or query dependence."""

    def __init__(self) -> None:
        super().__init__()
        self.key = nn.Identity()

    def forward(self, memory: torch.Tensor, keys: torch.Tensor,
                hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = memory.new_full(memory.shape[:2], 1 / memory.size(1))
        return memory.mean(dim=1), weights


class ConstantToken(nn.Module):
    """A learned start vector; token VALUES never enter the computation."""

    def __init__(self, start_vector: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(start_vector.detach().clone())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.weight.unsqueeze(0).expand(tokens.size(0), -1)


class AblationModel(CaptchaModel):
    def __init__(self, variant: str, **settings) -> None:
        if variant not in VARIANTS[1:]:
            raise ValueError(f"Unknown ablation: {variant}")
        # Construct the full model first: surviving parameters have exactly the baseline init.
        super().__init__(**settings)
        self.variant = variant
        if variant == "no_attention":
            self.attention = MeanContext()
        elif variant == "no_previous_token":
            self.embedding = ConstantToken(self.embedding.weight[SOS_ID])
        elif variant == "no_lstm":
            del self.cell, self.initial_c
            # New replacement layers must not shift the RNG stream for subsequent training.
            with torch.random.fork_rng(devices=[]):
                self.position = nn.Embedding(LABEL_LENGTH, settings["hidden_dim"])
                self.token_query = nn.Linear(settings["embedding_dim"], settings["hidden_dim"],
                                             bias=False)
        else:
            del self.cell, self.initial_h, self.initial_c, self.attention, self.embedding
            with torch.random.fork_rng(devices=[]):
                self.output = nn.Sequential(
                    nn.Dropout(settings["dropout"]),
                    nn.Linear(settings["memory_dim"], len(ALPHABET)),
                )

    def _decode(self, memory, inputs):
        if self.variant in {"no_attention", "no_previous_token"}:
            return super()._decode(memory, inputs)
        if self.variant == "cnn_only":
            # Fixed horizontal bins, not learned alignment or a recurrent decoder.
            pooled = F.adaptive_avg_pool1d(memory.transpose(1, 2), LABEL_LENGTH).transpose(1, 2)
            return self.output(pooled), memory.new_empty((memory.size(0), 0, memory.size(1)))
        return self._nonrecurrent_decode(memory, inputs)

    def _nonrecurrent_decode(self, memory, inputs):
        summary = self.initial_h(memory.mean(dim=1))
        keys = self.attention.key(memory)
        positions = self.position(torch.arange(LABEL_LENGTH, device=memory.device))
        token = torch.full((memory.size(0),), SOS_ID, device=memory.device, dtype=torch.long)
        logits, attentions = [], []
        for step in range(LABEL_LENGTH):
            if inputs is not None:
                token = inputs[:, step]
            query = torch.tanh(summary + positions[step] + self.token_query(self.embedding(token)))
            context, weights = self.attention(memory, keys, query)
            scores = self.output(torch.cat((query, context), dim=-1))
            logits.append(scores)
            attentions.append(weights)
            token = scores.argmax(dim=-1)
        return torch.stack(logits, dim=1), torch.stack(attentions, dim=1)


def build_model(settings: dict) -> CaptchaModel:
    """Build the original model by default, or an explicitly configured ablation."""
    settings = dict(settings)
    variant = settings.pop("variant", "full")
    if variant == "full":
        return CaptchaModel(**settings)
    return AblationModel(variant, **settings)
