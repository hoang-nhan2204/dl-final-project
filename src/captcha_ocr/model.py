"""Small residual CNN and an input-fed LSTM decoder with additive attention."""

import torch
from torch import nn

from .tokens import ALPHABET, LABEL_LENGTH, SOS_ID, decoder_inputs


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(images) + self.skip(images))


def column_sequence(features: torch.Tensor) -> torch.Tensor:
    """B,C,H,W -> B,W,C: height-average each column without mixing width positions."""
    return features.mean(dim=2).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, channels: list[int], in_channels: int, memory_dim: int):
        super().__init__()
        blocks = []
        for index, width in enumerate(channels):
            blocks.append(ResidualBlock(in_channels, width, (2, 2) if index < 2 else (2, 1)))
            in_channels = width
        self.cnn = nn.Sequential(*blocks)
        self.projection = nn.Linear(channels[-1] + 1, memory_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        sequence = column_sequence(self.cnn(images))
        # Give content-based attention explicit left-to-right position information.
        x = torch.linspace(-1, 1, sequence.size(1), device=images.device, dtype=sequence.dtype)
        positions = x.view(1, -1, 1).expand(sequence.size(0), -1, -1)
        return torch.tanh(self.projection(torch.cat((sequence, positions), dim=-1)))


class AdditiveAttention(nn.Module):
    def __init__(self, memory_dim: int, hidden_dim: int):
        super().__init__()
        self.key = nn.Linear(memory_dim, hidden_dim, bias=False)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, memory: torch.Tensor, keys: torch.Tensor,
                hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energy = self.score(torch.tanh(keys + self.query(hidden).unsqueeze(1))).squeeze(-1)
        weights = energy.softmax(dim=1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class CaptchaModel(nn.Module):
    def __init__(self, channels: list[int], in_channels: int, memory_dim: int,
                 hidden_dim: int, embedding_dim: int, dropout: float):
        super().__init__()
        self.encoder = Encoder(channels, in_channels, memory_dim)
        self.attention = AdditiveAttention(memory_dim, hidden_dim)
        self.embedding = nn.Embedding(len(ALPHABET) + 1, embedding_dim)
        self.initial_h = nn.Linear(memory_dim, hidden_dim)
        self.initial_c = nn.Linear(memory_dim, hidden_dim)
        self.cell = nn.LSTMCell(embedding_dim + memory_dim, hidden_dim)
        self.output = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_dim + memory_dim, len(ALPHABET))
        )

    def _decode(self, memory: torch.Tensor, inputs: torch.Tensor | None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        summary = memory.mean(dim=1)
        hidden, cell = torch.tanh(self.initial_h(summary)), torch.tanh(self.initial_c(summary))
        keys = self.attention.key(memory)
        token = torch.full((memory.size(0),), SOS_ID, device=memory.device, dtype=torch.long)
        logits, attentions = [], []
        for step in range(LABEL_LENGTH):
            context, weights = self.attention(memory, keys, hidden)
            if inputs is not None:
                token = inputs[:, step]
            hidden, cell = self.cell(torch.cat((self.embedding(token), context), dim=-1),
                                     (hidden, cell))
            scores = self.output(torch.cat((hidden, context), dim=-1))
            logits.append(scores)
            attentions.append(weights)
            token = scores.argmax(dim=-1)
        return torch.stack(logits, dim=1), torch.stack(attentions, dim=1)

    def forward(self, images: torch.Tensor, targets: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._decode(self.encoder(images), decoder_inputs(targets))

    def generate(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, attention = self._decode(self.encoder(images), None)
        return logits.argmax(dim=-1), attention
