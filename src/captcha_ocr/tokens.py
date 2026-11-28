"""Fixed-length, case-sensitive token contract; SOS is input-only."""

import torch

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
LABEL_LENGTH = 10
SOS_ID = len(ALPHABET)


def encode(label: str) -> torch.Tensor:
    if len(label) != LABEL_LENGTH or any(char not in ALPHABET for char in label):
        raise ValueError(f"Expected {LABEL_LENGTH} alphanumeric characters: {label!r}")
    return torch.tensor([ALPHABET.index(char) for char in label], dtype=torch.long)


def decode(ids: torch.Tensor) -> str:
    values = ids.tolist()
    if len(values) != LABEL_LENGTH or any(not 0 <= value < SOS_ID for value in values):
        raise ValueError("Prediction violates the fixed-length character contract")
    return "".join(ALPHABET[value] for value in values)


def decoder_inputs(targets: torch.Tensor) -> torch.Tensor:
    sos = targets.new_full((targets.size(0), 1), SOS_ID)
    return torch.cat((sos, targets[:, :-1]), dim=1)
