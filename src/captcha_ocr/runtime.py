"""Small shared helpers for configuration, reproducibility and portable checkpoints."""

import json
import random
from pathlib import Path

import numpy as np
import torch

from .ablations import VARIANTS, build_model
from .model import CaptchaModel
from .tokens import ALPHABET, LABEL_LENGTH


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != {"data", "image", "model", "training", "run_root"}:
        raise ValueError("Expected data, image, model, training and run_root in config")
    for key in ("source", "manifest"):
        config["data"][key] = str((path.resolve().parent / config["data"][key]).resolve())
    config["run_root"] = str((path.resolve().parent / config["run_root"]).resolve())
    image, model, train = config["image"], config["model"], config["training"]
    if model.get("variant", "full") not in VARIANTS:
        raise ValueError(f"Unknown model variant: {model['variant']}")
    if image["mode"] not in {"RGB", "L"} or min(image["height"], image["width"]) < 16:
        raise ValueError("Expected RGB/L images with height and width >=16")
    if model["in_channels"] != (3 if image["mode"] == "RGB" else 1):
        raise ValueError("Model channels do not match preprocessing")
    if not model["channels"] or min(model["channels"]) <= 0:
        raise ValueError("CNN channel list must contain positive sizes")
    if min(model[key] for key in ("memory_dim", "hidden_dim", "embedding_dim")) <= 0:
        raise ValueError("Model dimensions must be positive")
    if not 0 <= model["dropout"] < 1:
        raise ValueError("Dropout must be in [0,1)")
    if min(train["epochs"], train["batch_size"], train["threads"]) <= 0:
        raise ValueError("Epochs, batch size and threads must be positive")
    if train["learning_rate"] <= 0 or train["grad_clip"] <= 0 or train["workers"] < 0:
        raise ValueError("Invalid learning rate, gradient clip or worker count")
    if train["early_stopping_patience"] < 0:
        raise ValueError("Early stopping patience must be nonnegative (0 disables it)")
    return config


def seed_everything(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)


def get_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_checkpoint(path: Path, model: CaptchaModel, config: dict,
                    epoch: int, selection_loss: float, scope: str) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model_state": model.state_dict(), "config": config, "epoch": epoch,
        "selection_loss": selection_loss, "selection_scope": scope,
        "alphabet": ALPHABET, "label_length": LABEL_LENGTH,
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[CaptchaModel, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["alphabet"] != ALPHABET or checkpoint["label_length"] != LABEL_LENGTH:
        raise ValueError("Checkpoint token contract does not match this implementation")
    model = build_model(checkpoint["config"]["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
