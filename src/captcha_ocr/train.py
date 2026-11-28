"""Standalone training; no test-set access, diagnostic overfit is explicitly labeled."""

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import __version__ as pillow_version
from torch.nn import functional as F

from .data import CaptchaDataset, make_loader, read_manifest
from .evaluate import evaluate, write_predictions
from .model import CaptchaModel
from .plotting import plot_history
from .runtime import get_device, load_checkpoint, load_config, save_checkpoint
from .runtime import seed_everything, write_json


def train_epoch(model, loader, optimizer, device, grad_clip: float) -> float:
    model.train()
    total_loss, total_tokens = 0.0, 0
    for images, targets, _ in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(images, targets)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item() * targets.numel()
        total_tokens += targets.numel()
    return total_loss / total_tokens


def fit(config: dict, run_dir: Path, device_name: str = "auto", overfit: int = 0,
        train_limit: int = 0, val_limit: int = 0) -> dict:
    settings = config["training"]
    seed_everything(settings["seed"], settings["threads"])
    device = get_device(device_name)
    all_rows = read_manifest(Path(config["data"]["manifest"]))
    train_rows = [row for row in all_rows if row["split"] == "train"]
    val_rows = [row for row in all_rows if row["split"] == "val"]
    if min(overfit, train_limit, val_limit) < 0:
        raise ValueError("Sample limits cannot be negative")
    if overfit:
        if overfit > len(train_rows) or train_limit or val_limit:
            raise ValueError("Overfit needs enough train samples and no other sample limits")
        train_rows = train_rows[:overfit]
        val_rows = train_rows
    else:
        train_rows = train_rows[:train_limit or None]
        val_rows = val_rows[:val_limit or None]
    if not train_rows or not val_rows:
        raise ValueError("Need nonempty training and selection datasets")
    scope = "train_diagnostic" if overfit else "validation"
    config["selection"] = {"scope": scope, "train_ids": [r["image_id"] for r in train_rows],
                           "validation_ids": [] if overfit else [r["image_id"] for r in val_rows]}
    datasets = [CaptchaDataset(Path(config["data"]["source"]), rows, config["image"])
                for rows in (train_rows, val_rows)]
    loaders = [make_loader(ds, settings["batch_size"], index == 0, settings["seed"],
                           settings["workers"]) for index, ds in enumerate(datasets)]
    # mkdir without exist_ok reserves a new run and prevents artifact overwrites.
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(str(run_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(run_dir / "train.log"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    try:
        return _fit(config, run_dir, device, scope, loaders, logger)
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def _fit(config, run_dir, device, scope, loaders, logger) -> dict:
    settings = config["training"]
    model = CaptchaModel(**config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    write_json(run_dir / "config.json", config)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    write_json(run_dir / "environment.json", {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "pillow": pillow_version, "device": str(device),
        "commit": commit.stdout.strip() or None,
        "working_tree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "manifest_sha256": hashlib.sha256(
            Path(config["data"]["manifest"]).read_bytes()
        ).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters()),
    })
    logger.info("scope=%s train=%d selection=%d parameters=%d device=%s", scope,
                len(loaders[0].dataset), len(loaders[1].dataset),
                sum(p.numel() for p in model.parameters()), device)
    best, stale = math.inf, 0
    started = time.monotonic()
    with ((run_dir / "history.csv").open("x", newline="", encoding="utf-8") as handle,
          (run_dir / "metrics_by_epoch.jsonl").open("x", encoding="utf-8") as metrics_file):
        writer = csv.DictWriter(handle, fieldnames=[
            "epoch", "train_loss", "selection_loss", "teacher_forced_accuracy",
            "exact_match", "character_accuracy", "CER", "learning_rate",
        ])
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            epoch_started = time.monotonic()
            train_loss = train_epoch(model, loaders[0], optimizer, device, settings["grad_clip"])
            scores, _ = evaluate(model, loaders[1], device)
            loss = scores["loss"]
            if not math.isfinite(loss):
                raise ValueError("Nonfinite selection loss")
            scheduler.step(loss)
            improved = loss < best
            if improved:
                best, stale = loss, 0
                save_checkpoint(run_dir / "best.pt", model, config, epoch, loss, scope)
            else:
                stale += 1
            writer.writerow({
                "epoch": epoch, "train_loss": train_loss, "selection_loss": loss,
                **{key: scores[key] for key in ("teacher_forced_accuracy", "exact_match",
                                               "character_accuracy", "CER")},
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            handle.flush()
            metrics_file.write(json.dumps({"epoch": epoch, "scope": scope, **scores},
                                          allow_nan=False) + "\n")
            metrics_file.flush()
            logger.info("epoch=%d train_loss=%.4f selection_loss=%.4f exact=%.3f "
                        "char=%.3f seconds=%.1f", epoch, train_loss, loss,
                        scores["exact_match"], scores["character_accuracy"],
                        time.monotonic() - epoch_started)
            if scope == "train_diagnostic" and scores["exact_match"] == 1.0:
                logger.info("Diagnostic reached perfect reconstruction; stopping limited run")
                break
            patience = settings["early_stopping_patience"]
            if patience and stale >= patience:
                logger.info("Early stopping on selection cross entropy")
                break
    model, checkpoint = load_checkpoint(run_dir / "best.pt", device)
    scores, predictions = evaluate(model, loaders[1], device)
    scores.update(scope=scope, best_epoch=checkpoint["epoch"], epochs_completed=epoch,
                  elapsed_seconds=time.monotonic() - started)
    write_json(run_dir / "metrics.json", scores)
    write_predictions(run_dir / "predictions.csv", predictions)
    plot_history(run_dir)
    logger.info("best_epoch=%d metrics=%s", checkpoint["epoch"], scores)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CAPTCHA OCR; test split is never loaded")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, help="New directory; generated if omitted")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="Override configured epoch budget")
    parser.add_argument("--overfit", type=int, default=0, help="Diagnostic on N TRAIN images only")
    parser.add_argument("--train-limit", type=int, default=0,
                        help="Limit train samples for smoke test")
    parser.add_argument("--val-limit", type=int, default=0, help="Limit validation for smoke test")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        config["training"]["epochs"] = args.epochs
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = args.run_dir or Path(config["run_root"]) / name
    fit(config, run_dir, args.device, args.overfit, args.train_limit, args.val_limit)
    print(f"Run saved to: {run_dir}")


if __name__ == "__main__":
    main()
