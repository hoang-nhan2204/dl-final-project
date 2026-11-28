"""Export loss and autoregressive OCR curves from a completed run."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_history(run_dir: Path) -> None:
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, [float(row["train_loss"]) for row in rows], label="Train (teacher forced)")
    ax.plot(epochs, [float(row["selection_loss"]) for row in rows], label="Selection (eval mode)")
    ax.set(xlabel="Epoch", ylabel="Cross entropy per character", title="Loss curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss_curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for key in ("exact_match", "character_accuracy", "CER"):
        ax.plot(epochs, [float(row[key]) for row in rows], label=key)
    ax.set(xlabel="Epoch", ylabel="Score", title="Autoregressive selection metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "ocr_curves.png", dpi=160)
    plt.close(fig)
