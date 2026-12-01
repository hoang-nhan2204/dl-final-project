"""Validate completed experiment artifacts and render a read-only ablation comparison."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .ablations import VARIANTS
from .runtime import write_json

NAMES = {
    "full": "Full model",
    "no_attention": "No Attention",
    "no_previous_token": "No Previous Token",
    "no_lstm": "No LSTM",
    "cnn_only": "CNN-only",
}


def _read_run(path: Path) -> dict:
    result = {
        name: json.loads((path / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("config", "environment", "metrics")
    }
    with (path / "history.csv").open(newline="", encoding="utf-8") as handle:
        result["history"] = list(csv.DictReader(handle))
    scores, config = result["metrics"], result["config"]
    history = result["history"]
    best = min(history, key=lambda row: float(row["selection_loss"]))
    if (scores["scope"] != "validation" or scores["samples"] != 1500
            or len(config["selection"]["train_ids"]) != 7000
            or int(best["epoch"]) != scores["best_epoch"]
            or len(history) != scores["epochs_completed"]
            or abs(float(best["selection_loss"]) - scores["loss"]) > 1e-9
            or not (path / "best.pt").is_file()):
        raise ValueError(f"Not a completed full validation run with the expected checkpoint: {path}")
    return result


def collect_results(baseline: Path, experiments: list[Path]) -> dict:
    reference = _read_run(baseline)
    base_config, base_env = reference["config"], reference["environment"]
    runs = {"full": (baseline, reference)}
    for path in experiments:
        run = _read_run(path)
        config, env = run["config"], run["environment"]
        variant = config["model"].get("variant", "full")
        if variant not in VARIANTS[1:] or variant in runs:
            raise ValueError(f"Unexpected or duplicate variant: {variant}")
        if any(config[key] != base_config[key] for key in ("data", "image", "training", "selection")):
            raise ValueError(f"Data, selection IDs or training protocol differs: {path}")
        shared_model = {key: value for key, value in config["model"].items() if key != "variant"}
        if shared_model != base_config["model"]:
            raise ValueError(f"Shared model settings differ: {path}")
        for key in ("manifest_sha256", "python", "torch", "numpy", "pillow", "device"):
            if env[key] != base_env[key]:
                raise ValueError(f"Environment/data differs for {key}: {path}")
        runs[variant] = (path, run)
    if set(runs) != set(VARIANTS):
        raise ValueError("Need exactly all four ablations plus the full baseline")
    rows = []
    for variant in VARIANTS:
        path, run = runs[variant]
        score = run["metrics"]
        rows.append({
            "variant": variant,
            "name": NAMES[variant],
            "run": str(path),
            "parameters": run["environment"]["parameters"],
            **{key: score[key] for key in (
                "best_epoch", "epochs_completed", "loss", "exact_match",
                "character_accuracy", "CER",
            )},
            "delta_exact_pp": 100 * (score["exact_match"]
                                     - reference["metrics"]["exact_match"]),
        })
    return {
        "scope": "validation",
        "samples": 1500,
        "test_used": False,
        "protocol": base_config["training"],
        "preprocessing": base_config["image"],
        "manifest_sha256": base_env["manifest_sha256"],
        "results": rows,
        "caveats": [
            "One seed: differences are descriptive, not statistical significance.",
            "Replacement heads differ in capacity; CNN-only assumes fixed spatial bins.",
            "Runs executed concurrently: wall time is not a fair speed comparison.",
        ],
    }


def _comparison_figures(study: dict) -> list[Figure]:
    rows = study["results"]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    values = [[r["name"], f"{r['parameters']:,}", f"{r['loss']:.5f}",
               f"{r['exact_match']:.2%}", f"{r['character_accuracy']:.2%}",
               f"{r['CER']:.4f}", str(r["best_epoch"])] for r in rows]
    table = ax.table(cellText=values, colLabels=["Model", "Params", "Val CE", "Exact",
                                               "Char acc", "CER", "Best epoch"],
                     colWidths=[0.24, 0.13, 0.13, 0.13, 0.13, 0.12, 0.12], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    ax.set_title("Ablation study — 1.500 validation images, seed 42, select minimum CE", pad=14)
    fig.tight_layout()

    chart, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(rows))
    labels = ["Full", "No\nAttention", "No Previous\nToken", "No\nLSTM", "CNN-only"]
    axes[0].bar(x - 0.18, [100 * r["exact_match"] for r in rows], 0.36, label="Exact-match")
    axes[0].bar(x + 0.18, [100 * r["character_accuracy"] for r in rows], 0.36, label="Char accuracy")
    axes[0].set(ylim=(0, 105), ylabel="Accuracy (%)", title="Higher is better")
    axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2)
    bars = axes[1].bar(x, [100 * r["CER"] for r in rows], color="#dc7b58")
    axes[1].bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axes[1].set(ylabel="CER (%)", title="Edit error: lower is better")
    axes[1].margins(y=0.18)
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel("Model variant")
    chart.tight_layout()
    return [fig, chart]


def show_ablation_study(path: Path) -> None:
    """Notebook entry: only read a completed comparison JSON and display its figures."""
    study = json.loads(path.read_text(encoding="utf-8"))
    _comparison_figures(study)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare completed ablation run artifacts")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = collect_results(args.baseline, args.experiments)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "comparison.json", study)
    with (args.output / "comparison.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(study["results"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(study["results"])
    for path in args.experiments:
        variant = json.loads((path / "config.json").read_text(encoding="utf-8"))["model"]["variant"]
        dest = args.output / variant
        dest.mkdir()
        for name in ("metrics.json", "history.csv"):
            # Normalize only the curated copy; original run artifacts stay untouched.
            (dest / name).write_text((path / name).read_text(encoding="utf-8"), encoding="utf-8")
    for figure, name in zip(_comparison_figures(study), ("table.png", "comparison.png")):
        figure.savefig(args.output / name, dpi=160)
        plt.close(figure)
    print(json.dumps(study["results"], indent=2))


if __name__ == "__main__":
    main()
