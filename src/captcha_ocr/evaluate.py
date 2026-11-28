"""Teacher-forced loss and autoregressive OCR evaluation, plus standalone prediction CLI."""

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import CaptchaDataset, make_loader, preprocess, read_manifest
from .decoding import predict
from .metrics import ocr_metrics
from .model import CaptchaModel
from .runtime import get_device, load_checkpoint, write_json
from .tokens import decode


@torch.inference_mode()
def evaluate(model: CaptchaModel, loader: DataLoader, device: torch.device
             ) -> tuple[dict, list[dict]]:
    model.eval()
    total_loss, tokens, tf_correct = 0.0, 0, 0
    truth, predictions, rows = [], [], []
    for images, targets, ids in loader:
        images, targets = images.to(device), targets.to(device)
        logits, _ = model(images, targets)
        total_loss += F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="sum"
        ).item()
        tokens += targets.numel()
        tf_correct += (logits.argmax(-1) == targets).sum().item()
        labels = [decode(row) for row in targets.cpu()]
        predicted = predict(model, images)
        truth.extend(labels)
        predictions.extend(predicted)
        rows.extend({"image_id": key, "true_label": label, "predicted_label": pred,
                     "correct": label == pred} for key, label, pred in zip(ids, labels, predicted))
    if not tokens:
        raise ValueError("Cannot evaluate an empty dataset")
    metrics = ocr_metrics(truth, predictions)
    metrics.update(loss=total_loss / tokens, teacher_forced_accuracy=tf_correct / tokens)
    return metrics, rows


def write_predictions(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint or predict unlabeled images"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory; refuses overwrite")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--source", type=Path, help="Override stored image ZIP/directory")
    parser.add_argument("--manifest", type=Path, help="Override stored manifest")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--images", type=Path, nargs="+", help="Predict images without any labels")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    torch.set_num_threads(config["training"]["threads"])
    if args.images:
        rows = []
        for path in args.images:
            image = preprocess(path.read_bytes(), config["image"]).unsqueeze(0).to(device)
            rows.append({"image_path": str(path), "predicted_label": predict(model, image)[0]})
        metrics = {"scope": "unlabeled_prediction", "samples": len(rows)}
    else:
        diagnostic = checkpoint["selection_scope"] == "train_diagnostic"
        if diagnostic and args.split != "train":
            parser.error("Diagnostic checkpoints are not for validation/test performance claims")
        manifest = args.manifest or Path(config["data"]["manifest"])
        rows = [row for row in read_manifest(manifest) if row["split"] == args.split]
        if diagnostic:
            selected = set(config["selection"]["train_ids"])
            rows = [row for row in rows if row["image_id"] in selected]
        dataset = CaptchaDataset(
            args.source or Path(config["data"]["source"]), rows, config["image"]
        )
        loader = make_loader(dataset, config["training"]["batch_size"], False, 42)
        metrics, rows = evaluate(model, loader, device)
        metrics["scope"] = "train_diagnostic" if diagnostic else args.split
    if "loss" in metrics and not torch.isfinite(torch.tensor(metrics["loss"])):
        raise ValueError("Nonfinite evaluation loss")
    metrics["checkpoint"] = str(args.checkpoint.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "metrics.json", metrics)
    write_predictions(args.output / "predictions.csv", rows)
    print(metrics)


if __name__ == "__main__":
    main()
