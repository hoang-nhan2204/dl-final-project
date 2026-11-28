import copy
import csv
import json
import subprocess
import sys

import pytest
import torch

from captcha_ocr.data import CaptchaDataset, make_loader
from captcha_ocr.evaluate import evaluate
from captcha_ocr.model import CaptchaModel
from captcha_ocr.runtime import load_checkpoint, load_config
from captcha_ocr.train import fit


def test_smoke_fit_cli_and_refuse_overwrite(small_config, tiny_data, tmp_path):
    source, manifest, _ = tiny_data
    run = tmp_path / "smoke"
    scores = fit(copy.deepcopy(small_config), run, "cpu", train_limit=4, val_limit=3)
    assert scores["scope"] == "validation"
    assert (run / "best.pt").is_file()
    assert (run / "loss_curves.png").stat().st_size > 0
    assert (run / "ocr_curves.png").stat().st_size > 0
    epochs = [json.loads(line) for line in (run / "metrics_by_epoch.jsonl").read_text().splitlines()]
    assert len(epochs) == 1
    assert epochs[0]["loss"] == scores["loss"]
    assert json.loads((run / "metrics.json").read_text())["samples"] == 3
    history = list(csv.DictReader((run / "history.csv").open()))
    checkpoint = load_checkpoint(run / "best.pt", torch.device("cpu"))[1]
    assert checkpoint["selection_loss"] == min(float(row["selection_loss"]) for row in history)
    with pytest.raises(FileExistsError):
        fit(copy.deepcopy(small_config), run, "cpu", train_limit=4, val_limit=3)
    output = tmp_path / "evaluation"
    subprocess.run([
        sys.executable, "-m", "captcha_ocr.evaluate", "--checkpoint", str(run / "best.pt"),
        "--output", str(output), "--split", "val", "--manifest", str(manifest),
        "--source", str(source), "--device", "cpu",
    ], check=True, capture_output=True)
    assert json.loads((output / "metrics.json").read_text())["samples"] == 3


def test_diagnostic_only_uses_train(small_config, tmp_path):
    run = tmp_path / "diagnostic"
    scores = fit(copy.deepcopy(small_config), run, "cpu", overfit=2)
    assert scores["scope"] == "train_diagnostic"
    config = json.loads((run / "config.json").read_text())
    assert len(config["selection"]["train_ids"]) == 2
    assert config["selection"]["validation_ids"] == []
    result = subprocess.run([
        sys.executable, "-m", "captcha_ocr.evaluate", "--checkpoint", str(run / "best.pt"),
        "--output", str(tmp_path / "bad-eval"), "--split", "test",
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Diagnostic checkpoints" in result.stderr


def test_weighted_evaluation_loss(small_config, tiny_data):
    source, _, rows = tiny_data
    model = CaptchaModel(**small_config["model"]).eval()
    dataset = CaptchaDataset(source, rows[:5], small_config["image"])
    first, _ = evaluate(model, make_loader(dataset, 2, False, 42), torch.device("cpu"))
    second, _ = evaluate(model, make_loader(dataset, 5, False, 42), torch.device("cpu"))
    assert first["loss"] == pytest.approx(second["loss"], abs=1e-6)


def test_config_paths_independent_of_cwd(small_config, tmp_path, monkeypatch):
    config = copy.deepcopy(small_config)
    config["data"] = {"source": "images.zip", "manifest": "manifest.csv"}
    config["run_root"] = "runs"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path.parent)
    assert load_config(path)["data"] == small_config["data"]
    assert load_config(path)["run_root"] == str(tmp_path / "runs")


def test_checkpoint_uses_loss_instead_of_exact_match(small_config, tmp_path, monkeypatch):
    import captcha_ocr.train as training

    config = copy.deepcopy(small_config)
    config["training"]["epochs"] = 3
    evaluations = iter([(4.0, 1.0), (2.0, 0.0), (3.0, 0.5), (2.0, 0.0)])

    def controlled_evaluation(model, loader, device):
        loss, exact = next(evaluations)
        return {"loss": loss, "exact_match": exact, "character_accuracy": exact,
                "CER": 1 - exact, "teacher_forced_accuracy": exact}, [
            {"image_id": "example", "true_label": "0123456789",
             "predicted_label": "0123456789", "correct": True}
        ]

    monkeypatch.setattr(training, "evaluate", controlled_evaluation)
    run = tmp_path / "loss-selection"
    fit(config, run, "cpu", train_limit=2, val_limit=2)
    _, checkpoint = load_checkpoint(run / "best.pt", torch.device("cpu"))
    assert checkpoint["epoch"] == 2
    assert checkpoint["selection_loss"] == 2.0


def test_unlabeled_prediction_cli(small_config, tiny_data, tmp_path):
    import zipfile

    source, _, _ = tiny_data
    run = tmp_path / "predict-smoke"
    fit(copy.deepcopy(small_config), run, "cpu", overfit=2)
    image = tmp_path / "arbitrary-name-without-label.png"
    with zipfile.ZipFile(source) as archive:
        image.write_bytes(archive.read(archive.namelist()[0]))
    output = tmp_path / "unlabeled"
    subprocess.run([
        sys.executable, "-m", "captcha_ocr.evaluate", "--checkpoint", str(run / "best.pt"),
        "--images", str(image), "--output", str(output), "--device", "cpu",
    ], check=True, capture_output=True)
    rows = list(csv.DictReader((output / "predictions.csv").open()))
    assert len(rows[0]["predicted_label"]) == 10
    assert "true_label" not in rows[0]
