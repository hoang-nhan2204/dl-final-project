import io
import zipfile

import pytest
import torch
from PIL import Image

from captcha_ocr.data import prepare_manifest, read_manifest


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def tiny_data(tmp_path):
    source = tmp_path / "images.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for index in range(20):
            image = Image.new("RGB", (32, 24), (index * 11, 100, 200))
            stream = io.BytesIO()
            image.save(stream, "PNG")
            archive.writestr(f"{index:010d}.png", stream.getvalue())
    manifest = tmp_path / "manifest.csv"
    prepare_manifest(source, manifest)
    return source, manifest, read_manifest(manifest)


@pytest.fixture
def small_config(tiny_data, tmp_path):
    source, manifest, _ = tiny_data
    return {
        "data": {"source": str(source), "manifest": str(manifest)},
        "image": {"mode": "RGB", "height": 24, "width": 32},
        "model": {"channels": [4, 8], "in_channels": 3, "memory_dim": 8,
                  "hidden_dim": 12, "embedding_dim": 4, "dropout": 0.0},
        "training": {"seed": 42, "epochs": 1, "batch_size": 3, "learning_rate": 0.001,
                     "grad_clip": 5.0, "early_stopping_patience": 0, "workers": 0,
                     "threads": 1},
        "run_root": str(tmp_path / "runs"),
    }
