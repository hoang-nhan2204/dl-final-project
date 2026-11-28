"""Manifest preparation and read-only loading from ZIP or an image directory."""

import argparse
import csv
import hashlib
import io
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .tokens import encode

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIELDS = ["image_id", "image_path", "label", "split", "sha256"]


def read_bytes(source: Path, name: str, archive: zipfile.ZipFile | None = None) -> bytes:
    if archive is not None:
        return archive.read(name)
    path = (source / name).resolve()
    if not path.is_relative_to(source.resolve()):
        raise ValueError(f"Image path escapes source directory: {name}")
    return path.read_bytes()


def prepare_manifest(source: Path, output: Path, seed: int = 42) -> dict[str, int]:
    """Validate all images and freeze one 70/15/15 split; never overwrite a manifest."""
    source = source.resolve()
    if output.exists():
        raise FileExistsError(output)
    archive = zipfile.ZipFile(source) if source.is_file() else None
    try:
        names = archive.namelist() if archive else [
            path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()
        ]
        names = sorted(name for name in names if Path(name).suffix.lower() in EXTENSIONS)
        if len(names) < 7 or len(set(names)) != len(names):
            raise ValueError("Need at least 7 images with unique paths")
        rows, seen = [], set()
        for index, name in enumerate(names):
            label = Path(name).stem
            encode(label)
            raw = read_bytes(source, name, archive)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate image content: {name}")
            seen.add(digest)
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
            except Exception as error:
                raise ValueError(f"Unreadable image: {name}") from error
            rows.append(dict(zip(FIELDS, [f"{index:06d}", name, label, "", digest])))
    finally:
        if archive:
            archive.close()
    random.Random(seed).shuffle(rows)
    train_end = int(len(rows) * 0.7)
    val_end = train_end + int(len(rows) * 0.15)
    for index, row in enumerate(rows):
        row["split"] = "train" if index < train_end else "val" if index < val_end else "test"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Invalid manifest columns: {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest")
    for key in ("image_id", "image_path", "sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} across manifest/splits")
    for row in rows:
        encode(row["label"])
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {row['split']}")
        if len(row["sha256"]) != 64:
            raise ValueError("Invalid image checksum")
    return rows


def preprocess(raw: bytes, settings: dict) -> torch.Tensor:
    with Image.open(io.BytesIO(raw)) as image:
        mode = settings["mode"]
        if mode not in {"RGB", "L"}:
            raise ValueError("Image mode must be RGB or L")
        image = image.convert(mode).resize(
            (settings["width"], settings["height"]), Image.Resampling.BILINEAR
        )
        pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    # Same deterministic transform for train, validation and standalone prediction.
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).sub(0.5).div(0.5)


class CaptchaDataset(Dataset):
    def __init__(self, source: Path, rows: list[dict[str, str]], settings: dict):
        self.source, self.rows, self.settings = Path(source).resolve(), rows, settings
        self._archive = None
        self._pid = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_archive": None, "_pid": None}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        if self.source.is_file() and self._pid != os.getpid():
            if self._archive is not None:
                self._archive.close()
            self._archive = zipfile.ZipFile(self.source)
            self._pid = os.getpid()
        row = self.rows[index]
        raw = read_bytes(self.source, row["image_path"], self._archive)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed since split preparation: {row['image_path']}")
        return preprocess(raw, self.settings), encode(row["label"]), row["image_id"]


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int,
                workers: int = 0) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate images and create a frozen split")
    parser.add_argument("--source", type=Path, required=True, help="ZIP file or image directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(prepare_manifest(args.source, args.output, args.seed))


if __name__ == "__main__":
    main()
