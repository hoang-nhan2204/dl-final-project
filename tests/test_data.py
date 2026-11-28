import csv
import hashlib
import zipfile

import pytest
import torch

from captcha_ocr.data import CaptchaDataset, FIELDS, make_loader, prepare_manifest, read_manifest
from captcha_ocr.tokens import SOS_ID, decode, decoder_inputs, encode


def test_tokens_and_teacher_forcing():
    label = "004rVO6G09"
    target = encode(label)
    assert decode(target) == label
    inputs = decoder_inputs(target.unsqueeze(0))
    assert inputs[0, 0] == SOS_ID
    assert torch.equal(inputs[0, 1:], target[:-1])
    assert target.max() < SOS_ID


@pytest.mark.parametrize("label", ["short", "012345678!", "012345678é"])
def test_invalid_labels(label):
    with pytest.raises(ValueError):
        encode(label)


def test_split_is_frozen_and_source_unchanged(tiny_data, tmp_path):
    source, manifest, rows = tiny_data
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    other = tmp_path / "other.csv"
    assert prepare_manifest(source, other) == {"train": 14, "val": 3, "test": 3}
    assert manifest.read_bytes() == other.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_manifest(source, manifest)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert len({row["sha256"] for row in rows}) == 20
    assert all(len(row["label"]) == 10 for row in rows)


@pytest.mark.parametrize("key", ["image_id", "image_path", "sha256"])
def test_split_leakage_rejected(tiny_data, tmp_path, key):
    _, _, rows = tiny_data
    rows[1][key] = rows[0][key]
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(path)


def test_zip_directory_parity_and_multiworker(tiny_data, tmp_path):
    source, _, rows = tiny_data
    directory = tmp_path / "raw"
    directory.mkdir()
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            (directory / name).write_bytes(archive.read(name))
    settings = {"mode": "RGB", "height": 24, "width": 32}
    zipped = CaptchaDataset(source, rows, settings)
    files = CaptchaDataset(directory, rows, settings)
    assert torch.equal(zipped[0][0], files[0][0])
    assert zipped[0][0].shape == (3, 24, 32)
    assert -1 <= zipped[0][0].min() <= zipped[0][0].max() <= 1
    # Open the archive in the parent before forking workers to exercise handle isolation.
    batches = list(make_loader(zipped, 7, False, 42, workers=2))
    assert sum(len(batch[2]) for batch in batches) == len(rows)
    (directory / rows[0]["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        files[0]


def test_duplicate_content_rejected(tiny_data, tmp_path):
    source, _, _ = tiny_data
    duplicate = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(duplicate, "w") as archive:
        data = original.read(original.namelist()[0])
        for index in range(7):
            archive.writestr(f"{index:010d}.png", data)
    with pytest.raises(ValueError, match="Duplicate image content"):
        prepare_manifest(duplicate, tmp_path / "dup.csv")


def test_corrupt_image_does_not_create_manifest(tmp_path):
    source = tmp_path / "broken.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for index in range(7):
            archive.writestr(f"{index:010d}.jpg", b"not an image" + bytes([index]))
    output = tmp_path / "manifest.csv"
    with pytest.raises(ValueError, match="Unreadable image"):
        prepare_manifest(source, output)
    assert not output.exists()
