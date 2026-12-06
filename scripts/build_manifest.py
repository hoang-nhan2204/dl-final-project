from __future__ import annotations

import csv
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
RANDOM_SEED = 42


def collect_images() -> list[Path]:
    return sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_rows(image_paths: list[Path]) -> list[dict[str, str]]:
    rows = []

    for index, image_path in enumerate(image_paths):
        rows.append(
            {
                "image_id": f"{index:06d}",
                "filename": image_path.name,
                "image_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "label": image_path.stem,
                "split": "",
            }
        )

    return rows


def assign_splits(rows: list[dict[str, str]]) -> None:
    random.Random(RANDOM_SEED).shuffle(rows)

    total = len(rows)
    train_end = int(total * 0.7)
    val_end = train_end + int(total * 0.15)

    for index, row in enumerate(rows):
        if index < train_end:
            row["split"] = "train"
        elif index < val_end:
            row["split"] = "val"
        else:
            row["split"] = "test"


def write_manifest(filename: str, rows: list[dict[str, str]]) -> None:
    output_path = MANIFEST_DIR / filename
    fields = ["image_id", "filename", "image_path", "label", "split"]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory does not exist: {IMAGE_DIR}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images()
    if not image_paths:
        raise ValueError(f"No images found in {IMAGE_DIR}")

    rows = build_rows(image_paths)
    assign_splits(rows)

    write_manifest("all.csv", rows)
    write_manifest("train.csv", [row for row in rows if row["split"] == "train"])
    write_manifest("val.csv", [row for row in rows if row["split"] == "val"])
    write_manifest("test.csv", [row for row in rows if row["split"] == "test"])

    print(f"Created manifests for {len(rows)} images.")


if __name__ == "__main__":
    main()