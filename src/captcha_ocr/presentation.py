"""Read-only notebook illustrations; recognition stays in the existing model/data modules."""

import csv
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .data import CaptchaDataset, read_bytes
from .model import CaptchaModel
from .tokens import ALPHABET, SOS_ID, decode


def _original_image(source: Path, row: dict) -> Image.Image:
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            raw = read_bytes(source, row["image_path"], archive)
    else:
        raw = read_bytes(source, row["image_path"])
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert("RGB").copy()


def _display_pixels(tensor: torch.Tensor) -> np.ndarray:
    return (tensor.detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1)


def show_examples(source: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(12, 2.5), squeeze=False)
    for ax, row in zip(axes[0], rows):
        ax.imshow(_original_image(source, row))
        ax.set_title(f"Ground truth: {row['label']}")
        ax.axis("off")
    fig.suptitle("Bài toán: đọc đúng cả 10 ký tự từ một ảnh CAPTCHA", fontsize=13)
    fig.tight_layout()
    plt.show()


def show_preprocessing(source: Path, row: dict, tensor: torch.Tensor) -> None:
    original = _original_image(source, row)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    axes[0].imshow(original)
    axes[0].set_title(f"Ảnh gốc RGB: W×H = {original.width}×{original.height}")
    axes[1].imshow(_display_pixels(tensor))
    axes[1].set_title(f"Ảnh sau resize; tensor CHW = {tuple(tensor.shape)}")
    for ax in axes:
        ax.set(xlabel="Cột pixel", ylabel="Hàng pixel")
    fig.suptitle("RGB → resize 48×160 → float32 → chuẩn hóa [-1, 1]")
    fig.tight_layout()
    plt.show()


def capture_generation(model: CaptchaModel, images: torch.Tensor) -> dict:
    """Observe generate() with temporary hooks; never implement its decoding loop here."""
    trace = {"features": {}}
    logits = []
    handles = []

    def remember(name):
        def hook(module, inputs, output):
            values = output if isinstance(output, tuple) else (output,)
            trace["features"][name] = tuple(value.detach().cpu() for value in values)
        return hook

    def record_logits(module, inputs, output):
        logits.append(output.detach().cpu())

    for index, block in enumerate(model.encoder.cnn):
        handles.append(block.register_forward_hook(remember(f"block{index + 1}")))
    for name, module in (("memory", model.encoder), ("context", model.attention),
                         ("cell", model.cell)):
        handles.append(module.register_forward_hook(remember(name)))
    handles.append(model.output.register_forward_hook(record_logits))
    try:
        model.eval()
        with torch.inference_mode():
            ids, attention = model.generate(images)
    finally:
        for handle in handles:
            handle.remove()
    trace["ids"], trace["attention"] = ids.cpu(), attention.cpu()
    trace["probabilities"] = torch.stack(logits, dim=1).softmax(-1)
    return trace


def show_architecture(trace: dict) -> None:
    memory = trace["features"]["memory"][0]
    context = trace["features"]["context"][0]
    hidden = trace["features"]["cell"][0]
    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
    diagram = fig.add_subplot(grid[0, :])
    diagram.set(xlim=(0, 4), ylim=(0, 2.2))
    diagram.axis("off")
    boxes = [
        "CNN residual\n3 blocks: 32 → 64 → 128\ntrích nét và hình dạng",
        f"Feature sequence\n{tuple(memory.shape)}\n40 vùng theo chiều ngang",
        f"Attention\ncontext {tuple(context.shape)}\nchọn vùng ảnh mỗi bước",
        f"LSTM Decoder\nhidden {tuple(hidden.shape)}\nsinh 1 trong 62 ký tự",
    ]
    for index, label in enumerate(boxes):
        diagram.text(index + 0.5, 1.1, label, ha="center", va="center", fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f1fb"))
        if index < 3:
            diagram.annotate("", xy=(index + 1.05, 1.1), xytext=(index + 0.95, 1.1),
                             arrowprops=dict(arrowstyle="->", lw=1.5))
    diagram.text(0.5, 1.95, "Input [1, 3, 48, 160]", ha="center")
    diagram.text(3.5, 0.2, "Lặp 10 bước → [1, 10, 62] logits", ha="center")
    for index in range(3):
        ax = fig.add_subplot(grid[1, index])
        feature = trace["features"][f"block{index + 1}"][0]
        ax.imshow(feature[0].mean(0), aspect="auto", cmap="viridis")
        ax.set(title=f"Block {index + 1}: {tuple(feature.shape)}",
               xlabel="Cột feature map", ylabel="Hàng feature map")
    fig.suptitle("Kiến trúc thật và activation CNN (trung bình theo channels)", fontsize=13)
    fig.tight_layout()
    plt.show()


def show_teacher_forcing(targets: torch.Tensor, inputs: torch.Tensor) -> None:
    target = decode(targets[0])
    previous = ["SOS" if int(value) == SOS_ID else ALPHABET[int(value)] for value in inputs[0]]
    fig, ax = plt.subplots(figsize=(11, 1.8))
    ax.axis("off")
    table = ax.table(cellText=[previous, list(target)], rowLabels=["Input train", "Target"],
                     colLabels=[f"Bước {i + 1}" for i in range(len(target))], loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    ax.set_title("Teacher forcing: input dịch phải một bước so với target", pad=12)
    fig.tight_layout()
    plt.show()


def show_learning_curves(history_path: Path) -> None:
    with history_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    best = min(rows, key=lambda row: float(row["selection_loss"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for key, label in (("train_loss", "Train (training mode)"),
                       ("selection_loss", "Validation (eval mode)")):
        axes[0].semilogy(epochs, [float(row[key]) for row in rows], label=label)
    axes[0].axvline(int(best["epoch"]), ls="--", color="grey", label=f"Best: epoch {best['epoch']}")
    axes[0].set(title="Loss đã lưu", xlabel="Epoch", ylabel="Cross entropy (log scale)")
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [100 * float(row["exact_match"]) for row in rows], color="#3878b8")
    axes[1].set(title="Validation: đúng cả chuỗi", xlabel="Epoch", ylabel="Exact-match (%)")
    fig.tight_layout()
    plt.show()


def show_decoding(image: torch.Tensor, trace: dict, predicted: str) -> None:
    if predicted != decode(trace["ids"][0]):
        raise ValueError("Trace and prediction are from different inputs/models")
    confidence = trace["probabilities"][0].max(-1).values
    fig, axes = plt.subplots(2, 1, figsize=(11, 4), gridspec_kw={"height_ratios": [1, 1.2]})
    axes[0].imshow(_display_pixels(image))
    axes[0].set_title("Một ảnh đưa vào model; không cung cấp ground truth")
    axes[0].axis("off")
    axes[1].set(xlim=(0, 10), ylim=(0, 2))
    axes[1].axis("off")
    for step, char in enumerate(predicted):
        x = step + 0.5
        axes[1].text(x, 1.35, f"Bước {step + 1}", ha="center", fontsize=9)
        axes[1].text(x, 0.95, char, ha="center", fontsize=20,
                     bbox=dict(boxstyle="round", facecolor="#e8f1fb"))
        axes[1].text(x, 0.5, f"{float(confidence[step]):.1%}", ha="center", fontsize=9)
        if step < 9:
            axes[1].annotate("", xy=(x + 0.75, 0.95), xytext=(x + 0.25, 0.95),
                             arrowprops=dict(arrowstyle="->", color="grey"))
    axes[1].text(5, 0.02, f"Chuỗi hoàn chỉnh: {predicted}", ha="center", fontsize=14)
    fig.tight_layout()
    plt.show()


def show_results(metrics: dict) -> None:
    rows = [["Đúng cả chuỗi (exact-match)", f"{metrics['exact_match']:.2%}"],
            ["Ký tự đúng vị trí", f"{metrics['character_accuracy']:.4%}"],
            ["CER (thấp hơn tốt hơn)", f"{metrics['CER']:.6f}"]]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Metric", "Giá trị"], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.7)
    ax.set_title(f"Validation: {metrics['samples']:,} ảnh — không phải test", pad=14)
    fig.tight_layout()
    plt.show()


def show_prediction_examples(dataset: CaptchaDataset, predictions: list[dict]) -> None:
    correct = [row for row in predictions if row["true_label"] == row["predicted_label"]][:2]
    incorrect = [row for row in predictions if row["true_label"] != row["predicted_label"]][:2]
    indices = {row["image_id"]: index for index, row in enumerate(dataset.rows)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 4.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), correct + incorrect):
        image, _, _ = dataset[indices[row["image_id"]]]
        ok = row["true_label"] == row["predicted_label"]
        ax.imshow(_display_pixels(image))
        ax.set_title(f"{'ĐÚNG' if ok else 'SAI'} — thật: {row['true_label']}\n"
                     f"dự đoán: {row['predicted_label']}", color="darkgreen" if ok else "crimson")
    fig.suptitle("Ví dụ validation: hai mẫu đúng và hai mẫu sai đầu tiên")
    fig.tight_layout()
    plt.show()


def show_attention(image: torch.Tensor, trace: dict) -> None:
    predicted = decode(trace["ids"][0])
    weights = trace["attention"][0].numpy()
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), gridspec_kw={"height_ratios": [1, 2]})
    axes[0].imshow(_display_pixels(image))
    axes[0].set_title(f"Ảnh đang giải mã — dự đoán: {predicted}")
    axes[0].axis("off")
    im = axes[1].imshow(weights, aspect="auto", cmap="magma")
    axes[1].set_yticks(range(len(predicted)), [f"{i + 1}: {char}" for i, char in enumerate(predicted)])
    axes[1].set(title="Attention thực tế ở từng bước sinh ký tự",
                xlabel="Cột memory, từ trái sang phải", ylabel="Bước LSTM / ký tự sinh ra")
    fig.colorbar(im, ax=axes[1], label="Trọng số attention")
    fig.tight_layout()
    plt.show()
