import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_generation_curves(history, output_dir, prefix):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    keys = [key for key in history[0] if key.startswith("val_") and key != "val_loss"]
    figure, axes = plt.subplots(1, 1 + len(keys), figsize=(5 * (1 + len(keys)), 4))
    axes = list(axes) if len(keys) else [axes]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{prefix} loss")
    axes[0].legend()
    for axis, key in zip(axes[1:], keys):
        axis.plot(epochs, [row[key] for row in history], color="tab:green")
        axis.set(xlabel="Epoch", title=key.replace("val_", "validation "))
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    path = output_dir / f"curves_{prefix}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_colorization_grid(gray, predicted, target, path, scores=None, title="Grayscale input / prediction / ground truth"):
    """gray, predicted, target: lists of HxWx3 arrays in [0, 1]."""
    rows = len(gray)
    figure, axes = plt.subplots(rows, 3, figsize=(7.5, 2.6 * rows))
    axes = axes.reshape(rows, 3)
    for i in range(rows):
        for j, (image, label) in enumerate(((gray[i], "Grayscale input"), (predicted[i], "Colorized"), (target[i], "Ground truth"))):
            axes[i, j].imshow(image)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(label, fontsize=10)
        if scores is not None:
            axes[i, 1].text(2, 10, f"PSNR {scores[i]:.1f} dB", color="white", fontsize=8, bbox={"facecolor": "black", "alpha": 0.5})
    figure.suptitle(title)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def save_caption_grid(images, generated, references, path, columns=3):
    rows = (len(images) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5.2 * rows))
    for axis in getattr(axes, "flat", [axes]):
        axis.axis("off")
    for axis, image, hypothesis, refs in zip(getattr(axes, "flat", [axes]), images, generated, references):
        axis.imshow(image)
        text = "Generated: " + hypothesis + "\n" + "\n".join("Ref: " + r for r in refs[:2])
        axis.set_title("\n".join(textwrap.fill(line, 48) for line in text.split("\n")), fontsize=8, loc="left")
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def save_attention_map(image, words, weights, path, grid):
    """weights: [len(words), grid*grid] attention from the LSTM decoder."""
    import numpy as np
    from PIL import Image

    count = len(words)
    columns = min(5, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.8 * rows))
    axes = np.atleast_1d(axes).flatten()
    h, w = image.shape[:2]
    for axis in axes:
        axis.axis("off")
    for axis, word, weight in zip(axes, words, weights):
        heat = np.asarray(Image.fromarray((weight.reshape(grid, grid) / weight.max() * 255).astype("uint8")).resize((w, h), Image.BILINEAR)) / 255
        axis.imshow(image)
        axis.imshow(heat, cmap="jet", alpha=0.45)
        axis.set_title(word, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def save_bar_comparison(names, metrics, keys, path, title):
    import numpy as np

    figure, axis = plt.subplots(figsize=(1.8 * len(keys) * max(1, len(names)) / 2 + 3, 4))
    width = 0.8 / len(names)
    x = np.arange(len(keys))
    for i, (name, values) in enumerate(zip(names, metrics)):
        bars = axis.bar(x + i * width, [values[k] for k in keys], width, label=name)
        axis.bar_label(bars, fmt="%.2f", fontsize=7)
    axis.set_xticks(x + width * (len(names) - 1) / 2, keys)
    axis.set_title(title)
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
