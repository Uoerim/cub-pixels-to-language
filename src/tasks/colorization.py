"""Task 2.1: grayscale -> colour with the Milestone 1 encoder as U-Net backbone."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.cache import load_cache
from src.data.colorization import AB_SCALE, ColorizationDataset, lab_to_rgb, lightness_to_input, rgb_to_lab
from src.evaluation.generation_metrics import mae, psnr, ssim
from src.models.colorization_unet import ColorizationUNet
from src.training.generation import GenerationTrainer, TaskAdapter


def build_encoder(config, for_inference=False):
    from src.models.transfer_cnn import TransferCNN

    init = config.get("encoder_init", "classifier")
    backbone = config.get("backbone", "resnet18")
    if for_inference or init == "scratch":
        return TransferCNN(pretrained=False, backbone=backbone)
    if init == "imagenet":
        return TransferCNN(pretrained=True, backbone=backbone)
    from src.cli import load_model_checkpoint

    encoder, _, _ = load_model_checkpoint(config["encoder_checkpoint"], device_name="cpu")
    return encoder


def build_colorizer(config, for_inference=False):
    return ColorizationUNet(build_encoder(config, for_inference), freeze_stages=config.get("freeze_stages", 2))


def to_rgb(lightness, ab):
    return lab_to_rgb(torch.cat([lightness, ab * AB_SCALE], dim=1))


def gray_rgb(lightness):
    return lab_to_rgb(torch.cat([lightness, torch.zeros_like(lightness).repeat(1, 2, 1, 1)], dim=1))


class ColorizationAdapter(TaskAdapter):
    score_key = "val_psnr"
    higher_is_better = True

    def loss(self, model, batch, device):
        lightness, ab = (t.to(device, non_blocking=True) for t in batch)
        return F.smooth_l1_loss(model(lightness_to_input(lightness)), ab, beta=0.05)

    def validate(self, model, loader, device):
        losses, psnrs, maes = [], [], []
        for lightness, ab in loader:
            lightness, ab = lightness.to(device), ab.to(device)
            predicted = model(lightness_to_input(lightness)).float()
            losses.append(F.smooth_l1_loss(predicted, ab, beta=0.05).item() * len(ab))
            rgb_pred, rgb_true = to_rgb(lightness, predicted), to_rgb(lightness, ab)
            psnrs.append(psnr(rgb_pred, rgb_true).cpu())
            maes.append(mae(rgb_pred, rgb_true).cpu())
        n = sum(len(p) for p in psnrs)
        return {"loss": sum(losses) / n, "psnr": torch.cat(psnrs).mean().item(), "mae": torch.cat(maes).mean().item()}


def loaders(config):
    cache = config.get("cache_dir_m2", "outputs/cache")
    workers = config.get("num_workers", 2)
    out = {}
    for split in ("train", "val", "test"):
        images, _, _ = load_cache(cache, split)
        dataset = ColorizationDataset(images, crop=config.get("crop", 128) if split == "train" else None, train=split == "train")
        out[split] = DataLoader(dataset, batch_size=config.get("batch_size", 32), shuffle=split == "train", num_workers=workers,
                                drop_last=split == "train", pin_memory=torch.cuda.is_available())
    return out


def train(config):
    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    model = build_colorizer(config)
    data = loaders(config)
    trainer = GenerationTrainer(model, ColorizationAdapter(), config)
    history = trainer.fit(data["train"], data["val"])
    print(f"Best validation PSNR: {trainer.best:.2f} dB; checkpoints in {trainer.checkpoint_dir}")
    return history


def load_colorizer(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_colorizer(checkpoint["config"], for_inference=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint["config"]


@torch.no_grad()
def evaluate(checkpoint, split="test", output=None, device="cpu", samples=8):
    model, config = load_colorizer(checkpoint, device)
    images, _, meta = load_cache(config.get("cache_dir_m2", "outputs/cache"), split)
    loader = DataLoader(ColorizationDataset(images), batch_size=64)
    scores = {"model": {"psnr": [], "mae": [], "ssim": []}, "grayscale_baseline": {"psnr": [], "mae": [], "ssim": []}}
    for lightness, ab in loader:
        lightness, ab = lightness.to(device), ab.to(device)
        target = to_rgb(lightness, ab)
        for name, prediction in (("model", to_rgb(lightness, model(lightness_to_input(lightness)).float())), ("grayscale_baseline", gray_rgb(lightness))):
            scores[name]["psnr"].append(psnr(prediction, target).cpu())
            scores[name]["mae"].append(mae(prediction, target).cpu())
            scores[name]["ssim"].append(ssim(prediction, target).cpu())
    result = {name: {key: torch.cat(values).mean().item() for key, values in metric.items()} for name, metric in scores.items()}
    per_image = torch.cat(scores["model"]["psnr"]).numpy()
    result["samples"] = int(len(per_image))
    result["psnr_std"] = float(per_image.std())
    output = Path(output or Path(config.get("save_dir", "outputs/colorization")) / "evaluation" / split)
    output.mkdir(parents=True, exist_ok=True)
    report = {"metrics": result, "split": split, "checkpoint": str(Path(checkpoint).resolve()), "resolution": int(images.shape[1]),
              "dataset": "Multimodal-Fatima/CUB_test" if split == "test" else "Multimodal-Fatima/CUB_train"}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.save(output / "per_image_psnr.npy", per_image)
    order = np.argsort(per_image)
    picks = {"best": order[::-1][:samples // 2], "worst": order[:samples // 2], "random": np.random.default_rng(0).choice(len(per_image), samples, replace=False)}
    from src.visualization.generation import save_colorization_grid

    for name, indices in picks.items():
        gray, pred, true = [], [], []
        for index in indices:
            lightness, ab = ColorizationDataset(images)[int(index)]
            lightness = lightness[None].to(device)
            pred.append(to_rgb(lightness, model(lightness_to_input(lightness)).float())[0].permute(1, 2, 0).cpu().numpy())
            gray.append(gray_rgb(lightness)[0].permute(1, 2, 0).cpu().numpy())
            true.append(images[int(index)] / 255.0)
        save_colorization_grid(gray, pred, true, output / f"samples_{name}.png", per_image[indices])
    print(json.dumps(report, indent=2))
    return report


@torch.no_grad()
def colorize_image(model, image, size=None, device="cpu"):
    from torchvision.transforms import functional as TF

    if size:
        image = TF.resize(image, size)
    rgb = TF.to_tensor(image.convert("RGB"))[None].to(device)
    lightness = rgb_to_lab(rgb)[:, :1]
    h, w = lightness.shape[-2:]
    pad_h, pad_w = (-h) % 32, (-w) % 32
    padded = F.pad(lightness, (0, pad_w, 0, pad_h), mode="replicate")
    ab = model(lightness_to_input(padded)).float()[..., :h, :w]
    return gray_rgb(lightness)[0].permute(1, 2, 0).cpu().numpy(), to_rgb(lightness, ab)[0].permute(1, 2, 0).cpu().numpy()


def predict(checkpoint, image_path, output=None, device="cpu", size=256):
    from PIL import Image, ImageOps
    import matplotlib.pyplot as plt

    model, _ = load_colorizer(checkpoint, device)
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        gray, colour = colorize_image(model, image, size, device)
    output = Path(output or Path("outputs/predictions") / f"{Path(image_path).stem}_colorized.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output, colour)
    plt.imsave(output.with_name(output.stem + "_gray_input.png"), gray)
    print(json.dumps({"input": str(image_path), "colorized": str(output)}, indent=2))
    return output
