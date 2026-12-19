"""One-pass image cache shared by the Milestone 2 tasks.

Decoding JPEGs from the Hugging Face records dominates CPU time, so every image
is decoded once and stored as:

* ``images_<split>.npy``  uint8 [N, S, S, 3] colour crops for colorization;
* ``features_<split>.npy`` float16 [N, C, 7, 7] frozen-encoder feature maps for
  captioning (the encoder is never trained by the captioning task);
* ``meta_<split>.json``    labels, ids, file names and cleaned captions.

The train/val split is the same seeded, stratified 15% holdout used for
classification, so no colorization or captioning model sees validation or
official test images during training.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torchvision import transforms

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, load_records
from src.data.preprocess import preprocess_captions


def split_indices(config, train_data):
    labels = np.asarray(train_data["label"])
    indices = np.arange(len(labels))
    manifest_path = config.get("data_manifest")
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if manifest["train_records"] != len(train_data):
            raise ValueError("Cleaning manifest does not match this dataset; rerun EDA.")
        indices = np.asarray(manifest["train_keep_indices"], dtype=int)
    train_idx, val_idx = train_test_split(
        indices, test_size=config.get("val_split", 0.15), random_state=config.get("seed", 42), stratify=labels[indices]
    )
    return {"train": np.sort(train_idx), "val": np.sort(val_idx)}


def _square_crop(image, size):
    image = transforms.functional.resize(image, size)
    return transforms.functional.center_crop(image, size)


def load_encoder(checkpoint_path):
    from src.cli import load_model_checkpoint

    model, config, names = load_model_checkpoint(checkpoint_path, device_name="cpu")
    return model.eval(), config, names


def build_cache(config):
    out = Path(config.get("cache_out", "outputs/cache"))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.get("num_threads", 8))
    train_data, test_data = load_records(config)
    splits = split_indices(config, train_data)
    color_size = config.get("color_size", 112)
    feature_size = config.get("feature_size", 224)
    encoder = None
    if config.get("encoder_checkpoint"):
        encoder, _, _ = load_encoder(config["encoder_checkpoint"])
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    feature_tf = transforms.Compose([
        transforms.Resize(round(feature_size * 256 / 224)), transforms.CenterCrop(feature_size), transforms.ToTensor(), normalize,
    ])
    jobs = [("train", train_data, splits["train"]), ("val", train_data, splits["val"]), ("test", test_data, np.arange(len(test_data)))]
    limit = config.get("limit_per_split")
    summary = {}
    for split, records, indices in jobs:
        if limit:
            indices = indices[:limit]
        started = time.time()
        images = np.zeros((len(indices), color_size, color_size, 3), dtype=np.uint8)
        features = None
        meta = []
        batch, positions = [], []
        batch_size = config.get("batch_size", 64)

        def flush():
            nonlocal features
            if not batch:
                return
            with torch.inference_mode():
                maps = encoder.forward_features(torch.stack(batch)).to(torch.float16).numpy()
            if features is None:
                features = np.zeros((len(indices),) + maps.shape[1:], dtype=np.float16)
            features[positions[0]:positions[-1] + 1] = maps
            batch.clear()
            positions.clear()

        for position, index in enumerate(indices):
            row = records[int(index)]
            image = ImageOps.exif_transpose(row["image"]).convert("RGB")
            images[position] = np.asarray(_square_crop(image, color_size))
            meta.append({
                "index": int(index), "id": row.get("id"), "file_name": row.get("file_name"), "label": int(row["label"]),
                "captions": preprocess_captions(row.get("description", "")),
            })
            if encoder is not None:
                batch.append(feature_tf(image))
                positions.append(position)
                if len(batch) == batch_size:
                    flush()
            if (position + 1) % 500 == 0:
                print(f"[{split}] {position + 1}/{len(indices)} ({time.time() - started:.0f}s)", flush=True)
        if encoder is not None:
            flush()
            np.save(out / f"features_{split}.npy", features)
        np.save(out / f"images_{split}.npy", images)
        names = list(getattr(records.features.get("label"), "names", []) or [])
        (out / f"meta_{split}.json").write_text(json.dumps({"class_names": names, "records": meta}), encoding="utf-8")
        summary[split] = {"images": len(indices), "seconds": round(time.time() - started, 1)}
        print(f"[{split}] cached {len(indices)} images in {time.time() - started:.0f}s", flush=True)
    summary.update({"color_size": color_size, "feature_size": feature_size, "encoder_checkpoint": config.get("encoder_checkpoint"),
                    "train_revision": config.get("train_revision"), "test_revision": config.get("test_revision")})
    (out / "cache_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_cache(cache_dir, split, with_images=True, with_features=False):
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / f"meta_{split}.json").read_text(encoding="utf-8"))
    images = np.load(cache_dir / f"images_{split}.npy", mmap_mode="r") if with_images else None
    features = np.load(cache_dir / f"features_{split}.npy", mmap_mode="r") if with_features else None
    return images, features, meta


def prepare_command(args):
    from src.cli import load_config

    config = load_config(args.config)
    if args.limit:
        config["limit_per_split"] = args.limit
    print(json.dumps(build_cache(config), indent=2))


def register_commands(subparsers):
    parser = subparsers.add_parser("prepare", help="Decode every image once and cache crops and frozen-encoder features")
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, help="Cache only the first N images per split (smoke tests)")
    parser.set_defaults(handler=prepare_command)
