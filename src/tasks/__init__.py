"""CLI dispatch for the Milestone 2 tasks (colorization and captioning) and the end-to-end demo."""
import json
from pathlib import Path


def _config(args):
    from src.cli import load_config

    config = load_config(args.config)
    if config.get("task") != args.task:
        raise ValueError(f"Configuration task '{config.get('task')}' does not match --task {args.task}.")
    if getattr(args, "device", None):
        config["device"] = args.device
    if getattr(args, "epochs", None):
        config["epochs"] = args.epochs
    return config


def _module(task):
    from importlib import import_module

    return import_module({"colorization": "src.tasks.colorization", "caption": "src.tasks.captioning"}[task])


def run_train(args):
    return _module(args.task).train(_config(args))


def _device(name):
    from src.training import resolve_device

    return str(resolve_device(name or "auto"))


def run_evaluate(args):
    module = _module(args.task)
    if args.task == "caption":
        return module.evaluate(args.checkpoint, args.split, args.output, _device(args.device), beam_size=args.beam_size)
    return module.evaluate(args.checkpoint, args.split, args.output, _device(args.device))


def run_predict(args):
    module = _module(args.task)
    if args.task == "caption":
        return module.predict(args.checkpoint, args.image, _device(args.device), beam_size=args.beam_size)
    return module.predict(args.checkpoint, args.image, args.output, _device(args.device))


def baseline_command(args):
    from src.tasks.captioning import baseline

    return baseline(args.cache, args.split, args.output)


def demo_command(args):
    """Run all three tasks on one photograph and save a single summary figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image, ImageOps

    from src.cli import load_model_checkpoint
    from src.data import build_transforms
    from src.tasks import captioning, colorization

    device = _device(args.device)
    classifier, config, names = load_model_checkpoint(args.classifier, device_name=device)
    colorizer, _ = colorization.load_colorizer(args.colorizer, device)
    captioner, vocab, caption_config = captioning.load_captioner(args.captioner, device)
    with Image.open(args.image) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    _, transform = build_transforms(config.get("img_size", 224))
    with torch.inference_mode():
        probabilities = classifier(transform(image)[None].to(device)).softmax(1)[0]
        top = probabilities.topk(3)
        features = classifier.forward_features(transform(image)[None].to(device)).float()
        from src.models.caption_decoder import beam_search

        caption = vocab.decode(beam_search(captioner, features, vocab.bos, vocab.eos, beam_size=args.beam_size)[0])
    gray, colour = colorization.colorize_image(colorizer, image, 256, device)
    species = [(names[i].replace("_", " "), float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for axis, picture, title in zip(axes, (image, gray, colour), ("Input photograph", "Grayscale (colorization input)", "Colorized by our U-Net")):
        axis.imshow(picture)
        axis.set_title(title)
        axis.axis("off")
    text = "Species: " + "; ".join(f"{n} {100 * p:.1f}%" for n, p in species) + f"\nCaption: {caption}"
    figure.suptitle(text, fontsize=11)
    figure.tight_layout()
    output = Path(args.output or Path("outputs/demo") / f"{Path(args.image).stem}_demo.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)
    result = {"image": str(args.image), "species_top3": species, "caption": caption, "figure": str(output)}
    print(json.dumps(result, indent=2))
    return result


def register_commands(subparsers):
    parser = subparsers.add_parser("baseline", help="Caption baselines: nearest-neighbour retrieval, constant caption, human agreement")
    parser.add_argument("--task", choices=["caption"], default="caption")
    parser.add_argument("--cache", default="outputs/cache")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", default="outputs/captioning/baselines")
    parser.set_defaults(handler=baseline_command)
    demo = subparsers.add_parser("demo", help="End-to-end: classify, colorize and caption one image")
    demo.add_argument("--image", required=True)
    demo.add_argument("--classifier", default="artifacts/models/transfer_tuned.pth")
    demo.add_argument("--colorizer", default="artifacts/models/colorization_unet.pth")
    demo.add_argument("--captioner", default="artifacts/models/caption_transformer.pth")
    demo.add_argument("--beam_size", type=int, default=3)
    demo.add_argument("--output")
    demo.add_argument("--device")
    demo.set_defaults(handler=demo_command)
