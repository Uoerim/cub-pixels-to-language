from functools import lru_cache

import torch
from PIL import Image, ImageOps

from src.training import resolve_device


@lru_cache(maxsize=1)
def load_models(classifier, colorizer, captioner, device):
    from src.cli import load_model_checkpoint
    from src.tasks import captioning, colorization

    cls_model, config, names = load_model_checkpoint(classifier, device_name=device)
    color_model, _ = colorization.load_colorizer(colorizer, device)
    caption_model, vocab, caption_config = captioning.load_captioner(captioner, device)
    return cls_model, config, names, color_model, caption_model, vocab, caption_config


def analyse(image, beam_size, paths, device):
    from src.data import build_transforms
    from src.models.caption_decoder import beam_search
    from src.tasks import colorization

    if image is None:
        return None, None, "Upload a bird photograph first.", ""
    cls_model, config, names, color_model, caption_model, vocab, caption_config = load_models(*paths, device)
    image = ImageOps.exif_transpose(Image.fromarray(image) if not isinstance(image, Image.Image) else image).convert("RGB")
    _, transform = build_transforms(config.get("img_size", 224))
    batch = transform(image)[None].to(device)
    with torch.inference_mode():
        probabilities = cls_model(batch).softmax(1)[0]
        top = probabilities.topk(5)
        features = cls_model.forward_features(batch).float()
        ids = beam_search(caption_model, features, vocab.bos, vocab.eos, beam_size=int(beam_size), max_len=caption_config.get("generate_len", 30))[0]
    gray, colour = colorization.colorize_image(color_model, image, 256, device)
    species = "\n".join(f"{names[i].replace('_', ' ')}: {100 * p:.1f}%" for p, i in zip(top.values.tolist(), top.indices.tolist()))
    return gray, colour, species, vocab.decode(ids)


def build_app(paths, device):
    import gradio as gr

    with gr.Blocks(title="From Pixels to Language") as app:
        gr.Markdown("## From Pixels to Language\nOne ResNet-18 encoder: species classification, grayscale colorization and caption generation.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Bird photograph", type="pil")
                beam = gr.Slider(1, 5, value=3, step=1, label="Caption beam size (1 = greedy)")
                button = gr.Button("Analyse", variant="primary")
            with gr.Column():
                species = gr.Textbox(label="Species (top-5)", lines=5)
                caption = gr.Textbox(label="Generated caption", lines=2)
        with gr.Row():
            gray = gr.Image(label="Grayscale input to the colorizer")
            colour = gr.Image(label="Colorized by our U-Net")
        button.click(lambda img, b: analyse(img, b, paths, device), [image, beam], [gray, colour, species, caption])
    return app


def gui_command(args):
    device = str(resolve_device(args.device or "auto"))
    paths = (args.classifier, args.colorizer, args.captioner)
    load_models(*paths, device)
    build_app(paths, device).launch(server_name=args.host, server_port=args.port, share=False, inbrowser=args.open)


def register_commands(subparsers):
    parser = subparsers.add_parser("gui", help="Launch the web interface for all three tasks")
    parser.add_argument("--classifier", default="artifacts/models/transfer_tuned.pth")
    parser.add_argument("--colorizer", default="artifacts/models/colorization_unet.pth")
    parser.add_argument("--captioner", default="artifacts/models/caption_transformer.pth")
    parser.add_argument("--device")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the browser automatically")
    parser.set_defaults(handler=gui_command)
