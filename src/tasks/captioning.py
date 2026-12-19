"""Task 2.2: frozen encoder -> autoregressive caption decoder."""
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.cache import load_cache
from src.data.captions import CaptionDataset, Vocabulary, collate_captions
from src.evaluation.generation_metrics import caption_metrics, corpus_bleu
from src.models.caption_decoder import beam_search, build_decoder
from src.training.generation import GenerationTrainer, TaskAdapter


class CaptionAdapter(TaskAdapter):
    score_key = "val_bleu4"
    higher_is_better = True

    def __init__(self, vocab, val_features, val_records, label_smoothing=0.1, max_len=30, val_images=300):
        self.vocab = vocab
        self.val_features = val_features
        self.val_records = val_records[:val_images]
        self.label_smoothing = label_smoothing
        self.max_len = max_len

    def loss(self, model, batch, device):
        features, tokens = (t.to(device, non_blocking=True) for t in batch)
        logits = model(features, tokens[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1),
                               ignore_index=self.vocab.pad, label_smoothing=self.label_smoothing)

    def validate(self, model, loader, device):
        total, count = 0.0, 0
        for features, tokens in loader:
            features, tokens = features.to(device), tokens.to(device)
            logits = model(features, tokens[:, :-1])
            target = tokens[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), ignore_index=self.vocab.pad, reduction="sum")
            total += loss.item()
            count += target.ne(self.vocab.pad).sum().item()
        hypotheses = generate(model, self.val_features[: len(self.val_records)], self.vocab, device, beam_size=1, max_len=self.max_len)
        bleu = corpus_bleu(hypotheses, [r["captions"] for r in self.val_records])
        return {"loss": total / max(count, 1), "perplexity": float(np.exp(min(total / max(count, 1), 20))), "bleu4": bleu["bleu4"], "bleu1": bleu["bleu1"]}


def generate(model, features, vocab, device, beam_size=3, max_len=30, batch_size=128):
    outputs = []
    for start in range(0, len(features), batch_size):
        chunk = torch.from_numpy(np.asarray(features[start:start + batch_size], dtype=np.float32)).to(device)
        for ids in beam_search(model, chunk, vocab.bos, vocab.eos, beam_size=beam_size, max_len=max_len):
            outputs.append(vocab.decode(ids))
    return outputs


def train(config):
    torch.manual_seed(config.get("seed", 42))
    cache = config.get("cache_dir_m2", "outputs/cache")
    _, train_features, train_meta = load_cache(cache, "train", with_images=False, with_features=True)
    _, val_features, val_meta = load_cache(cache, "val", with_images=False, with_features=True)
    vocab = Vocabulary.build([c for r in train_meta["records"] for c in r["captions"]], config.get("min_freq", 5))
    max_len = config.get("max_len", 32)
    train_set = CaptionDataset(train_features, train_meta["records"], vocab, max_len)
    val_set = CaptionDataset(val_features, val_meta["records"], vocab, max_len)
    collate = partial(collate_captions, pad=vocab.pad)
    workers = config.get("num_workers", 2)
    train_loader = DataLoader(train_set, batch_size=config.get("batch_size", 128), shuffle=True, collate_fn=collate, num_workers=workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=256, collate_fn=collate, num_workers=workers)
    feature_dim, grid = train_features.shape[1], train_features.shape[2]
    kwargs = dict(config.get("decoder_kwargs") or {})
    kwargs.update(feature_dim=feature_dim, regions=grid * grid) if config["decoder"] == "transformer" else kwargs.update(feature_dim=feature_dim)
    config["decoder_kwargs_resolved"] = kwargs
    model = build_decoder(config["decoder"], len(vocab), **kwargs)
    adapter = CaptionAdapter(vocab, val_features, val_meta["records"], config.get("label_smoothing", 0.1), config.get("generate_len", 30))
    trainer = GenerationTrainer(model, adapter, config, extra_state={"vocab": vocab.itos})
    print(f"Vocabulary: {len(vocab)} tokens; {len(train_set)} training pairs; decoder parameters: {sum(p.numel() for p in model.parameters()):,}")
    history = trainer.fit(train_loader, val_loader)
    print(f"Best validation BLEU-4 (greedy): {trainer.best:.2f}; checkpoints in {trainer.checkpoint_dir}")
    return history


def load_captioner(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab"])
    model = build_decoder(config["decoder"], len(vocab), **config["decoder_kwargs_resolved"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), vocab, config


def nearest_neighbour_captions(train_features, train_records, test_features, k=5):
    """Retrieval baseline (Devlin et al., 2015 style): consensus caption of the k nearest training images."""
    def pooled(x):
        v = torch.from_numpy(np.asarray(x, dtype=np.float32)).mean((2, 3))
        return F.normalize(v, dim=1)

    train_vec = torch.cat([pooled(train_features[i:i + 512]) for i in range(0, len(train_features), 512)])
    outputs = []
    for start in range(0, len(test_features), 512):
        similarity = pooled(test_features[start:start + 512]) @ train_vec.T
        for row in similarity.topk(k, dim=1).indices.tolist():
            pool = [c for i in row for c in train_records[i]["captions"]]
            bags = [set(c.split()) for c in pool]
            consensus = [sum(len(a & b) / max(len(a | b), 1) for b in bags) for a in bags]
            outputs.append(pool[int(np.argmax(consensus))])
    return outputs


@torch.no_grad()
def evaluate(checkpoint, split="test", output=None, device="cpu", beam_size=3, samples=9):
    model, vocab, config = load_captioner(checkpoint, device)
    cache = config.get("cache_dir_m2", "outputs/cache")
    images, features, meta = load_cache(cache, split, with_images=True, with_features=True)
    records = meta["records"]
    references = [r["captions"] for r in records]
    hypotheses = generate(model, features, vocab, device, beam_size=beam_size, max_len=config.get("generate_len", 30))
    result = {"model_beam": caption_metrics(hypotheses, references)}
    greedy = generate(model, features, vocab, device, beam_size=1, max_len=config.get("generate_len", 30))
    result["model_greedy"] = caption_metrics(greedy, references)
    output = Path(output or Path(config.get("save_dir", "outputs/captioning")) / "evaluation" / split)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"file_name": r["file_name"], "generated": h, "references": r["captions"]} for r, h in zip(records, hypotheses)]
    (output / "predictions.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    report = {"metrics": result, "split": split, "beam_size": beam_size, "checkpoint": str(Path(checkpoint).resolve()),
              "decoder": config["decoder"], "vocab_size": len(vocab), "unique_captions": len(set(hypotheses))}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    from src.visualization.generation import save_attention_map, save_caption_grid

    picks = np.random.default_rng(0).choice(len(records), samples, replace=False)
    save_caption_grid([images[i] for i in picks], [hypotheses[i] for i in picks], [references[i] for i in picks], output / "samples.png")
    if config["decoder"] == "lstm":
        for i in picks[:3]:
            words, weights = attention_trace(model, vocab, features[i], device)
            save_attention_map(np.asarray(images[i]), words, weights, output / f"attention_{i}.png", features.shape[2])
    print(json.dumps(report, indent=2))
    return report


@torch.no_grad()
def attention_trace(model, vocab, feature, device, max_len=20):
    feature = torch.from_numpy(np.asarray(feature, dtype=np.float32))[None].to(device)
    state = model.init_state(feature, vocab.bos)
    last, words, weights = None, [], []
    for _ in range(max_len):
        log_probs, state, attention = model.step(state, last, return_attention=True)
        last = log_probs.argmax(-1)
        if last.item() == vocab.eos:
            break
        words.append(vocab.itos[last.item()])
        weights.append(attention[0].cpu().numpy())
    return words, weights


def baseline(cache, split="test", output="outputs/captioning/baselines"):
    _, train_features, train_meta = load_cache(cache, "train", with_images=False, with_features=True)
    _, features, meta = load_cache(cache, split, with_images=False, with_features=True)
    references = [r["captions"] for r in meta["records"]]
    retrieval = nearest_neighbour_captions(train_features, train_meta["records"], features)
    from collections import Counter

    most_common = Counter(c for r in train_meta["records"] for c in r["captions"]).most_common(1)[0][0]
    report = {"nearest_neighbour_k5": caption_metrics(retrieval, references),
              "constant_most_frequent_caption": {"caption": most_common, **caption_metrics([most_common] * len(references), references)},
              "human_leave_one_out": caption_metrics([r[0] for r in references], [r[1:] for r in references])}
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / f"metrics_{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def encode_image(image, encoder, size=224, device="cpu"):
    from torchvision import transforms

    from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD

    transform = transforms.Compose([transforms.Resize(round(size * 256 / 224)), transforms.CenterCrop(size), transforms.ToTensor(),
                                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    with torch.inference_mode():
        return encoder.forward_features(transform(image.convert("RGB"))[None].to(device)).float()


def predict(checkpoint, image_path, device="cpu", beam_size=3):
    from PIL import Image, ImageOps

    from src.data.cache import load_encoder

    model, vocab, config = load_captioner(checkpoint, device)
    encoder, _, _ = load_encoder(config["encoder_checkpoint"])
    with Image.open(image_path) as image:
        features = encode_image(ImageOps.exif_transpose(image), encoder.to(device), config.get("feature_size", 224), device)
    caption = vocab.decode(beam_search(model, features, vocab.bos, vocab.eos, beam_size=beam_size, max_len=config.get("generate_len", 30))[0])
    print(json.dumps({"image": str(image_path), "caption": caption}, indent=2))
    return caption
