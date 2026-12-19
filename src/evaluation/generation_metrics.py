"""Metrics for colorization (PSNR, MAE, SSIM) and captioning (BLEU, ROUGE-L, CIDEr-D)."""
import math
from collections import Counter

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- colorization
def psnr(prediction, target):
    """Per-image PSNR in dB for RGB tensors in [0, 1]; higher is better."""
    mse = (prediction - target).pow(2).flatten(1).mean(1).clamp(min=1e-10)
    return 10 * torch.log10(1.0 / mse)


def mae(prediction, target):
    """Per-image mean absolute error on the 0-255 RGB scale; lower is better."""
    return (prediction - target).abs().flatten(1).mean(1) * 255


def ssim(prediction, target, window=11, sigma=1.5):
    """Per-image mean SSIM over RGB channels with a Gaussian window."""
    coords = torch.arange(window, dtype=prediction.dtype, device=prediction.device) - window // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    kernel = (g[:, None] * g[None, :]).expand(prediction.shape[1], 1, window, window)
    blur = lambda x: F.conv2d(x, kernel, groups=x.shape[1])
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x, mu_y = blur(prediction), blur(target)
    sigma_x = blur(prediction * prediction) - mu_x ** 2
    sigma_y = blur(target * target) - mu_y ** 2
    sigma_xy = blur(prediction * target) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return value.flatten(1).mean(1)


# ---------------------------------------------------------------- captioning
def _ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(hypotheses, references, max_n=4):
    """Corpus BLEU-1..max_n (Papineni et al., 2002), closest-reference brevity penalty.

    hypotheses: list[str]; references: list[list[str]]. Returns {"bleu1": ..}, in [0, 100].
    """
    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hypothesis, refs in zip(hypotheses, references):
        hyp = hypothesis.split()
        ref_words = [ref.split() for ref in refs]
        hyp_len += len(hyp)
        ref_len += min((abs(len(r) - len(hyp)), len(r)) for r in ref_words)[1]
        for n in range(1, max_n + 1):
            counts = _ngrams(hyp, n)
            max_ref = Counter()
            for r in ref_words:
                for gram, count in _ngrams(r, n).items():
                    max_ref[gram] = max(max_ref[gram], count)
            matches[n - 1] += sum(min(count, max_ref[gram]) for gram, count in counts.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    result = {}
    for n in range(1, max_n + 1):
        precisions = [matches[i] / totals[i] if totals[i] else 0.0 for i in range(n)]
        result[f"bleu{n}"] = 100 * brevity * math.exp(sum(math.log(p) for p in precisions) / n) if min(precisions) > 0 else 0.0
    return result


def _lcs(a, b):
    table = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            current = table[j]
            table[j] = previous + 1 if x == y else max(table[j], table[j - 1])
            previous = current
    return table[-1]


def rouge_l(hypotheses, references, beta=1.2):
    """Mean sentence ROUGE-L F-score (COCO-caption convention), in [0, 100]."""
    scores = []
    for hypothesis, refs in zip(hypotheses, references):
        hyp = hypothesis.split()
        precisions, recalls = [], []
        for ref in refs:
            ref = ref.split()
            lcs = _lcs(hyp, ref)
            precisions.append(lcs / max(len(hyp), 1))
            recalls.append(lcs / max(len(ref), 1))
        p, r = max(precisions), max(recalls)
        scores.append(((1 + beta ** 2) * p * r) / (r + beta ** 2 * p) if p and r else 0.0)
    return 100 * sum(scores) / max(len(scores), 1)


def cider_d(hypotheses, references, n=4, sigma=6.0):
    """CIDEr-D (Vedantam et al., 2015) with document frequencies from the references."""
    def vectors(words):
        return [_ngrams(words, k) for k in range(1, n + 1)]

    ref_vectors = [[vectors(r.split()) for r in refs] for refs in references]
    document_frequency = Counter()
    for refs in ref_vectors:
        seen = set()
        for vec in refs:
            for k in range(n):
                seen.update(vec[k].keys())
        document_frequency.update(seen)
    log_docs = math.log(float(len(references)))

    def tfidf(vec):
        out, norms = [], []
        for counts in vec:
            weights = {gram: count * (log_docs - math.log(max(1.0, document_frequency[gram]))) for gram, count in counts.items()}
            out.append(weights)
            norms.append(math.sqrt(sum(value * value for value in weights.values())))
        return out, norms

    scores = []
    for hypothesis, refs, ref_vecs in zip(hypotheses, references, ref_vectors):
        hyp_words = hypothesis.split()
        hyp_tfidf, hyp_norm = tfidf(vectors(hyp_words))
        total = [0.0] * n
        for ref_text, ref_vec in zip(refs, ref_vecs):
            ref_tfidf, ref_norm = tfidf(ref_vec)
            delta = len(hyp_words) - len(ref_text.split())
            for k in range(n):
                dot = sum(min(value, ref_tfidf[k].get(gram, 0.0)) * ref_tfidf[k].get(gram, 0.0) for gram, value in hyp_tfidf[k].items())
                if hyp_norm[k] and ref_norm[k]:
                    total[k] += dot / (hyp_norm[k] * ref_norm[k]) * math.exp(-(delta ** 2) / (2 * sigma ** 2))
        scores.append(sum(value / len(refs) for value in total) / n * 10)
    return sum(scores) / max(len(scores), 1)


def caption_metrics(hypotheses, references):
    result = corpus_bleu(hypotheses, references)
    result["rouge_l"] = rouge_l(hypotheses, references)
    result["cider_d"] = cider_d(hypotheses, references)
    vocabulary = {word for hypothesis in hypotheses for word in hypothesis.split()}
    result["vocab_used"] = len(vocabulary)
    result["mean_length"] = sum(len(h.split()) for h in hypotheses) / max(len(hypotheses), 1)
    result["samples"] = len(hypotheses)
    return result
