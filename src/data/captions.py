"""Caption vocabulary and (frozen feature, caption) pairs."""
import json
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


class Vocabulary:
    def __init__(self, tokens):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    @classmethod
    def build(cls, captions, min_freq=5):
        counts = Counter(word for caption in captions for word in caption.split())
        words = sorted(word for word, count in counts.items() if count >= min_freq)
        return cls([PAD, BOS, EOS, UNK] + words)

    def __len__(self):
        return len(self.itos)

    @property
    def pad(self):
        return self.stoi[PAD]

    @property
    def bos(self):
        return self.stoi[BOS]

    @property
    def eos(self):
        return self.stoi[EOS]

    def encode(self, caption, max_len):
        ids = [self.stoi.get(word, self.stoi[UNK]) for word in caption.split()][: max_len - 2]
        return [self.bos] + ids + [self.eos]

    def decode(self, ids):
        words = []
        for index in ids:
            token = self.itos[int(index)]
            if token == EOS:
                break
            if token not in (PAD, BOS):
                words.append(token)
        return " ".join(words)

    def to_json(self):
        return json.dumps(self.itos)

    @classmethod
    def from_json(cls, text):
        return cls(json.loads(text))


class CaptionDataset(Dataset):
    """One item per (image, caption) pair; features are frozen encoder maps."""

    def __init__(self, features, records, vocab, max_len=32):
        self.features = features
        self.vocab = vocab
        self.max_len = max_len
        self.pairs = [(i, caption) for i, record in enumerate(records) for caption in record["captions"]]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_index, caption = self.pairs[index]
        feature = torch.from_numpy(np.asarray(self.features[image_index], dtype=np.float32))
        return feature, torch.tensor(self.vocab.encode(caption, self.max_len))


def collate_captions(batch, pad=0):
    features = torch.stack([item[0] for item in batch])
    tokens = torch.nn.utils.rnn.pad_sequence([item[1] for item in batch], batch_first=True, padding_value=pad)
    return features, tokens
