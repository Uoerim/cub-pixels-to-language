"""Caption decoders over a frozen visual encoder's spatial feature map.

Both decoders share one interface so the trainer and beam search do not care
which one is used:

* ``forward(features, tokens) -> logits`` (teacher forcing);
* ``init_state(features)`` / ``step(state, last_tokens) -> (log_probs, state)``;
* ``reorder(state, index)`` selects beams.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def flatten_features(features):
    """[B, C, H, W] -> [B, H*W, C] region vectors."""
    return features.flatten(2).transpose(1, 2)


class TransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, feature_dim=512, d_model=256, nhead=4, layers=3, ff=1024, dropout=0.1, max_len=40, regions=49):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, d_model))
        self.region_pos = nn.Parameter(torch.zeros(1, regions, d_model))
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        position = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2], table[:, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.register_buffer("token_pos", table[None], persistent=False)
        layer = nn.TransformerDecoderLayer(d_model, nhead, ff, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)
        self.out.weight = self.embed.weight
        self.d_model = d_model

    def encode(self, features):
        memory = self.visual(flatten_features(features))
        return memory + self.region_pos[:, : memory.shape[1]]

    def decode(self, memory, tokens):
        length = tokens.shape[1]
        x = self.embed(tokens) * math.sqrt(self.d_model) + self.token_pos[:, :length]
        mask = torch.triu(torch.full((length, length), float("-inf"), device=tokens.device), diagonal=1)
        return self.out(self.norm(self.decoder(x, memory, tgt_mask=mask)))

    def forward(self, features, tokens):
        return self.decode(self.encode(features), tokens)

    def init_state(self, features, bos):
        memory = self.encode(features)
        return {"memory": memory, "tokens": torch.full((memory.shape[0], 1), bos, dtype=torch.long, device=memory.device)}

    def step(self, state, last_tokens):
        tokens = state["tokens"] if last_tokens is None else torch.cat([state["tokens"], last_tokens[:, None]], dim=1)
        logits = self.decode(state["memory"], tokens)[:, -1]
        return F.log_softmax(logits, dim=-1), {"memory": state["memory"], "tokens": tokens}

    @staticmethod
    def reorder(state, index):
        return {key: value[index] for key, value in state.items()}


class AttentionLSTMCaptioner(nn.Module):
    """Show, Attend and Tell style soft-attention LSTM decoder."""

    def __init__(self, vocab_size, feature_dim=512, embed_dim=256, hidden=512, attention_dim=256, dropout=0.3, **_):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden, attention_dim)
        self.score = nn.Linear(attention_dim, 1)
        self.init_h = nn.Linear(feature_dim, hidden)
        self.init_c = nn.Linear(feature_dim, hidden)
        self.gate = nn.Linear(hidden, feature_dim)
        self.cell = nn.LSTMCell(embed_dim + feature_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)

    def _attend(self, regions, projected, h):
        weights = torch.softmax(self.score(torch.tanh(projected + self.hidden_proj(h)[:, None])).squeeze(-1), dim=1)
        context = (weights[..., None] * regions).sum(1)
        return torch.sigmoid(self.gate(h)) * context, weights

    def _start(self, features):
        regions = flatten_features(features)
        mean = regions.mean(1)
        return regions, self.feature_proj(regions), torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def forward(self, features, tokens):
        regions, projected, h, c = self._start(features)
        embedded = self.embed(tokens)
        outputs = []
        for t in range(tokens.shape[1]):
            context, _ = self._attend(regions, projected, h)
            h, c = self.cell(torch.cat([embedded[:, t], context], dim=1), (h, c))
            outputs.append(self.out(self.dropout(h)))
        return torch.stack(outputs, dim=1)

    def init_state(self, features, bos):
        regions, projected, h, c = self._start(features)
        return {"regions": regions, "projected": projected, "h": h, "c": c,
                "last": torch.full((h.shape[0],), bos, dtype=torch.long, device=h.device)}

    def step(self, state, last_tokens, return_attention=False):
        last = state["last"] if last_tokens is None else last_tokens
        context, weights = self._attend(state["regions"], state["projected"], state["h"])
        h, c = self.cell(torch.cat([self.embed(last), context], dim=1), (state["h"], state["c"]))
        new_state = {**state, "h": h, "c": c, "last": last}
        log_probs = F.log_softmax(self.out(h), dim=-1)
        return (log_probs, new_state, weights) if return_attention else (log_probs, new_state)

    @staticmethod
    def reorder(state, index):
        return {key: value[index] for key, value in state.items()}


DECODERS = {"transformer": TransformerCaptioner, "lstm": AttentionLSTMCaptioner}


def build_decoder(kind, vocab_size, **kwargs):
    if kind not in DECODERS:
        raise ValueError(f"Unknown decoder '{kind}'. Choose from {list(DECODERS)}.")
    return DECODERS[kind](vocab_size, **kwargs)


@torch.no_grad()
def beam_search(model, features, bos, eos, beam_size=3, max_len=30, length_penalty=0.7):
    """Batched beam search. beam_size=1 is greedy decoding. Returns token lists."""
    batch = features.shape[0]
    features = features.repeat_interleave(beam_size, dim=0)
    state = model.init_state(features, bos)
    scores = torch.zeros(batch, beam_size, device=features.device)
    scores[:, 1:] = float("-inf")
    sequences = torch.full((batch * beam_size, 0), bos, dtype=torch.long, device=features.device)
    finished = torch.zeros(batch * beam_size, dtype=torch.bool, device=features.device)
    last = None
    for _ in range(max_len):
        log_probs, state = model.step(state, last)
        vocab = log_probs.shape[-1]
        log_probs = log_probs.clone()
        log_probs[finished] = float("-inf")
        log_probs[finished, eos] = 0.0
        total = (scores.view(-1, 1) + log_probs).view(batch, -1)
        scores, flat = total.topk(beam_size, dim=1)
        beam_index = (flat // vocab) + torch.arange(batch, device=flat.device)[:, None] * beam_size
        tokens = (flat % vocab).view(-1)
        beam_index = beam_index.view(-1)
        state = model.reorder(state, beam_index)
        sequences = torch.cat([sequences[beam_index], tokens[:, None]], dim=1)
        finished = finished[beam_index] | tokens.eq(eos)
        last = tokens
        if finished.all():
            break
    lengths = (sequences.ne(eos).cumprod(1).sum(1) + 1).float().view(batch, beam_size)
    normalized = scores / lengths.pow(length_penalty)
    best = normalized.argmax(1) + torch.arange(batch, device=features.device) * beam_size
    return sequences[best].tolist()
