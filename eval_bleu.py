#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate BLEU for Transformer EN->VI model
- Loads your checkpoint (the same architecture you shared)
- Translates test.en
- Compares with test.vi
- Reports corpus BLEU-4 (with smoothing)
Optional:
- Export src, ref, hyp to CSV

Usage:
  python eval_bleu.py \
      --checkpoint ./checkpoints/checkpoint_epoch_5.pt \
      --src /mnt/data/test.en \
      --ref /mnt/data/test.vi \
      --device auto \
      --max_len 100 \
      --output /mnt/data/preds.csv

If you already have hypotheses (one per line), you can compute BLEU without a model:
  python eval_bleu.py --hyp /path/to/hyp.txt --ref /mnt/data/test.vi
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import Counter
from typing import List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:
    print("This script requires PyTorch. Please install torch.")
    raise


# ============================================================================
# Minimal versions of your classes/utilities (as provided)
# ============================================================================
class Vocabulary:
    def __init__(self):
        self.word2idx = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
        self.idx2word = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.word_count = Counter()
        self.n_words = 4

    def add_sentence(self, sentence):
        for word in sentence:
            self.add_word(word)

    def add_word(self, word):
        self.word_count[word] += 1

    def build_vocab(self, min_freq=2):
        for word, count in self.word_count.items():
            if count >= min_freq and word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def encode(self, sentence, add_sos_eos=False):
        indices = [self.word2idx.get(word, self.word2idx["<unk>"]) for word in sentence]
        if add_sos_eos:
            indices = [self.word2idx["<sos>"]] + indices + [self.word2idx["<eos>"]]
        return indices

    def decode(self, indices):
        return [self.idx2word.get(idx, "<unk>") for idx in indices]


class Tokenizer:
    """
    We keep your preprocessing (regex + lowercase). For portability, we do not
    depend on spaCy here (BLEU uses tokens after normalization).
    """

    def tokenize(self, text: str) -> List[str]:
        text = re.sub(r"[\*\"\n\\…\+\-\/\=\(\)\'•:\[\]\|\'!;]", " ", str(text))
        text = re.sub(r"[ ]+", " ", text)
        text = re.sub(r"\!+", "!", text)
        text = re.sub(r"\,+", ",", text)
        text = re.sub(r"\?+", "?", text)
        text = text.lower().strip()
        return text.split()


class Embedder(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embed(x)


class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_seq_length=200, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_seq_length, d_model)
        for pos in range(max_seq_length):
            for i in range(0, d_model, 2):
                pe[pos, i] = math.sin(pos / (10000 ** (2 * i / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i + 1) / d_model)))
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x * math.sqrt(self.d_model)
        seq_length = x.size(1)
        x = x + self.pe[:, :seq_length].detach()
        x = self.dropout(x)
        return x


def attention(q, k, v, mask=None, dropout=None):
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    scores = F.softmax(scores, dim=-1)
    if dropout is not None:
        scores = dropout(scores)
    output = torch.matmul(scores, v)
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()
        assert d_model % heads == 0
        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        bs = q.size(0)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1)
        scores = attention(q, k, v, mask, self.dropout)
        concat = scores.transpose(1, 2).contiguous().view(bs, -1, self.d_model)
        output = self.out(concat)
        return output


class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.size = d_model
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        norm = (
            self.alpha
            * (x - x.mean(dim=-1, keepdim=True))
            / (x.std(dim=-1, keepdim=True) + self.eps)
            + self.bias
        )
        return norm


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.attn = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.ff = FeedForward(d_model, dropout=dropout)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x, mask):
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn(x2, x2, x2, mask))
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.ff(x2))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.norm_3 = Norm(d_model)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)
        self.dropout_3 = nn.Dropout(dropout)
        self.attn_1 = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.attn_2 = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.ff = FeedForward(d_model, dropout=dropout)

    def forward(self, x, e_outputs, src_mask, trg_mask):
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn_1(x2, x2, x2, trg_mask))
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.attn_2(x2, e_outputs, e_outputs, src_mask))
        x2 = self.norm_3(x)
        x = x + self.dropout_3(self.ff(x2))
        return x


def get_clones(module, N):
    import copy as _copy

    return nn.ModuleList([_copy.deepcopy(module) for _ in range(N)])


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, dropout):
        super().__init__()
        self.N = N
        self.embed = Embedder(vocab_size, d_model)
        self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, heads, dropout) for _ in range(N)]
        )
        self.norm = Norm(d_model)

    def forward(self, src, mask):
        x = self.embed(src)
        x = self.pe(x)
        for i in range(self.N):
            x = self.layers[i](x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, dropout):
        super().__init__()
        self.N = N
        self.embed = Embedder(vocab_size, d_model)
        self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, heads, dropout) for _ in range(N)]
        )
        self.norm = Norm(d_model)

    def forward(self, trg, e_outputs, src_mask, trg_mask):
        x = self.embed(trg)
        x = self.pe(x)
        for i in range(self.N):
            x = self.layers[i](x, e_outputs, src_mask, trg_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, src_vocab, trg_vocab, d_model, N, heads, dropout):
        super().__init__()
        self.encoder = Encoder(src_vocab, d_model, N, heads, dropout)
        self.decoder = Decoder(trg_vocab, d_model, N, heads, dropout)
        self.out = nn.Linear(d_model, trg_vocab)

    def forward(self, src, trg, src_mask, trg_mask):
        e_outputs = self.encoder(src, src_mask)
        d_output = self.decoder(trg, e_outputs, src_mask, trg_mask)
        output = self.out(d_output)
        return output


def nopeak_mask(size, device):
    np_mask = np.triu(np.ones((1, size, size)), k=1).astype("uint8")
    np_mask = torch.from_numpy(np_mask) == 0
    return np_mask.to(device)


def load_trained_model(checkpoint_path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    trg_vocab = checkpoint["trg_vocab"]

    print(
        f"Model: d_model={config['d_model']} N={config['n_layers']} heads={config['heads']}"
    )
    print(f"Src vocab: {src_vocab.n_words} | Trg vocab: {trg_vocab.n_words}")

    model = Transformer(
        src_vocab.n_words,
        trg_vocab.n_words,
        config["d_model"],
        config["n_layers"],
        config["heads"],
        config["dropout"],
    )
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    return model, src_vocab, trg_vocab, config, device


def translate(
    model, sentence, src_vocab, trg_vocab, device, max_len=100, temperature=1.0, top_k=0
):
    # Simple source tokenizer consistent with training preproc
    tok = Tokenizer()
    src_tokens = tok.tokenize(sentence)
    src_indices = src_vocab.encode(src_tokens, add_sos_eos=False)
    if len(src_indices) == 0:
        return ""

    src_tensor = torch.tensor(src_indices, dtype=torch.long).unsqueeze(0).to(device)
    src_mask = (src_tensor != src_vocab.word2idx.get("<pad>", 0)).unsqueeze(-2)

    with torch.no_grad():
        e_outputs = model.encoder(src_tensor, src_mask)

    sos_id = trg_vocab.word2idx["<sos>"]
    eos_id = trg_vocab.word2idx["<eos>"]
    unk_id = trg_vocab.word2idx.get("<unk>", None)

    outputs = [sos_id]
    for _ in range(max_len):
        trg_tensor = torch.tensor(outputs, dtype=torch.long).unsqueeze(0).to(device)
        trg_mask = nopeak_mask(trg_tensor.size(1), device)

        with torch.no_grad():
            dec_out = model.decoder(trg_tensor, e_outputs, src_mask, trg_mask)
            logits = model.out(dec_out)
            next_logits = logits[:, -1, :]

        if unk_id is not None:
            next_logits[0, unk_id] = -1e9

        if temperature and temperature != 1.0:
            next_logits = next_logits / max(1e-8, float(temperature))

        if top_k and top_k > 0:
            k = min(top_k, next_logits.size(-1))
            topk_vals, topk_idx = torch.topk(next_logits, k, dim=-1)
            probs = torch.softmax(topk_vals, dim=-1)
            next_id = topk_idx[0, torch.multinomial(probs[0], 1).item()].item()
        else:
            next_id = int(torch.argmax(next_logits, dim=-1).item())

        outputs.append(next_id)
        if next_id == eos_id:
            break

    if eos_id in outputs:
        cut = outputs.index(eos_id)
        output_tokens = trg_vocab.decode(outputs[1:cut])
    else:
        output_tokens = trg_vocab.decode(outputs[1:])

    translation = " ".join(output_tokens).strip()
    translation = re.sub(r"\s+([,.!?;:])", r"\1", translation)
    return translation


# ============================================================================
# BLEU implementation (corpus BLEU-4 with smoothing)
# ============================================================================
def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(
        tuple(tokens[i : i + n]) for i in range(0, max(0, len(tokens) - n + 1))
    )


def _preprocess_for_bleu(text: str) -> List[str]:
    # Use the same normalization as Tokenizer, to be consistent
    text = re.sub(r"[\*\"\n\\…\+\-\/\=\(\)\'•:\[\]\|\'!;]", " ", str(text))
    text = re.sub(r"[ ]+", " ", text)
    text = re.sub(r"\!+", "!", text)
    text = re.sub(r"\,+", ",", text)
    text = re.sub(r"\?+", "?", text)
    text = text.lower().strip()
    return text.split()


def corpus_bleu(
    hyps: List[str], refs: List[str], max_n: int = 4, smooth: bool = True
) -> float:
    assert len(hyps) == len(refs) and len(hyps) > 0

    clipped = [0] * max_n
    total = [0] * max_n
    c_len = 0
    r_len = 0

    for hyp_str, ref_str in zip(hyps, refs):
        hyp = _preprocess_for_bleu(hyp_str)
        ref = _preprocess_for_bleu(ref_str)

        c_len += len(hyp)
        r_len += len(ref)  # single reference

        for n in range(1, max_n + 1):
            hyp_ngrams = _ngrams(hyp, n)
            ref_ngrams = _ngrams(ref, n)
            overlap = {
                ng: min(count, ref_ngrams.get(ng, 0))
                for ng, count in hyp_ngrams.items()
            }
            clipped[n - 1] += sum(overlap.values())
            total[n - 1] += max(1, sum(hyp_ngrams.values()))  # avoid zero

    # Modified precisions with optional smoothing (add-1)
    precisions = []
    for i in range(max_n):
        if smooth:
            p = (clipped[i] + 1.0) / (total[i] + 1.0)
        else:
            p = (clipped[i] / total[i]) if total[i] > 0 else 0.0
        precisions.append(p)

    # Brevity penalty
    if c_len == 0:
        return 0.0
    if c_len > r_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - float(r_len) / float(c_len))

    # Geometric mean of precisions
    gm = math.exp(sum((1.0 / max_n) * math.log(max(p, 1e-16)) for p in precisions))
    bleu = bp * gm
    return bleu * 100.0  # report on 0..100 scale


# ============================================================================
# I/O helpers
# ============================================================================
def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return lines


def write_csv(path: str, rows: List[Tuple[str, str, str]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["src", "ref", "hyp"])
        for r in rows:
            w.writerow(list(r))


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Evaluate BLEU for EN->VI Transformer")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--src", type=str, default=None, help="Path to test.en (one sentence per line)"
    )
    parser.add_argument(
        "--ref", type=str, required=True, help="Path to test.vi (one sentence per line)"
    )
    parser.add_argument(
        "--hyp",
        type=str,
        default=None,
        help="Optional: ready-made hypotheses file (one per line)",
    )
    parser.add_argument("--device", type=str, default="auto", help="cuda/cpu/auto")
    parser.add_argument("--max_len", type=int, default=100, help="Max decoding length")
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Decoding temperature"
    )
    parser.add_argument(
        "--top_k", type=int, default=0, help="If >0, top-k sampling; 0 = greedy"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional: limit number of examples"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional: path to save CSV of src,ref,hyp",
    )
    args = parser.parse_args()

    # Load refs
    refs = read_lines(args.ref)
    if args.limit is not None:
        refs = refs[: args.limit]

    # If hyp file provided, just compute BLEU
    hyps: List[str] = []
    srcs: List[str] = []

    if args.hyp is not None:
        hyps = read_lines(args.hyp)
        if args.limit is not None:
            hyps = hyps[: args.limit]
        if len(hyps) != len(refs):
            print(f"Length mismatch: {len(hyps)} hyps vs {len(refs)} refs")
            sys.exit(2)
        bleu = corpus_bleu(hyps, refs)
        print(f"Corpus BLEU-4 (smoothing): {bleu:.2f}")
        return

    # Otherwise, we need src + checkpoint to translate
    if args.src is None or args.checkpoint is None:
        print("When --hyp is not provided, you must pass --src and --checkpoint.")
        sys.exit(2)

    srcs = read_lines(args.src)
    if args.limit is not None:
        srcs = srcs[: args.limit]
        refs = refs[: args.limit]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load model
    model, src_vocab, trg_vocab, config, device = load_trained_model(
        args.checkpoint, device=device
    )

    # Translate
    hyps = []
    for i, s in enumerate(srcs, 1):
        hyp = translate(
            model,
            s,
            src_vocab,
            trg_vocab,
            device,
            max_len=args.max_len,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        hyps.append(hyp)
        if i % 50 == 0:
            print(f"Translated {i}/{len(srcs)}")

    # Compute BLEU
    bleu = corpus_bleu(hyps, refs)
    print("=" * 60)
    print(f"Corpus BLEU-4 (smoothing): {bleu:.2f}")
    print("=" * 60)

    # Optional export
    if args.output:
        rows = list(zip(srcs, refs, hyps))
        write_csv(args.output, rows)
        print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
