"""
Flask Server for Transformer English to Vietnamese Translation
Tác giả: Translation Server Project
Mô tả: REST API server với xử lý văn bản thông minh
"""

import copy
import math
import re
from collections import Counter

import numpy as np
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


# ============================================================================
# VOCABULARY CLASS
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


# ============================================================================
# TOKENIZER CLASS
# ============================================================================
class Tokenizer:
    def __init__(self, lang="en_core_web_sm"):
        self.nlp = None
        try:
            import spacy

            try:
                self.nlp = spacy.load(lang)
            except Exception:
                try:
                    from spacy.cli import download

                    print(f"Downloading spaCy model: {lang} ...")
                    download(lang)
                    self.nlp = spacy.load(lang)
                    print(f"SpaCy model {lang} loaded.")
                except Exception as _:
                    print(f"Warning: Could not load {lang}, using simple tokenization")
        except Exception:
            print("Warning: spaCy not installed. Using simple tokenization")

    def tokenize(self, text):
        text = re.sub(r"[\*\"\n\\…\+\-\/\=\(\)'•:\[\]\|'!;]", " ", str(text))
        text = re.sub(r"[ ]+", " ", text)
        text = re.sub(r"\!+", "!", text)
        text = re.sub(r"\,+", ",", text)
        text = re.sub(r"\?+", "?", text)
        text = text.lower().strip()

        if self.nlp:
            return [tok.text for tok in self.nlp.tokenizer(text) if tok.text.strip()]
        else:
            return text.split()


# ============================================================================
# TRANSFORMER MODEL COMPONENTS
# ============================================================================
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
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, dropout):
        super().__init__()
        self.N = N
        self.embed = Embedder(vocab_size, d_model)
        self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = get_clones(EncoderLayer(d_model, heads, dropout), N)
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
        self.layers = get_clones(DecoderLayer(d_model, heads, dropout), N)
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


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def nopeak_mask(size, device):
    np_mask = np.triu(np.ones((1, size, size)), k=1).astype("uint8")
    np_mask = torch.from_numpy(np_mask) == 0
    return np_mask.to(device)


def translate_sentence(
    model, sentence, src_vocab, trg_vocab, src_tokenizer, device, max_len=100
):
    """Dịch một câu đơn"""
    model.eval()

    src_tokens = src_tokenizer.tokenize(sentence)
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
# SMART TEXT PROCESSING
# ============================================================================
class SmartTextProcessor:
    """Xử lý văn bản thông minh để chia nhỏ phù hợp với model"""

    def __init__(self, max_chars=160):
        self.max_chars = max_chars

    def split_into_sentences(self, text):
        """Chia văn bản thành các câu"""
        # Xử lý dấu câu kết thúc câu
        text = re.sub(r"([.!?])\s+", r"\1|SPLIT|", text)
        sentences = text.split("|SPLIT|")
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def split_long_sentence(self, sentence):
        """Chia câu dài thành các phần nhỏ hơn"""
        if len(sentence) <= self.max_chars:
            return [sentence]

        parts = []

        # Thử chia theo dấu phẩy, chấm phẩy
        segments = re.split(r"([,;])", sentence)
        current = ""

        for i, seg in enumerate(segments):
            test = current + seg
            if len(test) <= self.max_chars:
                current = test
            else:
                if current:
                    parts.append(current.strip())
                current = seg

        if current:
            parts.append(current.strip())

        # Nếu vẫn còn phần quá dài, chia theo từ
        final_parts = []
        for part in parts:
            if len(part) <= self.max_chars:
                final_parts.append(part)
            else:
                words = part.split()
                temp = ""
                for word in words:
                    test = temp + " " + word if temp else word
                    if len(test) <= self.max_chars:
                        temp = test
                    else:
                        if temp:
                            final_parts.append(temp.strip())
                        temp = word
                if temp:
                    final_parts.append(temp.strip())

        return final_parts

    def process_text(self, text):
        """Xử lý toàn bộ văn bản"""
        if not text or not text.strip():
            return []

        # Chia thành câu
        sentences = self.split_into_sentences(text)

        # Chia các câu quá dài
        all_segments = []
        for sentence in sentences:
            if len(sentence) <= self.max_chars:
                all_segments.append(sentence)
            else:
                parts = self.split_long_sentence(sentence)
                all_segments.extend(parts)

        return all_segments


# ============================================================================
# GLOBAL VARIABLES
# ============================================================================
model = None
src_vocab = None
trg_vocab = None
src_tokenizer = None
device = None
text_processor = None


def load_model(checkpoint_path="./checkpoints/checkpoint_epoch_5.pt"):
    """Load model khi khởi động server"""
    global model, src_vocab, trg_vocab, src_tokenizer, device, text_processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔄 Loading model on {device}...")

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        config = checkpoint["config"]
        src_vocab = checkpoint["src_vocab"]
        trg_vocab = checkpoint["trg_vocab"]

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

        src_tokenizer = Tokenizer(config["src_lang"])
        text_processor = SmartTextProcessor(max_chars=160)

        print(f"✅ Model loaded successfully!")
        print(f"   - Source vocab: {src_vocab.n_words} words")
        print(f"   - Target vocab: {trg_vocab.n_words} words")
        print(f"   - Device: {device}")

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise e


# ============================================================================
# FLASK ROUTES
# ============================================================================
@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "device": str(device) if device else None,
        }
    )


@app.route("/translate", methods=["POST"])
def translate_text():
    """
    Endpoint dịch văn bản
    Request JSON: {"text": "Your English text here"}
    Response JSON: {"translation": "Bản dịch tiếng Việt", "segments": [...]}
    """
    try:
        data = request.get_json()

        if not data or "text" not in data:
            return jsonify({"error": "Missing 'text' field in request body"}), 400

        input_text = data["text"]

        if not input_text or not input_text.strip():
            return jsonify({"error": "Empty text provided"}), 400

        # Xử lý văn bản thành các đoạn nhỏ
        segments = text_processor.process_text(input_text)

        if not segments:
            return jsonify(
                {
                    "translation": "",
                    "segments": [],
                    "input_length": len(input_text),
                    "num_segments": 0,
                }
            )

        # Dịch từng đoạn
        translations = []
        segment_details = []

        for seg in segments:
            trans = translate_sentence(
                model, seg, src_vocab, trg_vocab, src_tokenizer, device
            )
            translations.append(trans)
            segment_details.append(
                {"original": seg, "translation": trans, "length": len(seg)}
            )

        # Ghép kết quả
        final_translation = " ".join(translations)

        return jsonify(
            {
                "translation": final_translation,
                "segments": segment_details,
                "input_length": len(input_text),
                "num_segments": len(segments),
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/translate/batch", methods=["POST"])
def translate_batch():
    """
    Endpoint dịch nhiều văn bản
    Request JSON: {"texts": ["Text 1", "Text 2", ...]}
    Response JSON: {"translations": [...]}
    """
    try:
        data = request.get_json()

        if not data or "texts" not in data:
            return jsonify({"error": "Missing 'texts' field in request body"}), 400

        texts = data["texts"]

        if not isinstance(texts, list):
            return jsonify({"error": "'texts' must be a list"}), 400

        results = []

        for text in texts:
            segments = text_processor.process_text(text)
            translations = []

            for seg in segments:
                trans = translate_sentence(
                    model, seg, src_vocab, trg_vocab, src_tokenizer, device
                )
                translations.append(trans)

            final_translation = " ".join(translations)
            results.append(
                {
                    "original": text,
                    "translation": final_translation,
                    "num_segments": len(segments),
                }
            )

        return jsonify({"translations": results, "total": len(results)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/", methods=["GET"])
def index():
    """Root endpoint với hướng dẫn sử dụng"""
    return jsonify(
        {
            "service": "Transformer EN→VI Translation API",
            "version": "1.0",
            "endpoints": {
                "/health": "GET - Health check",
                "/translate": "POST - Translate single text",
                "/translate/batch": "POST - Translate multiple texts",
            },
            "usage": {
                "single": {
                    "method": "POST",
                    "url": "/translate",
                    "body": {"text": "Your English text here"},
                    "response": {
                        "translation": "Bản dịch",
                        "segments": "Chi tiết các đoạn",
                        "input_length": "Độ dài input",
                        "num_segments": "Số đoạn đã chia",
                    },
                },
                "batch": {
                    "method": "POST",
                    "url": "/translate/batch",
                    "body": {"texts": ["Text 1", "Text 2"]},
                    "response": {"translations": "Danh sách bản dịch"},
                },
            },
        }
    )


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Translation Server")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/checkpoint_step_440000.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Host to run server on"
    )
    parser.add_argument("--port", type=int, default=5000, help="Port to run server on")

    args = parser.parse_args()

    # Load model trước khi start server
    print("\n" + "=" * 80)
    print("TRANSFORMER EN→VI TRANSLATION SERVER")
    print("=" * 80 + "\n")

    load_model(args.checkpoint)

    print("\n" + "=" * 80)
    print(f"🚀 Starting server at http://{args.host}:{args.port}")
    print("=" * 80 + "\n")

    app.run(host=args.host, port=args.port, debug=False)
