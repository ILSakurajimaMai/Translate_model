"""
Test Model Script - Transformer English to Vietnamese Translation
Tác giả: Test_model Project
Mô tả: Script để load và test model đã train
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import spacy
import re
from collections import Counter
import argparse
import sys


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
                # Try auto-download, then load again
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
        # Giữ đúng tiền xử lý như bạn đã có
        import re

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
    """Tạo mask để decoder không nhìn thấy future tokens"""
    np_mask = np.triu(np.ones((1, size, size)), k=1).astype("uint8")
    np_mask = torch.from_numpy(np_mask) == 0
    return np_mask.to(device)


def create_masks(src, trg, pad_idx, device):
    """Tạo masks cho source và target"""
    src_mask = (src != pad_idx).unsqueeze(-2)

    if trg is not None:
        trg_mask = (trg != pad_idx).unsqueeze(-2)
        size = trg.size(1)
        np_mask = nopeak_mask(size, device)
        trg_mask = trg_mask & np_mask
    else:
        trg_mask = None

    return src_mask, trg_mask


# ============================================================================
# MODEL LOADING
# ============================================================================
def load_trained_model(checkpoint_path, device=None):
    """
    Load model từ checkpoint

    Args:
        checkpoint_path: Đường dẫn đến file checkpoint
        device: Device để load model (None = auto detect)

    Returns:
        model, src_vocab, trg_vocab, config
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"🔄 Loading checkpoint from {checkpoint_path}...")

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        sys.exit(1)

    # Get config and vocabularies
    config = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    trg_vocab = checkpoint["trg_vocab"]

    print(
        f"✓ Config: {config['d_model']}d model, {config['n_layers']} layers, {config['heads']} heads"
    )
    print(f"✓ Source vocab size: {src_vocab.n_words}")
    print(f"✓ Target vocab size: {trg_vocab.n_words}")

    # Rebuild model
    model = Transformer(
        src_vocab.n_words,
        trg_vocab.n_words,
        config["d_model"],
        config["n_layers"],
        config["heads"],
        config["dropout"],
    )

    # Load weights
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded successfully on {device}")
    print(f"✓ Best validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print(f"✓ Trained epochs: {checkpoint.get('epoch', 'N/A') + 1}")

    return model, src_vocab, trg_vocab, config


# ============================================================================
# TRANSLATION FUNCTION
# ============================================================================
def translate(
    model,
    sentence,
    src_vocab,
    trg_vocab,
    src_tokenizer,
    device,
    max_len=100,
    verbose=False,
    top_k=0,  # 0 = greedy; >0 = top-k sampling (nhẹ)
    temperature=1.0,
):
    model.eval()

    # Tokenize & encode source
    src_tokens = src_tokenizer.tokenize(sentence)
    if verbose:
        print(f"  Source tokens: {src_tokens}")

    src_indices = src_vocab.encode(src_tokens, add_sos_eos=False)
    if len(src_indices) == 0:
        return ""

    src_tensor = torch.tensor(src_indices, dtype=torch.long).unsqueeze(0).to(device)
    src_mask = (src_tensor != src_vocab.word2idx.get("<pad>", 0)).unsqueeze(-2)

    # Encode
    with torch.no_grad():
        e_outputs = model.encoder(src_tensor, src_mask)

    # Decode
    sos_id = trg_vocab.word2idx["<sos>"]
    eos_id = trg_vocab.word2idx["<eos>"]
    unk_id = trg_vocab.word2idx.get("<unk>", None)

    outputs = [sos_id]

    for _ in range(max_len):
        trg_tensor = torch.tensor(outputs, dtype=torch.long).unsqueeze(0).to(device)
        trg_mask = nopeak_mask(trg_tensor.size(1), device)

        with torch.no_grad():
            dec_out = model.decoder(trg_tensor, e_outputs, src_mask, trg_mask)
            logits = model.out(dec_out)  # [1, T, vocab]
            next_logits = logits[:, -1, :]  # [1, vocab]

        # Suppress <unk>
        if unk_id is not None:
            next_logits[0, unk_id] = -1e9

        # Temperature
        if temperature and temperature != 1.0:
            next_logits = next_logits / max(1e-8, float(temperature))

        if top_k and top_k > 0:
            # top-k sampling
            k = min(top_k, next_logits.size(-1))
            topk_vals, topk_idx = torch.topk(next_logits, k, dim=-1)
            probs = torch.softmax(topk_vals, dim=-1)
            next_id = topk_idx[0, torch.multinomial(probs[0], 1).item()].item()
        else:
            # greedy
            next_id = int(torch.argmax(next_logits, dim=-1).item())

        outputs.append(next_id)

        if next_id == eos_id:
            break

    # Decode to tokens
    output_tokens = trg_vocab.decode(outputs)
    if verbose:
        print(f"  Target tokens: {output_tokens}")

    # Remove <sos>/<eos>
    if eos_id in outputs:
        cut = outputs.index(eos_id)
        output_tokens = trg_vocab.decode(outputs[1:cut])
    else:
        output_tokens = trg_vocab.decode(outputs[1:])

    # Simple detok
    translation = " ".join(output_tokens).strip()
    translation = re.sub(r"\s+([,.!?;:])", r"\1", translation)
    return translation


# ============================================================================
# BATCH TRANSLATION
# ============================================================================
def translate_batch(model, sentences, src_vocab, trg_vocab, src_tokenizer, device):
    """Dịch nhiều câu cùng lúc"""
    print("\n" + "=" * 80)
    print("BATCH TRANSLATION")
    print("=" * 80 + "\n")

    for i, sent in enumerate(sentences, 1):
        translation = translate(
            model, sent, src_vocab, trg_vocab, src_tokenizer, device
        )
        print(f"{i}. EN: {sent}")
        print(f"   VI: {translation}")
        print()


# ============================================================================
# INTERACTIVE MODE
# ============================================================================
def interactive_mode(model, src_vocab, trg_vocab, src_tokenizer, device):
    """Chế độ dịch tương tác"""
    print("\n" + "=" * 80)
    print("INTERACTIVE TRANSLATION MODE")
    print("Commands:")
    print("  - Type a sentence to translate")
    print("  - 'quit' or 'exit' or 'q' to exit")
    print("  - 'help' for help")
    print("=" * 80 + "\n")

    while True:
        try:
            sentence = input("EN → VI: ").strip()

            if not sentence:
                continue

            if sentence.lower() in ["quit", "exit", "q"]:
                print("👋 Goodbye!")
                break

            if sentence.lower() == "help":
                print("\nCommands:")
                print("  - Type any English sentence to translate to Vietnamese")
                print("  - 'quit', 'exit', or 'q' to quit")
                print()
                continue

            translation = translate(
                model, sentence, src_vocab, trg_vocab, src_tokenizer, device
            )
            print(f"Translation: {translation}\n")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")


# ============================================================================
# MAIN FUNCTION
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Test Transformer Translation Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/checkpoint_epoch_5.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="interactive",
        choices=["interactive", "batch", "single"],
        help="Translation mode",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        default=None,
        help="Single sentence to translate (for single mode)",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device to use (cuda/cpu)"
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    # Determine device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 80)
    print("TRANSFORMER EN→VI TRANSLATION TEST")
    print("=" * 80 + "\n")

    # Load model
    model, src_vocab, trg_vocab, config = load_trained_model(args.checkpoint, device)

    # Create tokenizer
    src_tokenizer = Tokenizer(config["src_lang"])

    print("\n" + "=" * 80)

    # Run based on mode
    if args.mode == "interactive":
        interactive_mode(model, src_vocab, trg_vocab, src_tokenizer, device)

    elif args.mode == "batch":
        test_sentences = [
            "Hello, how are you?",
            "I love machine learning.",
            "This is a transformer model.",
            "Machine translation is amazing.",
            "Thank you very much.",
            "What is your name?",
            "I am learning Vietnamese.",
            "The weather is nice today.",
            "Artificial intelligence is the future.",
            "I want to travel to Vietnam.",
            "The sky is blue.",
            "She likes apples.",
            "Today is a beautiful day.",
            "My brother studies mathematics at university.",
            "They traveled to Japan for a business conference last month.",
            "Although it was raining heavily, the match continued without interruption.",
            "Global warming poses significant challenges to sustainable development across the world.",
            "The research conducted by the university provides essential insights into human behavior and psychology.",
            "Despite numerous attempts, the engineers failed to resolve the technical difficulties affecting the satellite's communication system.",
            "The profound impact of technological innovation on modern society can be observed in virtually every aspect of our daily lives.",
            "Once upon a time, in a chaotic world, there was a Queen and a grand wizard.",
            'One day, the Queen said to the grand wizard, "I no longer want to witness any conflict. Would you vanquish all conflict and bring peace to my kingdom?"',
            "So the grand wizard spun their magic wand and created an uninteresting-looking gray pill.",
            "Proudly showing it to the Queen, the wizard said-",
        ]
        translate_batch(
            model, test_sentences, src_vocab, trg_vocab, src_tokenizer, device
        )

    elif args.mode == "single":
        if args.sentence is None:
            print("❌ Error: --sentence is required for single mode")
            sys.exit(1)

        print(f"Input: {args.sentence}")
        translation = translate(
            model,
            args.sentence,
            src_vocab,
            trg_vocab,
            src_tokenizer,
            device,
            verbose=args.verbose,
        )
        print(f"Translation: {translation}")

    print("\n" + "=" * 80)
    print("✓ Translation complete!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()


# Bầu trời màu xanh.

# Cô ấy thích táo.

# Hôm nay là một ngày đẹp trời.

# Anh trai tôi học toán tại trường đại học.

# Họ đã đến Nhật Bản dự một hội nghị kinh doanh vào tháng trước.

# Mặc dù trời mưa rất to, trận đấu vẫn tiếp tục mà không bị gián đoạn.

# Sự nóng lên toàn cầu đặt ra những thách thức đáng kể đối với sự phát triển bền vững trên toàn thế giới.

# Nghiên cứu do trường đại học thực hiện cung cấp những hiểu biết thiết yếu về hành vi và tâm lý con người.

# Mặc dù đã thử nhiều lần, các kỹ sư vẫn không thể giải quyết được những khó khăn kỹ thuật ảnh hưởng đến hệ thống liên lạc của vệ tinh.

# Ảnh hưởng sâu sắc của đổi mới công nghệ đối với xã hội hiện đại có thể được quan sát trong hầu hết mọi khía cạnh của cuộc sống hàng ngày của chúng ta.
# Ngày xửa ngày xưa, trong một thế giới đầy hỗn loạn, có một bà nữ hoàng và một phù thủy vĩ đại.
# Vào một ngày nọ, nữ hoàng đã nói với vị phù thủy rằng, "Ta không muốn chứng kiến thêm bất kỳ cuộc xung đột nào nữa. Ngươi có thể dẹp tan mọi xung đột và mang lại hòa bình cho vương quốc của ta không?"
# "Nghe xong, vị phù thủy đã xoay cây đũa phép của mình và tạo ra một viên thuốc màu xám trông trông rất kì lạ.
# Tự hào đưa nó cho Nữ hoàng, vị phù thủy nói-"
