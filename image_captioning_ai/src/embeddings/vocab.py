"""Manual word-level vocabulary for CNN-LSTM / attention-LSTM decoders.

Transformer-based models (ViT-GPT2, CLIP-GPT2, BLIP, BLIP-2) do not use this
class -- they rely on subword tokenizers from `tokenizer_utils.py` instead.
This vocabulary exists specifically for the two architectures that own an
`nn.Embedding` table trained from scratch (or initialized from Word2Vec /
GloVe / FastText).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, List

PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN = "<pad>", "<start>", "<end>", "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]
PAD_IDX, START_IDX, END_IDX, UNK_IDX = 0, 1, 2, 3


class Vocabulary:
    """Word <-> integer-id mapping built from a caption corpus.

    Captions passed in are expected to already be cleaned via
    `datasets.preprocessing.clean_caption(text, mode="word_level")` so that
    tokenization here is a trivial whitespace split.
    """

    def __init__(self) -> None:
        self.word2idx = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.idx2word = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.word_freq: Counter = Counter()

    def __len__(self) -> int:
        return len(self.word2idx)

    @classmethod
    def build_from_captions(cls, captions: Iterable[str], min_freq: int = 5) -> "Vocabulary":
        vocab = cls()
        freq: Counter = Counter()
        for caption in captions:
            freq.update(caption.split())
        vocab.word_freq = freq

        next_idx = len(SPECIAL_TOKENS)
        for word, count in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
            if count >= min_freq and word not in vocab.word2idx:
                vocab.word2idx[word] = next_idx
                vocab.idx2word[next_idx] = word
                next_idx += 1
        return vocab

    def tokenize(self, caption: str) -> List[str]:
        return caption.split()

    def numericalize(self, caption: str, max_len: int, add_special_tokens: bool = True) -> List[int]:
        """Convert a cleaned caption string into a fixed-length id sequence.

        Layout when `add_special_tokens=True`: <start> w1 w2 ... <end> <pad>...
        truncated so the sequence (including <start>/<end>) never exceeds `max_len`.
        """
        tokens = self.tokenize(caption)
        ids = [self.word2idx.get(tok, UNK_IDX) for tok in tokens]

        if add_special_tokens:
            budget = max_len - 2
            ids = ids[:budget]
            ids = [START_IDX] + ids + [END_IDX]
        else:
            ids = ids[:max_len]

        if len(ids) < max_len:
            ids = ids + [PAD_IDX] * (max_len - len(ids))
        return ids

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> str:
        words = []
        for idx in ids:
            idx = int(idx)
            if strip_special and idx in (PAD_IDX, START_IDX, END_IDX):
                if idx == END_IDX:
                    break
                continue
            words.append(self.idx2word.get(idx, UNK_TOKEN))
        return " ".join(words)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "word_freq": dict(self.word_freq)}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls()
        vocab.word2idx = {k: int(v) for k, v in data["word2idx"].items()}
        vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
        vocab.word_freq = Counter(data.get("word_freq", {}))
        return vocab
