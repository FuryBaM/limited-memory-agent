"""Lossless pure-Python byte-level BPE tokenizer for MaraVoiceLM (V32).

Zero external dependencies: raw UTF-8 bytes occupy IDs 0..255, special tokens
occupy 256..263, and learned BPE merges start at 264. Guarantees identical
encode/decode in training and CPU/GPU inference without transformers/tokenizers.
"""
from collections import Counter
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import re

SPECIAL_TOKENS = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|mara|>",
    "<|think|>",
    "<|speak|>",
)
BASE_VOCAB = 256
FIRST_MERGE_ID = BASE_VOCAB + len(SPECIAL_TOKENS)
_SPECIAL_MAP = {tok: BASE_VOCAB + i for i, tok in enumerate(SPECIAL_TOKENS)}
_SPECIAL_ID_SET = set(_SPECIAL_MAP.values())
_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))
_PRETOK_RE = re.compile(r" ?[^\s\W\d_]+| ?\d+| ?[^\s\w]+|\s+")


def _apply_merge_to_seq(seq: list[int], a: int, b: int, new_id: int) -> list[int]:
    out = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


@dataclass
class _TokStats:
    pass


class MaraByteTokenizer:
    def __init__(self, merges: list[tuple[int, int]] = (), *, vocab_size: int = 16384):
        self.merges: list[tuple[int, int]] = [tuple(m) for m in merges]
        self.vocab_size = max(FIRST_MERGE_ID + len(self.merges), int(vocab_size))
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: FIRST_MERGE_ID + i for i, pair in enumerate(self.merges)
        }
        # Decode table: token_id -> bytes
        self._id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB)}
        for i, (a, b) in enumerate(self.merges):
            self._id_to_bytes[FIRST_MERGE_ID + i] = self._id_to_bytes[a] + self._id_to_bytes[b]

        self.pad_token = "<|pad|>"
        self.bos_token = "<|bos|>"
        self.eos_token = "<|eos|>"
        self.pad_token_id = _SPECIAL_MAP["<|pad|>"]
        self.bos_token_id = _SPECIAL_MAP["<|bos|>"]
        self.eos_token_id = _SPECIAL_MAP["<|eos|>"]
        self.think_token_id = _SPECIAL_MAP["<|think|>"]
        self.speak_token_id = _SPECIAL_MAP["<|speak|>"]
        self.chat_template = "mara_v32"

    @classmethod
    def train_from_texts(
        cls,
        texts,
        *,
        vocab_size: int = 16384,
        min_freq: int = 2,
        max_chars: int = 20_000_000,
    ) -> "MaraByteTokenizer":
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}")
        word_counts: Counter[bytes] = Counter()
        consumed = 0
        for text in texts:
            if not text:
                continue
            rem = max_chars - consumed
            if rem <= 0:
                break
            chunk = text[:rem]
            consumed += len(chunk)
            for piece in _PRETOK_RE.findall(chunk):
                b = piece.encode("utf-8")
                if b:
                    word_counts[b] += 1

        seqs: list[list[int]] = []
        freqs: list[int] = []
        for b, cnt in word_counts.items():
            if len(b) >= 2:
                seqs.append(list(b))
                freqs.append(cnt)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = {}
        for wid, seq in enumerate(seqs):
            f = freqs[wid]
            for j in range(len(seq) - 1):
                pair = (seq[j], seq[j + 1])
                pair_counts[pair] += f
                s = pair_words.get(pair)
                if s is None:
                    pair_words[pair] = {wid}
                else:
                    s.add(wid)

        heap = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_freq]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        target_merges = vocab_size - FIRST_MERGE_ID

        while heap and len(merges) < target_merges:
            neg_cnt, pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(pair, 0)
            if cur_cnt < min_freq or cur_cnt != -neg_cnt:
                continue
            new_id = FIRST_MERGE_ID + len(merges)
            merges.append(pair)
            a, b = pair
            affected = list(pair_words.pop(pair, ()))
            pair_counts[pair] = 0
            touched: set[tuple[int, int]] = set()
            for wid in affected:
                old_seq = seqs[wid]
                if len(old_seq) < 2:
                    continue
                new_seq = _apply_merge_to_seq(old_seq, a, b, new_id)
                if len(new_seq) == len(old_seq):
                    continue
                f = freqs[wid]
                for j in range(len(old_seq) - 1):
                    op = (old_seq[j], old_seq[j + 1])
                    if op != pair:
                        pair_counts[op] -= f
                        touched.add(op)
                seqs[wid] = new_seq
                for j in range(len(new_seq) - 1):
                    np = (new_seq[j], new_seq[j + 1])
                    pair_counts[np] += f
                    s = pair_words.get(np)
                    if s is None:
                        pair_words[np] = {wid}
                    else:
                        s.add(wid)
                    touched.add(np)
            for p in touched:
                c = pair_counts.get(p, 0)
                if c >= min_freq:
                    heapq.heappush(heap, (-c, p))

        return cls(merges, vocab_size=vocab_size)

    def _encode_piece(self, piece: str) -> list[int]:
        ids = list(piece.encode("utf-8"))
        if len(ids) < 2 or not self.merge_ranks:
            return ids
        ranks = self.merge_ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            ids = _apply_merge_to_seq(ids, best_pair[0], best_pair[1], best_rank)
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        pos = 0
        for m in _SPECIAL_RE.finditer(text):
            if m.start() > pos:
                for piece in _PRETOK_RE.findall(text[pos : m.start()]):
                    out.extend(self._encode_piece(piece))
            out.append(_SPECIAL_MAP[m.group(0)])
            pos = m.end()
        if pos < len(text):
            for piece in _PRETOK_RE.findall(text[pos:]):
                out.extend(self._encode_piece(piece))
        return out

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            t = int(tid)
            if t in _SPECIAL_ID_SET:
                if not skip_special_tokens:
                    buf.extend(SPECIAL_TOKENS[t - BASE_VOCAB].encode("utf-8"))
                continue
            chunk = self._id_to_bytes.get(t)
            if chunk is not None:
                buf.extend(chunk)
        return buf.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ):
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = str(msg.get("content", "")).strip()
            if role == "system":
                parts.append(f"<|system|>{content}<|eos|>\n")
            elif role == "assistant":
                parts.append(f"<|mara|>{content}<|eos|>\n")
            else:
                parts.append(f"<|user|>{content}<|eos|>\n")
        if add_generation_prompt:
            parts.append("<|mara|>")
        rendered = "".join(parts)
        return self.encode(rendered) if tokenize else rendered

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 32,
            "vocab_size": self.vocab_size,
            "special_tokens": list(SPECIAL_TOKENS),
            "merges": [[a, b] for a, b in self.merges],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path) -> "MaraByteTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 32:
            raise ValueError("unsupported MaraByteTokenizer version")
        return cls(
            merges=[(int(a), int(b)) for a, b in payload["merges"]],
            vocab_size=int(payload["vocab_size"]),
        )
