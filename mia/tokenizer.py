"""Local byte-level BPE experiment. No external libraries or API required."""
from collections import Counter
from dataclasses import dataclass
import json

PAD, BOS, EOS, SEP = 256, 257, 258, 259
FIRST_MERGE = 260

def _merge(ids, pair, replacement):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(replacement)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

@dataclass(frozen=True)
class ByteBPE:
    merges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        seen = set()
        for i, pair in enumerate(self.merges):
            limit = FIRST_MERGE + i
            if (not isinstance(pair, tuple) or len(pair) != 2 or
                any(type(x) is not int or not (0 <= x < limit) or PAD <= x <= SEP for x in pair)):
                raise ValueError("invalid merge pair")
            if pair in seen:
                raise ValueError("duplicate merge pair")
            seen.add(pair)

    @property
    def vocab_size(self):
        return FIRST_MERGE + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=512, min_frequency=2):
        if type(vocab_size) is not int or vocab_size < FIRST_MERGE:
            raise ValueError("vocab_size must be >= 260")
        if type(min_frequency) is not int or min_frequency < 2:
            raise ValueError("min_frequency must be >= 2")
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of documents")
        sequences = [list(t.encode("utf-8")) for t in texts]
        merges = []
        while FIRST_MERGE + len(merges) < vocab_size:
            counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
            if not counts:
                break
            pair, count = min(counts.items(), key=lambda x: (-x[1], x[0]))
            if count < min_frequency:
                break
            new_id = FIRST_MERGE + len(merges)
            merges.append(pair)
            sequences = [_merge(seq, pair, new_id) for seq in sequences]
        return cls(tuple(merges))

    def encode(self, text, *, add_special_tokens=False):
        ids = list(text.encode("utf-8"))
        for i, pair in enumerate(self.merges):
            ids = _merge(ids, pair, FIRST_MERGE + i)
        return [BOS, *ids, EOS] if add_special_tokens else ids

    def decode(self, ids, *, skip_special_tokens=True):
        expansions = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            expansions[FIRST_MERGE + i] = expansions[a] + expansions[b]
        chunks = []
        for i in ids:
            if type(i) is not int:
                raise ValueError("token ID must be integer")
            if PAD <= i <= SEP:
                if skip_special_tokens:
                    continue
                raise ValueError("special tokens cannot be decoded as text")
            if i not in expansions:
                raise ValueError(f"unknown token ID: {i}")
            chunks.append(expansions[i])
        return b"".join(chunks).decode("utf-8")

    def dumps(self):
        return json.dumps({"format": "mia-byte-bpe-v1", "merges": self.merges}, separators=(",", ":"))

    @classmethod
    def loads(cls, data):
        obj = json.loads(data)
        if not isinstance(obj, dict) or obj.get("format") != "mia-byte-bpe-v1" or not isinstance(obj.get("merges"), list):
            raise ValueError("invalid tokenizer format")
        for pair in obj["merges"]:
            if not isinstance(pair, list):
                raise ValueError("invalid merge pair")
        return cls(tuple(tuple(pair) for pair in obj["merges"]))
