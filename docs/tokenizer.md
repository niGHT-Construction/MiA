# MiA Tokenizer — v0.0.2 experiment

This is a local, dependency-free byte-level BPE experiment. UTF-8 bytes form the
base vocabulary (0–255). IDs 256–259 are reserved for PAD, BOS, EOS and SEP.
Learned merges start at 260. The tokenizer can round-trip Unicode including
Traditional Chinese, English and emoji; this does not establish semantic
understanding or reasoning ability.

## Run
From the repository root:
```sh
python -m unittest discover -s tests -v
```
```python
from mia.tokenizer import ByteBPE
from mia.config import ModelConfig
corpus = ["MiA 理解文字。", "MiA 理解文字。", "MiA supports creation."]
tokenizer = ByteBPE.train(corpus, vocab_size=300)
ids = tokenizer.encode("MiA 理解文字。", add_special_tokens=True)
assert tokenizer.decode(ids) == "MiA 理解文字。"
config = ModelConfig(vocab_size=tokenizer.vocab_size)
```

Use the actual tokenizer vocabulary size when creating a core model. The
Genesis default vocabulary of 256 is not compatible with the reserved IDs.
No text model or model weights have been trained by this change.

## Limitations and next steps
The trainer uses a simple repeated corpus scan, intended only for small research
fixtures. It is not a production tokenizer trainer; no external corpus has
been downloaded. Special tokens are inserted explicitly, not parsed from user
text. Future modality-specific encoders may require independent ID ranges or
a different shared representation. Establish licensed corpus provenance,
held-out segmentation and compression comparisons, and reproducible training
before deciding on the production tokenizer.
