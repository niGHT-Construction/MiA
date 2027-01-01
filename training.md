# MiA v0.0.3 — Training data pipeline

This milestone prepares the first reproducible tiny-text experiment. It is not
a usable creative AI model.

## Local data preparation (Python 3.10+, no dependencies)
```sh
python -m mia.dataset --source examples/seed_corpus.jsonl --out outputs/prepared
python -m unittest discover -s tests -v
```

Output: tokenizer.json, train.jsonl, validation.jsonl, test.jsonl, manifest.json.
The source must have nonempty id, group, text, source and license fields.
Exact duplicate IDs/text (after whitespace normalization) are rejected.
Related records sharing a group stay in the same split. Tokenizer learns only
from train, not validation or test. Padding targets are ignored during loss
calculation. Manifest records source/tokenizer hashes, seed, split IDs and counts.
Source metadata is not automatic license verification; check rights before using
external data. Near-duplicate detection and large-scale streaming are future work.

## Optional Transformer smoke training
Install compatible PyTorch using the official local-install instructions:
https://pytorch.org/get-started/locally/

```sh
python -m mia.train --data outputs/prepared --out outputs/smoke --steps 100
```

The CPU default is deliberately small. The trainer uses next-token prediction
with causal attention and AdamW, records initial and periodic validation loss,
and writes model.pt, tokenizer.json and report.json. The test split is not
evaluated during development. Reproducibility is best-effort across platforms.
Never load untrusted checkpoints. This step has not been run in the current
development environment because PyTorch is absent; the one-step test is optional.

The 36 synthetic documents are a pipeline fixture, not a substantive language
or multimodal training corpus. No external or private creative material is included.
The stated project-intended license metadata must be confirmed before distribution.

## Verified preparation run (Genesis v0.0.3)
Seed 42, vocabulary 512, context 128:
- Train: 24 documents, 24 windows, 965 valid next-token targets.
- Validation: 6 documents, 6 windows, 320 targets.
- Test: 6 documents, 6 windows, 289 targets.
- Test suite: 15 passed, 2 optional PyTorch tests skipped.
