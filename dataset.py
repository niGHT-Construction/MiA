"""Deterministic, local data preparation for MiA's text pretraining experiment."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import json
import random
from .tokenizer import ByteBPE, PAD

@dataclass(frozen=True)
class Record:
    id: str
    group: str
    text: str
    source: str
    license: str

def load_records(path):
    records, ids, texts = [], set(), set()
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"line {n}: object required")
            try:
                r = Record(**obj)
            except TypeError as e:
                raise ValueError(f"line {n}: invalid schema") from e
            if any(not isinstance(v, str) or not v.strip() for v in asdict(r).values()):
                raise ValueError(f"line {n}: every field must be nonempty text")
            normalized = " ".join(r.text.split())
            if r.id in ids or normalized in texts:
                raise ValueError(f"line {n}: duplicate id or text")
            ids.add(r.id); texts.add(normalized)
            records.append(r)
    if not records:
        raise ValueError("empty corpus")
    return records

def split_records(records, seed=42):
    """Group-level split to avoid related documents leaking between partitions."""
    groups = sorted({r.group for r in records})
    if len(groups) < 3:
        raise ValueError("at least three distinct groups required")
    random.Random(seed).shuffle(groups)
    held = max(1, len(groups) // 5)
    assignments = {g: ("test" if i < held else "validation" if i < 2*held else "train")
                   for i, g in enumerate(groups)}
    return {k: sorted((r for r in records if assignments[r.group] == k), key=lambda r:r.id)
            for k in ("train", "validation", "test")}

def windows(ids, length):
    """Non-overlapping prediction targets with one-token boundary overlap."""
    if type(length) is not int or length < 2:
        raise ValueError("context length must be at least 2")
    for start in range(0, len(ids)-1, length):
        segment = ids[start:start+length+1]
        x, y = segment[:-1], segment[1:]
        valid = len(y)
        yield {"input_ids": x + [PAD]*(length-valid),
               "target_ids": y + [PAD]*(length-valid),
               "valid_targets": valid}

def prepare(source, output, seed=42, vocab_size=512, context_length=128):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if type(context_length) is not int or context_length < 2:
        raise ValueError("invalid context length")
    records = load_records(source)
    parts = split_records(records, seed)
    tokenizer = ByteBPE.train((r.text for r in parts["train"]), vocab_size)
    manifest = {"format":"mia-dataset-v1","seed":seed,"context_length":context_length,
                "vocab_size":tokenizer.vocab_size,
                "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                "tokenizer_sha256":hashlib.sha256(tokenizer.dumps().encode()).hexdigest(),
                "splits":{}}
    output.mkdir(parents=True)
    (output/"tokenizer.json").write_text(tokenizer.dumps(),encoding="utf-8")
    for split, docs in parts.items():
        count, valid = 0, 0
        with (output/f"{split}.jsonl").open("w",encoding="utf-8") as f:
            for r in docs:
                for w in windows(tokenizer.encode(r.text,add_special_tokens=True), context_length):
                    f.write(json.dumps({"record_id":r.id,**w},ensure_ascii=False)+"\n")
                    count += 1;valid += w["valid_targets"]
        manifest["splits"][split] = {"documents":len(docs),"windows":count,"targets":valid,
             "groups":sorted({r.group for r in docs}),"record_ids":[r.id for r in docs]}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True);p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--vocab-size",type=int,default=512)
    p.add_argument("--context-length",type=int,default=128)
    a=p.parse_args()
    print(json.dumps(prepare(a.source,a.out,a.seed,a.vocab_size,a.context_length),ensure_ascii=False,indent=2))

if __name__=="__main__":main()
