import json
import tempfile
import unittest
from pathlib import Path
from mia.dataset import load_records, split_records, windows, prepare
from mia.tokenizer import ByteBPE, PAD
import importlib.util

CORPUS=Path(__file__).resolve().parents[1]/"examples"/"seed_corpus.jsonl"

class DatasetTests(unittest.TestCase):
    def test_groups_disjoint_and_deterministic(self):
        rec=load_records(CORPUS);parts=split_records(rec)
        self.assertEqual(parts,split_records(list(reversed(rec))))
        groups=[{r.group for r in rows} for rows in parts.values()]
        self.assertTrue(all(groups))
        for i in range(len(groups)):
            for j in range(i):self.assertFalse(groups[i]&groups[j])
        self.assertEqual(sum(map(len,parts.values())),len(rec))

    def test_window_target_coverage(self):
        ids=[257,1,2,3,4,5,258]
        rows=list(windows(ids,4))
        self.assertEqual([v for w in rows for v in w["target_ids"] if v!=PAD],ids[1:])
        self.assertTrue(all(len(w["input_ids"])==4 for w in rows))
        self.assertEqual(sum(w["valid_targets"] for w in rows),len(ids)-1)

    def test_pipeline_and_no_tokenizer_leak(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"a"
            m=prepare(CORPUS,out,vocab_size=300,context_length=16)
            only=split_records(load_records(CORPUS))["train"]
            self.assertEqual((out/"tokenizer.json").read_text(),ByteBPE.train((r.text for r in only),300).dumps())
            self.assertEqual(sum(x["documents"] for x in m["splits"].values()),36)
            for split,stats in m["splits"].items():
                rows=[json.loads(x) for x in (out/f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows),stats["windows"])
                self.assertEqual(sum(r["valid_targets"] for r in rows),stats["targets"])
                self.assertTrue(all(len(r["target_ids"])==16 for r in rows))
            with self.assertRaises(FileExistsError):prepare(CORPUS,out)

    def test_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.jsonl";first=CORPUS.read_text().splitlines()[0]
            p.write_text(first+"\n"+first+"\n")
            with self.assertRaises(ValueError):load_records(p)

@unittest.skipUnless(importlib.util.find_spec("torch"),"optional PyTorch not installed")
class TrainingTests(unittest.TestCase):
    def test_one_step(self):
        from mia.train import train
        with tempfile.TemporaryDirectory() as d:
            data,out=Path(d)/"data",Path(d)/"run"
            prepare(CORPUS,data,vocab_size=270,context_length=16)
            result=train(data,out,steps=1,batch_size=2)
            self.assertEqual(len(result["history"]),1)
            self.assertTrue((out/"model.pt").is_file())
