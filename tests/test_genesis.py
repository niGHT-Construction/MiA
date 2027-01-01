import importlib.util
import json
from pathlib import Path
import unittest
from mia.config import ModelConfig, MODALITIES

class GenesisTests(unittest.TestCase):
    def test_config_valid(self):
        self.assertEqual(ModelConfig().width % ModelConfig().heads, 0)

    def test_config_invalid(self):
        for options in ({"width": 63}, {"heads": 0}, {"layers": -1}, {"vocab_size": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ModelConfig(**options)

    def test_modalities(self):
        self.assertEqual(set(MODALITIES), {"text", "image", "video", "audio"})

    def test_cases(self):
        cases = json.loads((Path(__file__).resolve().parents[1]/"benchmarks/seed_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertEqual({c["requirement"] for c in cases}, {"R1","R2","R3","R4","R5"})
        self.assertTrue(all(c["prompt"] and c["checks"] for c in cases))

@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_shape_and_causality(self):
        import torch
        from mia.model import MiACore
        core = MiACore(ModelConfig()).eval()
        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[1, 2, 5, 6]])
        m = torch.tensor([[0, 0, 1, 2]])
        with torch.no_grad():
            x, y = core(a, m), core(b, m)
        self.assertEqual(tuple(x.shape), (1, 4, 256))
        torch.testing.assert_close(x[:, :2], y[:, :2])

if __name__ == "__main__":
    unittest.main()
