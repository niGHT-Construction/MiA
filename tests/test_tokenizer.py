import unittest
from mia.config import ModelConfig
from mia.tokenizer import ByteBPE, BOS, EOS

class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self.corpus = ["MiA 理解文字。", "MiA 理解圖像。", "MiA 理解文字。", "資料調度與創作。"]
        self.t = ByteBPE.train(self.corpus, vocab_size=300)

    def test_roundtrip(self):
        for text in ("", "繁體中文 and English", "🧠🎬𠮷", "a\n\t b", "MiA 理解文字。"):
            self.assertEqual(self.t.decode(self.t.encode(text)), text)

    def test_specials(self):
        ids = self.t.encode("MiA", add_special_tokens=True)
        self.assertEqual((ids[0], ids[-1]), (BOS, EOS))
        self.assertEqual(self.t.decode(ids), "MiA")

    def test_compression(self):
        text = self.corpus[0]
        self.assertLess(len(self.t.encode(text)), len(text.encode("utf-8")))

    def test_deterministic(self):
        self.assertEqual(self.t.dumps(), ByteBPE.train(self.corpus, vocab_size=300).dumps())

    def test_serialization(self):
        other = ByteBPE.loads(self.t.dumps())
        self.assertEqual(other.encode(self.corpus[0]), self.t.encode(self.corpus[0]))

    def test_model_compatibility(self):
        config = ModelConfig(vocab_size=self.t.vocab_size)
        self.assertTrue(all(0 <= i < config.vocab_size for i in self.t.encode("創作", add_special_tokens=True)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ByteBPE(((256, 1),))
        with self.assertRaises(ValueError):
            self.t.decode([-1])
        with self.assertRaises(ValueError):
            ByteBPE.train(self.corpus, vocab_size=259)
