"""Unit tests for Panto vocabulary pruning & soft-label distillation."""
import json
import os
import tempfile
import unittest

import torch

from panto.distill import remap_soft_labels, rewrite_fast_tokenizer, select_keep_ids, slice_model_vocab
from panto.train import _kl_chunk


class FakeTok:
    def __init__(self, size=500):
        self._vocab = {f"t{i}": i for i in range(size)}
        self._vocab["<|eos|>"] = size - 1
        self.all_special_ids = [size - 1]

    def __len__(self):
        return len(self._vocab)

    def get_vocab(self):
        return self._vocab

    def encode(self, text, add_special_tokens=False):
        return [int(w) for w in text.split() if w.isdigit()]


class FakeLM(torch.nn.Module):
    def __init__(self, vocab=100, dim=16, tied=False):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        if tied:
            self.head.weight = self.emb.weight
        self.config = type("Cfg", (), {"vocab_size": vocab})()

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, m):
        self.emb = m

    def get_output_embeddings(self):
        return self.head

    def set_output_embeddings(self, m):
        self.head = m


class TestDistill(unittest.TestCase):
    def test_select_keep_ids_preserves_special_bytes_and_frequent(self):
        tok = FakeTok(500)
        keep = select_keep_ids(tok, ["410 410 410 420 420"], target_vocab=270, keep_ascii=False)
        self.assertEqual(len(keep), 270)
        self.assertIn(499, keep)  # special token
        self.assertIn(0, keep)    # byte fallback
        self.assertIn(255, keep)  # byte fallback
        self.assertIn(410, keep)  # top domain token
        self.assertIn(420, keep)  # second domain token

    def test_slice_model_vocab_untied_and_tied(self):
        for tied in (False, True):
            m = FakeLM(vocab=100, dim=8, tied=tied)
            orig_row = m.emb.weight[42].clone()
            keep = [0, 5, 42, 99]
            slice_model_vocab(m, keep)
            self.assertEqual(m.config.vocab_size, 4)
            self.assertEqual(m.emb.weight.shape, (4, 8))
            self.assertEqual(m.head.weight.shape, (4, 8))
            self.assertTrue(torch.allclose(m.emb.weight[2], orig_row))
            if tied:
                self.assertEqual(m.emb.weight.data_ptr(), m.head.weight.data_ptr())

    def test_rewrite_fast_tokenizer_filters_merges_and_remaps(self):
        with tempfile.TemporaryDirectory() as d:
            tj = os.path.join(d, "tokenizer.json")
            data = {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3, "bc": 4},
                    "merges": ["a b", "b c"],
                },
                "added_tokens": [{"id": 0, "content": "a"}, {"id": 3, "content": "c"}],
            }
            json.dump(data, open(tj, "w"))
            ok = rewrite_fast_tokenizer(d, [0, 1, 2], {0: 0, 1: 1, 2: 2})
            self.assertTrue(ok)
            out = json.load(open(tj))
            self.assertEqual(set(out["model"]["vocab"].keys()), {"a", "b", "ab"})
            self.assertEqual(out["model"]["merges"], ["a b"])
            self.assertEqual(len(out["added_tokens"]), 1)

    def test_remap_soft_labels_projects_and_renormalizes(self):
        soft = {
            "r1": {
                "ids": [10, 20],
                "topk_idx": torch.tensor([[10, 99, 20], [99, 88, 77]]),
                "topk_logp": torch.tensor([[-0.2, -1.5, -2.0], [-0.1, -2.0, -3.0]]),
            }
        }
        mapped = remap_soft_labels(soft, {10: 1, 20: 2}, fallback_id=0)
        self.assertEqual(mapped["r1"]["ids"], [1, 2])
        # Row 0 kept 10->1 and 20->2; probabilities over kept entries must sum to 1
        probs0 = torch.exp(mapped["r1"]["topk_logp"][0, :2])
        self.assertAlmostEqual(float(probs0.sum()), 1.0, places=4)
        self.assertEqual(int(mapped["r1"]["topk_idx"][0, 0]), 1)
        self.assertEqual(int(mapped["r1"]["topk_idx"][0, 1]), 2)
        # Row 1 had no kept teacher tokens -> falls back to target id 2 with prob 1.0
        self.assertEqual(int(mapped["r1"]["topk_idx"][1, 0]), 2)
        self.assertAlmostEqual(float(torch.exp(mapped["r1"]["topk_logp"][1, 0])), 1.0, places=4)

    def test_kl_chunk_temperature_scaling(self):
        head = torch.nn.Linear(8, 16, bias=False)
        h = torch.randn(4, 8)
        tix = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
        tlp = torch.tensor([[-0.2, -1.7]] * 4)
        l1 = _kl_chunk(head, h, tix, tlp, temp=1.0)
        l2 = _kl_chunk(head, h, tix, tlp, temp=2.0)
        self.assertTrue(torch.isfinite(l1) and torch.isfinite(l2))
        self.assertGreater(float(l1), 0.0)
        self.assertGreater(float(l2), 0.0)


if __name__ == "__main__":
    unittest.main()
