"""Unit tests for panto.curriculum (Papers 107 & 109)."""
import unittest

import torch

from panto.curriculum import (
    AdaptiveLoopHalting,
    abstention_margin_loss,
    bifurcate_by_entropy,
    sequence_entropy,
)


class TestCurriculumAndHalting(unittest.TestCase):
    def test_sequence_entropy_bounds(self):
        # Uniform logits -> entropy ~ 1.0; peaked logits -> entropy ~ 0.0
        B, T, V = 2, 4, 16
        logits = torch.zeros(B, T, V)
        logits[1, :, 3] = 20.0
        ent = sequence_entropy(logits)
        self.assertGreater(float(ent[0]), 0.99)
        self.assertLess(float(ent[1]), 0.01)

    def test_bifurcate_by_entropy_splits_anchor_and_boundary(self):
        rows = [{"id": f"r{i}"} for i in range(10)]
        entropies = [0.05, 0.10, 0.85, 0.20, 0.92, 0.15, 0.70, 0.08, 0.30, 0.60]
        res = bifurcate_by_entropy(rows, entropies, boundary_frac=0.3)
        self.assertEqual(len(res["boundary"]), 3)
        self.assertEqual(len(res["anchor"]), 7)
        bound_ids = {r["id"] for r in res["boundary"]}
        self.assertEqual(bound_ids, {"r2", "r4", "r6"})
        self.assertTrue(all(r["_curriculum"] == "boundary" for r in res["boundary"]))
        self.assertTrue(all(r["_curriculum"] == "anchor" for r in res["anchor"]))

    def test_abstention_margin_loss_optimizes_margin(self):
        torch.manual_seed(0)
        pos_logits = torch.zeros(2, 3, 8, requires_grad=True)
        neg_logits = torch.zeros(2, 3, 8, requires_grad=True)
        pos_labels = torch.tensor([[1, 2, 3], [0, 1, 2]])
        neg_labels = torch.tensor([[4, 5, 6], [3, 4, 5]])

        opt = torch.optim.SGD([pos_logits, neg_logits], lr=1.0)
        loss0, m0 = abstention_margin_loss(pos_logits, pos_labels, neg_logits, neg_labels, beta=2.0, gamma=0.5)
        for _ in range(15):
            opt.zero_grad()
            loss, _ = abstention_margin_loss(pos_logits, pos_labels, neg_logits, neg_labels, beta=2.0, gamma=0.5)
            loss.backward()
            opt.step()
        loss1, m1 = abstention_margin_loss(pos_logits, pos_labels, neg_logits, neg_labels, beta=2.0, gamma=0.5)
        self.assertLess(float(loss1), float(loss0))
        self.assertGreater(m1["mean_margin"], m0["mean_margin"])
        self.assertEqual(m1["pos_beats_neg_frac"], 1.0)

    def test_adaptive_loop_halting_exits_early_when_confident_and_continues_when_uncertain(self):
        ctrl = AdaptiveLoopHalting(min_loops=1, max_loops=4, entropy_threshold=0.25, min_margin=0.4)
        peaked = torch.tensor([8.0, 0.0, 0.0, 0.0, 0.0])
        flat = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6])

        halted1, info1 = ctrl.should_halt(peaked, loop_idx=1)
        self.assertTrue(halted1)
        self.assertTrue(info1["confident"])

        halted2, info2 = ctrl.should_halt(flat, loop_idx=1)
        self.assertFalse(halted2)
        self.assertFalse(info2["confident"])

        # At max_loops=4 it must halt even if still uncertain
        halted4, _ = ctrl.should_halt(flat, loop_idx=4)
        self.assertTrue(halted4)


if __name__ == "__main__":
    unittest.main()
