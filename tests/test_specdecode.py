"""Unit tests for panto.specdecode (Paper 111)."""
import unittest

import torch

from panto.specdecode import (
    AdaptiveDraftController,
    project_pruned_draft_probs,
    verify_draft_tokens,
)


class TestSpecDecode(unittest.TestCase):
    def test_exact_match_accepts_all_plus_bonus_token(self):
        # When draft == target, acceptance prob is 1.0 for every token -> emits gamma + 1 tokens.
        p = torch.tensor([
            [0.05, 0.85, 0.05, 0.05],
            [0.05, 0.05, 0.85, 0.05],
            [0.05, 0.05, 0.05, 0.85],
            [0.90, 0.04, 0.03, 0.03],
        ])
        gen = torch.Generator().manual_seed(42)
        emitted, accepted = verify_draft_tokens([1, 2, 3], p[:3], p, generator=gen)
        self.assertEqual(accepted, 3)
        self.assertEqual(len(emitted), 4)
        self.assertEqual(emitted[:3], [1, 2, 3])

    def test_rejection_sampling_preserves_exact_target_distribution(self):
        # Statistical test: 1-step speculative sampling from mismatched q -> p matches p within 2%.
        q = torch.tensor([[0.70, 0.20, 0.05, 0.05]])
        p = torch.tensor([
            [0.10, 0.30, 0.40, 0.20],
            [0.25, 0.25, 0.25, 0.25],
        ])
        gen = torch.Generator().manual_seed(123)
        counts = torch.zeros(4)
        N = 4000
        for _ in range(N):
            d = int(torch.multinomial(q[0], 1, generator=gen).item())
            emitted, _ = verify_draft_tokens([d], q, p, generator=gen)
            counts[emitted[0]] += 1
        emp = counts / N
        max_err = float((emp - p[0]).abs().max().item())
        self.assertLess(max_err, 0.025, f"empirical {emp.tolist()} deviated from target {p[0].tolist()}")

    def test_project_pruned_draft_probs_maps_subset_into_full_vocab(self):
        sub = torch.tensor([[0.2, 0.8], [0.5, 0.5]])
        full = project_pruned_draft_probs(sub, [3, 7], full_vocab_size=10)
        self.assertEqual(tuple(full.shape), (2, 10))
        self.assertAlmostEqual(float(full[0, 3]), 0.2, places=6)
        self.assertAlmostEqual(float(full[0, 7]), 0.8, places=6)
        self.assertAlmostEqual(float(full.sum()), 2.0, places=6)

    def test_adaptive_draft_controller_scales_gamma_with_entropy_and_acceptance(self):
        ctrl = AdaptiveDraftController(init_gamma=4, min_gamma=1, max_gamma=10)
        for _ in range(5):
            ctrl.observe(drafted=4, accepted=4, mean_draft_entropy=0.10)
        self.assertGreater(ctrl.gamma, 4)

        high = ctrl.gamma
        for _ in range(4):
            ctrl.observe(drafted=high, accepted=1, mean_draft_entropy=0.80)
        self.assertLess(ctrl.gamma, high)
        self.assertGreaterEqual(ctrl.gamma, 1)


if __name__ == "__main__":
    unittest.main()
