"""Unit tests for Open Weight Programming (panto.owp)."""
import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from panto.owp import WeightProgram, apply_op


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.fc1 = nn.Linear(8, 8, bias=False)
        self.fc2 = nn.Linear(8, 4, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TestOpenWeightProgramming(unittest.TestCase):
    def test_spectral_truncate_reduces_rank_and_keeps_energy(self):
        m = _TinyNet()
        # Construct rank-2 matrix + tiny noise
        u = torch.randn(8, 2)
        v = torch.randn(2, 8)
        with torch.no_grad():
            m.fc1.weight.copy_(u @ v + 1e-3 * torch.randn(8, 8))
        info = apply_op(m, {"op": "spectral_truncate", "target": "fc1", "energy": 0.99})
        self.assertEqual(info["touched"], 1)
        self.assertLessEqual(info["mean_rank"], 2.0)

    def test_transactional_program_commits_good_step_and_rolls_back_bad_step(self):
        m = _TinyNet()
        target_w = m.fc1.weight.detach().clone() * 0.5

        def gate(mod):
            # Higher is better: negative L2 distance to target_w
            return -float((mod.fc1.weight - target_w).pow(2).sum().item())

        prog = WeightProgram(
            name="test-owp",
            max_drop=0.0,
            steps=[
                {"op": "scale_lora", "target": "fc1", "factor": 0.5},   # exact hit -> commit!
                {"op": "zero_rows", "target": "fc1", "rows": [0, 1, 2]},  # ruins score -> rollback!
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            ledger = os.path.join(td, "owp_ledger.jsonl")
            res = prog.run(m, gate_fn=gate, ledger_path=ledger)
            self.assertEqual(res["committed"], 1)
            self.assertEqual(res["rolled_back"], 1)
            self.assertTrue(res["entries"][0]["kept"])
            self.assertFalse(res["entries"][1]["kept"])
            self.assertAlmostEqual(res["final"], 0.0, places=5)
            self.assertTrue(torch.allclose(m.fc1.weight, target_w, atol=1e-5))
            with open(ledger, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f if x.strip()]
            self.assertEqual(len(lines), 2)

    def test_dare_clamp_and_rank1_patch(self):
        m = _TinyNet()
        info_dare = apply_op(m, {"op": "dare_sparsify", "target": "fc1", "p_drop": 0.25, "seed": 7})
        self.assertEqual(info_dare["touched"], 1)

        info_clamp = apply_op(m, {"op": "clamp_norm", "target": "fc1", "max_norm": 1.0})
        self.assertLessEqual(float(m.fc1.weight.norm().item()), 1.0001)
        self.assertEqual(info_clamp["touched"], 1)

        before = m.fc2.weight.detach().clone()
        info_r1 = apply_op(m, {"op": "rank1_patch", "target": "fc2", "u": [1.0] * 4, "v": [1.0] * 8, "alpha": 0.5})
        self.assertEqual(info_r1["touched"], 1)
        self.assertTrue(torch.allclose(m.fc2.weight - before, torch.full((4, 8), 0.5), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
