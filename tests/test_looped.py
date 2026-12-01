"""Unit tests for panto.looped. CPU only; torch tests skip if torch is not installed."""
import unittest

from panto.looped import LoopCurriculum

try:
    import torch
    import torch.nn as nn
except ImportError:          # pragma: no cover
    torch = nn = None


class TestLoopCurriculum(unittest.TestCase):
    def test_curriculum_progression(self):
        cur = LoopCurriculum(max_loops=4, threshold=0.9, window=5)
        self.assertEqual(cur.active_loops, 1)

        # Below threshold: never advances even after window is full
        for _ in range(10):
            self.assertEqual(cur.record(0.85), 1)

        # Rolling window now holds [0.85]*5; two 0.95s give mean 0.89 (<0.9), third gives 0.91 (>=0.9)
        self.assertEqual(cur.record(0.95), 1)
        self.assertEqual(cur.record(0.95), 1)
        self.assertEqual(cur.record(0.95), 2)

        # Advance to 3 and 4
        for expected in (3, 4):
            for _ in range(4):
                self.assertEqual(cur.record(0.92), expected - 1)
            self.assertEqual(cur.record(0.92), expected)

        # Stays capped at max_loops
        for _ in range(10):
            self.assertEqual(cur.record(1.0), 4)

    def test_reset_and_validation(self):
        cur = LoopCurriculum(max_loops=3, threshold=0.8, window=2)
        cur.record(0.9)
        self.assertEqual(cur.record(0.9), 2)
        cur.reset()
        self.assertEqual(cur.active_loops, 1)
        self.assertEqual(cur.mean_acc, 0.0)
        with self.assertRaises(ValueError):
            LoopCurriculum(max_loops=0)
        with self.assertRaises(ValueError):
            LoopCurriculum(max_loops=2, window=0)


class _ResMLP(nn.Module if nn else object):
    def __init__(self, d=16):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


class _TupleLayer(nn.Module if nn else object):
    def __init__(self, d=16):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return (x + 0.1 * torch.tanh(self.lin(x)), None)


@unittest.skipIf(torch is None, "torch is not installed")
class TestLoopedBandTorch(unittest.TestCase):
    def test_identity_at_init(self):
        from panto.looped import LoopedBand
        torch.manual_seed(0)
        layers = nn.ModuleList([_ResMLP(16), _ResMLP(16)])
        x = torch.randn(8, 16)
        ref = layers[1](layers[0](x))

        for rank in (0, 4):
            band = LoopedBand(layers, max_loops=4, gate_init=0.0, loop_lora_rank=rank, hidden_size=16)
            for n in (1, 2, 4, 6):
                out = band(x, n_loops=n)
                self.assertTrue(torch.allclose(out, ref, atol=1e-6), f"mismatch for rank={rank}, n_loops={n}")
                outs = band(x, n_loops=n, return_all=True)
                self.assertEqual(len(outs), n)
                for h in outs:
                    self.assertTrue(torch.allclose(h, ref, atol=1e-6))

    def test_gradients_flow_to_gates_and_layers(self):
        from panto.looped import LoopedBand, loop_loss
        torch.manual_seed(1)
        layers = nn.ModuleList([_ResMLP(16)])
        band = LoopedBand(layers, max_loops=3, gate_init=0.0, loop_lora_rank=4, hidden_size=16)
        x = torch.randn(12, 16)
        targets = [torch.randn(12, 16) for _ in range(3)]

        outs = band(x, n_loops=3, return_all=True)
        loss = loop_loss(outs, targets)
        loss.backward()

        self.assertIsNotNone(band.gates.grad)
        self.assertGreater(float(band.gates.grad.abs().sum()), 0.0)
        layer_grad_norm = sum(float(p.grad.abs().sum()) for p in band.layers.parameters() if p.grad is not None)
        self.assertGreater(layer_grad_norm, 0.0)

        # After one optimizer step opening the gates, LoopLoRA receives gradients too
        with torch.no_grad():
            band.gates.add_(0.2)
        band.zero_grad()
        outs = band(x, n_loops=3, return_all=True)
        loop_loss(outs, targets).backward()
        lora_b_grad = sum(float(l.B.weight.grad.abs().sum()) for l in band.loop_loras if l.B.weight.grad is not None)
        self.assertGreater(lora_b_grad, 0.0)

    def test_loop_loss_modes(self):
        from panto.looped import loop_loss
        torch.manual_seed(2)
        outs = [torch.randn(4, 5), torch.randn(4, 5)]
        # Broadcast single float target (MSE)
        tgt_f = torch.randn(4, 5)
        l1 = loop_loss(outs, tgt_f)
        expected = 0.5 * (nn.functional.mse_loss(outs[0], tgt_f) + nn.functional.mse_loss(outs[1], tgt_f))
        self.assertTrue(torch.allclose(l1, expected, atol=1e-6))
        # Integer target (cross-entropy) with truncated target list
        tgt_c = [torch.randint(0, 5, (4,)) for _ in range(4)]
        l2 = loop_loss(outs, tgt_c)
        expected_ce = 0.5 * (nn.functional.cross_entropy(outs[0], tgt_c[0]) + nn.functional.cross_entropy(outs[1], tgt_c[1]))
        self.assertTrue(torch.allclose(l2, expected_ce, atol=1e-6))

    def test_loop_gate_stats_and_tuple_layers(self):
        from panto.looped import LoopedBand, loop_gate_stats
        torch.manual_seed(3)

        class _Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.mid = LoopedBand([_TupleLayer(8)], max_loops=3, gate_init=0.0)
                self.top = LoopedBand([_ResMLP(8)], max_loops=2, gate_init=0.25)

        m = _Wrapper()
        with torch.no_grad():
            m.mid.gates.copy_(torch.tensor([0.125, -0.5]))
        stats = loop_gate_stats(m)
        self.assertEqual(stats, {"mid": [0.125, -0.5], "top": [0.25]})
        self.assertEqual(loop_gate_stats(m.mid), {"root": [0.125, -0.5]})

        # Tuple-returning layers work cleanly
        out = m.mid(torch.randn(4, 8), n_loops=3)
        self.assertEqual(out.shape, (4, 8))

    def test_loop_lora_zero_init_and_validation(self):
        from panto.looped import LoopLoRA, LoopedBand
        lora = LoopLoRA(8, 8, r=4, alpha=8.0)
        x = torch.randn(5, 8)
        self.assertTrue(torch.allclose(lora(x), torch.zeros_like(x), atol=1e-7))
        with self.assertRaises(ValueError):
            LoopedBand([_ResMLP(8)], max_loops=2, loop_lora_rank=4, hidden_size=None)

    def test_wrap_model_band_identity_and_weightmap(self):
        import tempfile
        from panto.looped import loop_gate_stats, wrap_model_band
        from panto.weightmap import WeightMapper
        from tests.test_weightmap import _Toy
        torch.manual_seed(0)
        m = _Toy(d=8, r=2, n=4)
        x = torch.randn(4, 8)
        with torch.no_grad():
            y0 = m(x).clone()
        wrap_model_band(m, 1, 2, max_loops=3, loop_lora_rank=0)
        with torch.no_grad():
            y1 = m(x)
        self.assertTrue(torch.allclose(y0, y1, atol=1e-6))
        self.assertEqual(len(loop_gate_stats(m)), 1)
        with tempfile.TemporaryDirectory() as d:
            wm = WeightMapper(m, d, every=1)
            snap = wm.snapshot(1)
            self.assertIn("loop_gates", snap)


if __name__ == "__main__":
    unittest.main()
