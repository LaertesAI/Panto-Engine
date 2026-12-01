"""Tests of panto.adaptive: plateau early stop and stability LR. Pure python tests run without torch; the torch toy
training test skips without torch."""
import os
import tempfile
import unittest

from panto.adaptive import PlateauStopper, StabilityLR

try:
    import torch
except ImportError:          # pragma: no cover
    torch = None


def _snap(step, norm, grad, cos=0.95, n_mod=2):
    """n_mod modules sharing the total norm and gradient equally (totals are norm and grad)."""
    each_n, each_g = norm / n_mod ** 0.5, grad / n_mod ** 0.5
    return {"step": step, "loss": None,
            "modules": {f"L{i}.q_proj": dict(norm=each_n, grad=each_g, cos=cos) for i in range(n_mod)}}


class TestPlateauStopper(unittest.TestCase):
    def test_stops_on_plateau(self):
        st = PlateauStopper(window=3, rel_growth=0.02, grad_drop=0.3, min_frac=0.3)
        norms = [1.0, 2.0, 2.8, 3.0, 3.01, 3.02, 3.03]
        grads = [5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0]
        out = [st.update(_snap(10 * (i + 1), n, g), total_steps=100) for i, (n, g) in enumerate(zip(norms, grads))]
        # step 60: 3.02 vs 2.8 is +7.9 % (no); step 70: 3.03 vs 3.0 is +1 % and grad 1 < 0.3 * 5 (yes)
        self.assertEqual(out, [False] * 6 + [True])
        self.assertEqual(st.stopped_at, 70)
        self.assertIn("grew", st.reason)

    def test_no_stop_while_growing(self):
        st = PlateauStopper()
        for i in range(10):
            self.assertFalse(st.update(_snap(10 * (i + 1), 1.0 + i, 0.1), total_steps=100))   # grad tiny, norm grows

    def test_no_stop_while_gradient_high(self):
        st = PlateauStopper()
        for i in range(10):
            self.assertFalse(st.update(_snap(10 * (i + 1), 3.0, 5.0 - 0.1 * i), total_steps=100))  # flat norm, grad high

    def test_respects_min_frac(self):
        st = PlateauStopper(window=2, min_frac=0.5)
        seq = [(10, 1.0, 5.0), (20, 1.0, 0.1), (30, 1.0, 0.1), (40, 1.0, 0.1), (50, 1.0, 0.1)]
        out = [st.update(_snap(s, n, g), total_steps=100) for s, n, g in seq]
        self.assertEqual(out, [False, False, False, False, True])          # flat from step 30, allowed from step 50

    def test_needs_window_plus_one_snapshots(self):
        st = PlateauStopper(window=3, min_frac=0.0)
        out = [st.update(_snap(s, 1.0, g), total_steps=100) for s, g in [(10, 5.0), (20, 0.1), (30, 0.1), (40, 0.1)]]
        self.assertEqual(out, [False, False, False, True])

    def test_gradient_normalized_by_interval(self):
        st = PlateauStopper(window=1, min_frac=0.0, grad_drop=0.3)
        st.update(_snap(10, 1.0, 1.0), total_steps=1000)                     # 1 / sqrt(10) per step
        # a last snapshot after 40 steps: sqrt(40) * same per-step gradient, must not look like a gradient rise
        self.assertFalse(st.update(_snap(50, 1.0, 2.0), total_steps=1000))
        self.assertAlmostEqual(st.hist[1][2], st.hist[0][2], places=6)


class TestStabilityLR(unittest.TestCase):
    def test_multiplier(self):
        s = StabilityLR(floor=0.3, cos_lo=0.5, cos_hi=0.9)
        self.assertEqual(s.multiplier(None), 1.0)
        self.assertEqual(s.multiplier(0.95), 1.0)
        self.assertEqual(s.multiplier(0.9), 1.0)
        self.assertAlmostEqual(s.multiplier(0.5), 0.3)
        self.assertAlmostEqual(s.multiplier(0.1), 0.3)
        self.assertAlmostEqual(s.multiplier(0.7), 0.65)
        with self.assertRaises(ValueError):
            StabilityLR(cos_lo=0.9, cos_hi=0.5)

    def test_update_and_summary(self):
        s = StabilityLR()
        snap = {"step": 5, "modules": {"L0.q_proj": {"cos": None}, "L0.v_proj": {"cos": 0.2},
                                       "L1.q_proj": {"cos": 0.99}}}
        m = s.update(snap)
        self.assertEqual(m, {"L0.q_proj": 1.0, "L0.v_proj": 0.3, "L1.q_proj": 1.0})
        self.assertEqual(s.summary()["damped"], 1)


if torch is not None:
    from tests.test_weightmap import _Toy


@unittest.skipIf(torch is None, "torch is not installed")
class TestAdaptiveTorch(unittest.TestCase):
    def test_scaled_lr_per_group(self):
        from panto.weightmap import lora_modules
        torch.manual_seed(0)
        model = _Toy(n=2)
        mods = lora_modules(model)
        params = [p for p in model.parameters() if p.requires_grad]
        groups = StabilityLR.param_groups(mods, params)
        self.assertEqual(len(groups), len(mods))
        self.assertEqual(sum(len(g["params"]) for g in groups), len(params))
        opt = torch.optim.SGD(groups, lr=0.1)
        s = StabilityLR()
        s.mult = {"L0.up_proj": 0.3}
        A = mods["L0.up_proj"][0]
        A2 = mods["L1.up_proj"][0]
        before, before2 = A.detach().clone(), A2.detach().clone()
        A.grad, A2.grad = torch.ones_like(A), torch.ones_like(A2)
        with s.scaled_lr(opt):
            opt.step()
        self.assertTrue(torch.allclose(before - A.detach(), torch.full_like(A, 0.03)))
        self.assertTrue(torch.allclose(before2 - A2.detach(), torch.full_like(A2, 0.1)))
        self.assertTrue(all(g["lr"] == 0.1 for g in opt.param_groups))      # restored after the step

    def test_scale_grads(self):
        from panto.weightmap import lora_modules
        model = _Toy(n=1)
        mods = lora_modules(model)
        A, B, _ = mods["L0.down_proj"]
        A.grad, B.grad = torch.ones_like(A), torch.ones_like(B)
        s = StabilityLR()
        s.mult = {"L0.down_proj": 0.5}
        s.scale_grads(mods)
        self.assertTrue(torch.all(A.grad == 0.5) and torch.all(B.grad == 0.5))

    def test_toy_training_stops_early(self):
        from panto.weightmap import WeightMapper
        torch.manual_seed(0)
        model = _Toy(d=16, r=4, n=2)
        teacher = _Toy(d=16, r=4, n=2)
        teacher.load_state_dict(model.state_dict())
        with torch.no_grad():                                             # target: the base plus a low-rank change
            for p in teacher.parameters():
                if p.requires_grad:
                    p.add_(0.3 * torch.randn_like(p))
        x = torch.randn(256, 16)
        with torch.no_grad():
            y = teacher(x)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
        total = 2000
        stopper = PlateauStopper(window=3, rel_growth=0.02, grad_drop=0.3, min_frac=0.1)
        with torch.no_grad():
            first = float(torch.nn.functional.mse_loss(model(x), y))
        with tempfile.TemporaryDirectory() as d:
            wm = WeightMapper(model, d, every=20)
            stopped = None
            for step in range(1, total + 1):
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward()
                wm.after_backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if wm.due(step) and stopper.update(wm.snapshot(step, loss), total):
                    stopped = step
                    break
            self.assertTrue(os.path.exists(wm.path))
        self.assertIsNotNone(stopped)
        self.assertLess(stopped, total)
        self.assertGreaterEqual(stopped, 0.1 * total)
        self.assertLess(float(loss), 0.2 * first)                         # it had learned most of the task


if __name__ == "__main__":
    unittest.main()
