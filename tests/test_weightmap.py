"""Tests of the weight map and of the torch paths of panto.surgery. CPU only; the torch tests skip without torch."""
import json
import os
import tempfile
import unittest

from panto.weightmap import analyze, report_md, spectrum_stats, split_key

try:
    import torch
except ImportError:          # pragma: no cover
    torch = None


def _snap(step, mods):
    return {"step": step, "loss": None, "modules": mods}


def _m(norm, top1=0.5, k90=4, erank=3.0, cos=0.9, guard=None, sv=(1.0,) * 4):
    d = dict(norm=norm, top1=top1, k90=k90, erank=erank, cos=cos, sv=list(sv), grad=0.1)
    if guard is not None:
        d["guard"] = guard
    return d


class TestWeightMapStats(unittest.TestCase):
    def test_spectrum_stats(self):
        s = spectrum_stats([1.0, 0.0, 0.0])
        self.assertEqual((s["erank"], s["top1"], s["k90"]), (1.0, 1.0, 1))
        s = spectrum_stats([1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(s["erank"], 4.0, places=3)
        self.assertEqual(s["k90"], 4)
        self.assertEqual(spectrum_stats([0.0, 0.0])["k90"], 0)

    def test_split_key(self):
        self.assertEqual(split_key("L12.down_proj"), (12, "down_proj"))
        self.assertEqual(split_key("lm_head"), (None, "lm_head"))

    def test_analyze_hotspots_layers_plateau(self):
        snaps = [
            _snap(10, {"L0.q_proj": _m(0.1), "L1.down_proj": _m(1.0), "L2.up_proj": _m(0.2, cos=0.9)}),
            _snap(20, {"L0.q_proj": _m(0.1), "L1.down_proj": _m(2.9), "L2.up_proj": _m(0.3, cos=0.2)}),
            _snap(30, {"L0.q_proj": _m(0.1, top1=0.95), "L1.down_proj": _m(2.95, guard=0.6), "L2.up_proj": _m(0.3, cos=0.1)}),
        ]
        s = analyze(snaps)
        self.assertEqual(s["hotspots"][0]["module"], "L1.down_proj")
        self.assertEqual(s["suggest"]["layers"], "1")            # layer 1 alone carries > 80 %
        self.assertEqual(s["half_step"]["1"], 20)                # 2.9^2 >= 0.5 * 2.95^2 first at step 20
        self.assertEqual(s["plateau_step"], 20)                  # 2.917 >= 0.98 * 2.967
        self.assertIn("L0.q_proj", s["collapsed"])
        self.assertIn("L2.up_proj", s["unstable"])
        self.assertEqual(s["suggest"]["orthogonal_project"], ["L1.down_proj"])
        md = report_md(s)
        self.assertIn("| L1.down_proj |", md)
        self.assertIn("--layers 1", md)


class _LoraLinear(torch.nn.Module if torch else object):
    def __init__(self, d_in, d_out, r, scale):
        super().__init__()
        self.base_layer = torch.nn.Linear(d_in, d_out, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(d_in, r, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, d_out, bias=False)})
        torch.nn.init.normal_(self.lora_B["default"].weight, std=0.01)
        self.scaling = {"default": scale}

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](self.lora_A["default"](x))


class _Block(torch.nn.Module if torch else object):
    def __init__(self, d, r):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.up_proj = _LoraLinear(d, 2 * d, r, 2.0)
        self.mlp.down_proj = _LoraLinear(2 * d, d, r, 2.0)

    def forward(self, x):
        return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))


class _Toy(torch.nn.Module if torch else object):
    def __init__(self, d=16, r=4, n=3):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Block(d, r) for _ in range(n)])

    def forward(self, x):
        for b in self.model.layers:
            x = b(x)
        return x


@unittest.skipIf(torch is None, "torch is not installed")
class TestWeightMapTorch(unittest.TestCase):
    def test_lowrank_svd_exact(self):
        from panto.weightmap import lowrank_svd
        g = torch.Generator().manual_seed(0)
        B, A = torch.randn(40, 6, generator=g), torch.randn(6, 30, generator=g)
        U, S, V = lowrank_svd(B, A, 2.0)
        full = torch.linalg.svdvals(2.0 * B @ A)[:6]
        self.assertTrue(torch.allclose(S, full, atol=1e-4))
        self.assertTrue(torch.allclose(U @ torch.diag(S) @ V.T, 2.0 * B @ A, atol=1e-4))

    def test_mapper_during_training(self):
        from panto.weightmap import WeightMapper, lora_modules, read_map, run_analysis
        torch.manual_seed(0)
        model = _Toy()
        mods = lora_modules(model)
        self.assertEqual(sorted(mods), ["L0.down_proj", "L0.up_proj", "L1.down_proj", "L1.up_proj", "L2.down_proj",
                                        "L2.up_proj"])
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=0.05)
        x, y = torch.randn(64, 16), torch.randn(64, 16)
        with tempfile.TemporaryDirectory() as d:
            wm = WeightMapper(model, d, every=5)
            for step in range(1, 21):
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward()
                wm.after_backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if wm.due(step):
                    wm.snapshot(step, loss)
            snaps = read_map(os.path.join(d, "weightmap.jsonl"))
            self.assertEqual([s["step"] for s in snaps], [5, 10, 15, 20])
            A, B, sc = mods["L1.down_proj"]
            want = float(torch.linalg.norm(sc * B.detach() @ A.detach()))
            self.assertAlmostEqual(snaps[-1]["modules"]["L1.down_proj"]["norm"], want, places=4)
            self.assertIsNone(snaps[0]["modules"]["L1.down_proj"]["cos"])
            self.assertIsNotNone(snaps[1]["modules"]["L1.down_proj"]["cos"])
            self.assertGreater(snaps[0]["modules"]["L1.down_proj"]["grad"], 0)
            s = run_analysis(d)
            self.assertEqual(s["modules"], 6)
            self.assertTrue(os.path.exists(os.path.join(d, "weightmap_report.md")))

    def test_guard_overlap(self):
        from panto.weightmap import WeightMapper
        torch.manual_seed(1)
        model = _Toy(n=1)
        with tempfile.TemporaryDirectory() as d:
            wm = WeightMapper(model, d, every=1)
            A, B, sc = wm.mods["L0.up_proj"]
            U, _, _ = torch.linalg.svd(sc * B.detach() @ A.detach(), full_matrices=False)
            wm.guard = {"L0.up_proj": U[:, :4]}                     # the adapter's own rank-4 subspace
            row = wm.snapshot(1)["modules"]["L0.up_proj"]
            self.assertAlmostEqual(row["guard"], 1.0, places=3)
            wm.guard = {"L0.up_proj": U[:, 4:8]}                    # orthogonal to every direction it uses
            self.assertAlmostEqual(wm.snapshot(2)["modules"]["L0.up_proj"]["guard"], 0.0, places=3)


@unittest.skipIf(torch is None, "torch is not installed")
class TestSurgeryTorch(unittest.TestCase):
    def test_lora_svd_and_spectral_surgery(self):
        from panto.surgery import lora_svd, spectral_surgery
        g = torch.Generator().manual_seed(2)
        B, A = torch.randn(32, 8, generator=g), torch.randn(8, 24, generator=g)
        U, S, Vh = lora_svd(B, A)
        self.assertTrue(torch.allclose(U @ torch.diag(S) @ Vh, B @ A, atol=1e-4))
        kept = spectral_surgery(B, A, keep_energy=0.5, tail_scale=0.0)
        self.assertLess(int(torch.linalg.matrix_rank(kept)), 8)
        self.assertLessEqual(float(torch.linalg.norm(kept)), float(torch.linalg.norm(B @ A)) + 1e-5)
        same = spectral_surgery(B, A, keep_energy=1.0)
        self.assertTrue(torch.allclose(same, B @ A, atol=1e-4))

    def test_orthogonal_project(self):
        from panto.surgery import orthogonal_project
        g = torch.Generator().manual_seed(3)
        guard = torch.randn(20, 3, generator=g) @ torch.randn(3, 20, generator=g)
        new = torch.randn(20, 20, generator=g)
        out = orthogonal_project(new, guard, rank_guard=3)
        Ug = torch.linalg.svd(guard)[0][:, :3]
        self.assertLess(float((Ug.T @ out).abs().max()), 1e-4)

    def test_ties_dare_tensors(self):
        from panto.surgery import dare_merge, ties_merge
        d1 = torch.tensor([[2.0, -0.1], [0.05, -3.0]])
        d2 = torch.tensor([[1.0, 0.2], [-0.05, 0.1]])
        m = ties_merge([d1, d2], keep_frac=0.5)
        self.assertAlmostEqual(float(m[0, 0]), 1.5, places=5)
        self.assertAlmostEqual(float(m[1, 1]), -3.0, places=5)
        dm = dare_merge([d1, d2], drop_p=0.0)
        self.assertTrue(torch.allclose(dm, (d1 + d2) / 2))


if __name__ == "__main__":
    unittest.main()
