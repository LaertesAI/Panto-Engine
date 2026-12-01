"""Tests of panto.rankprune. CPU only; the torch tests skip without torch, the peft test without peft."""
import json
import math
import os
import tempfile
import unittest

from panto.rankprune import (choose_rank, dropped_fraction, module_scale, pattern_value, protected_keys,
                             weightmap_key)

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:          # pragma: no cover
    torch = None

try:
    import peft              # noqa: F401
except ImportError:          # pragma: no cover
    peft = None

PATHS = [f"model.layers.{i}.self_attn.{m}" for i in range(2) for m in ("q_proj", "v_proj")]
DIMS = {"q_proj": (24, 32), "v_proj": (16, 32)}        # (out, in)


class TestChooseRank(unittest.TestCase):
    def test_energy_threshold(self):
        sv = [math.sqrt(x) for x in (50, 30, 15, 5)]     # energies 50 30 15 5 of 100
        self.assertEqual(choose_rank(sv, 0.5), 1)
        self.assertEqual(choose_rank(sv, 0.8), 2)
        self.assertEqual(choose_rank(sv, 0.81), 3)
        self.assertEqual(choose_rank(sv, 0.95), 3)
        self.assertEqual(choose_rank(sv, 1.0), 4)
        self.assertEqual(choose_rank(list(reversed(sv)), 0.8), 2)   # order does not matter

    def test_clamps_and_zeros(self):
        sv = [3.0, 0.1, 0.0, 0.0]
        self.assertEqual(choose_rank(sv, 0.5, min_rank=3), 3)
        self.assertEqual(choose_rank(sv, 1.0), 2)                  # exact zeros are never kept at energy 1
        self.assertEqual(choose_rank(sv, 1.0, max_rank=1), 1)
        self.assertEqual(choose_rank([0.0, 0.0], 0.9), 1)          # untrained module keeps min_rank
        self.assertEqual(choose_rank([], 0.9), 0)

    def test_dropped_fraction(self):
        sv = [math.sqrt(x) for x in (50, 30, 15, 5)]
        self.assertAlmostEqual(dropped_fraction(sv, 2), 0.2)
        self.assertEqual(dropped_fraction(sv, 4), 0.0)

    def test_patterns_and_keys(self):
        p = {"model.layers.1.self_attn.q_proj": 4, "q_proj": 8}
        self.assertEqual(pattern_value(p, "model.layers.1.self_attn.q_proj", 16), 4)
        self.assertEqual(pattern_value(p, "model.layers.11.self_attn.q_proj", 16), 8)
        self.assertEqual(pattern_value(p, "model.layers.1.self_attn.v_proj", 16), 16)
        self.assertEqual(weightmap_key("model.layers.12.mlp.down_proj"), "L12.down_proj")
        self.assertEqual(module_scale(32, 16), 2.0)
        self.assertEqual(module_scale(32, 16, rslora=True), 8.0)
        s = {"hotspots": [{"module": "L0.q_proj"}], "guard_overlap": {"L1.v_proj": 0.5}}
        self.assertEqual(protected_keys(s), {"L0.q_proj", "L1.v_proj"})


def _fake_adapter(d, r=16, alpha=32, decay=0.6, seed=0, rslora=False):
    """PEFT-style adapter folder with spectra sv_i ~ decay^i, so the energy per direction is known."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for path in PATHS:
        out, inp = DIMS[path.split(".")[-1]]
        qb, _ = torch.linalg.qr(torch.randn(out, r, generator=g))
        qa, _ = torch.linalg.qr(torch.randn(inp, r, generator=g))
        s = torch.tensor([decay ** i for i in range(r)])
        sd[f"base_model.model.{path}.lora_B.weight"] = (qb * s).contiguous()
        sd[f"base_model.model.{path}.lora_A.weight"] = qa.T.contiguous()
    os.makedirs(d, exist_ok=True)
    save_file(sd, os.path.join(d, "adapter_model.safetensors"))
    cfg = dict(peft_type="LORA", r=r, lora_alpha=alpha, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
               bias="none", task_type=None, base_model_name_or_path=None, use_rslora=rslora,
               rank_pattern={}, alpha_pattern={}, fan_in_fan_out=False, inference_mode=True)
    with open(os.path.join(d, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return sd, cfg


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _deltas(d):
    sd = load_file(os.path.join(d, "adapter_model.safetensors"))
    cfg = _read(os.path.join(d, "adapter_config.json"))
    out = {}
    for path in PATHS:
        A, B = sd[f"base_model.model.{path}.lora_A.weight"], sd[f"base_model.model.{path}.lora_B.weight"]
        r = pattern_value(cfg["rank_pattern"], path, cfg["r"])
        alpha = pattern_value(cfg["alpha_pattern"], path, cfg["lora_alpha"])
        assert A.shape[0] == r == B.shape[1], (path, A.shape, r)
        out[path] = module_scale(alpha, r, cfg.get("use_rslora", False)) * (B @ A)
    return out


@unittest.skipIf(torch is None, "needs torch and safetensors")
class TestPruneAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.tmp.name, "src")
        self.dst = os.path.join(self.tmp.name, "dst")

    def tearDown(self):
        self.tmp.cleanup()

    def _prune(self, **kw):
        from panto.rankprune import prune_adapter
        return prune_adapter(self.src, self.dst, **kw)

    def test_exact_at_full_energy(self):
        _fake_adapter(self.src)
        s = self._prune(energy=1.0)
        d0, d1 = _deltas(self.src), _deltas(self.dst)
        for p in PATHS:
            self.assertTrue(torch.allclose(d0[p], d1[p], atol=1e-5), p)
            self.assertEqual(s["per_module"][p]["new_rank"], 16)
        self.assertLess(s["max_error"], 1e-5)

    def test_error_equals_dropped_energy(self):
        _fake_adapter(self.src, decay=0.6)
        s = self._prune(energy=0.9)
        sv = [0.6 ** i for i in range(16)]
        k = choose_rank(sv, 0.9)
        d0, d1 = _deltas(self.src), _deltas(self.dst)
        for p in PATHS:
            m = s["per_module"][p]
            self.assertEqual(m["new_rank"], k)
            err = float((d0[p] - d1[p]).norm() / d0[p].norm())
            self.assertAlmostEqual(err, math.sqrt(dropped_fraction(sv, k)), places=4)
            self.assertAlmostEqual(m["rel_error"], err, places=4)
            self.assertAlmostEqual(m["bound"], err, places=4)
            # the kept part is the exact rank-k truncation (Eckart-Young)
            U, S, Vh = torch.linalg.svd(d0[p], full_matrices=False)
            trunc = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]
            self.assertTrue(torch.allclose(trunc, d1[p], atol=1e-5))

    def test_size_and_rank_pattern(self):
        _fake_adapter(self.src, decay=0.5)
        s = self._prune(energy=0.9)
        self.assertLess(s["file_bytes_after"], s["file_bytes_before"])
        self.assertLess(s["lora_bytes_after"], s["lora_bytes_before"] / 2)
        cfg = _read(os.path.join(self.dst, "adapter_config.json"))
        self.assertEqual(set(cfg["rank_pattern"]), set(PATHS))
        for p in PATHS:
            k = cfg["rank_pattern"][p]
            self.assertEqual(k, s["per_module"][p]["new_rank"])
            self.assertAlmostEqual(cfg["alpha_pattern"][p] / k, 2.0)   # scale alpha/r unchanged
        self.assertEqual((cfg["r"], cfg["lora_alpha"]), (16, 32))

    def test_rslora_and_protected(self):
        _fake_adapter(self.src, decay=0.6, rslora=True)
        s = self._prune(energy=0.5, weightmap_summary={"hotspots": [{"module": "L0.q_proj"}], "guard_overlap": {}})
        d0, d1 = _deltas(self.src), _deltas(self.dst)
        sv = [0.6 ** i for i in range(16)]
        q0 = s["per_module"]["model.layers.0.self_attn.q_proj"]
        self.assertTrue(q0["protected"])
        self.assertEqual(q0["new_rank"], choose_rank(sv, 0.99))
        self.assertEqual(s["per_module"]["model.layers.1.self_attn.q_proj"]["new_rank"], choose_rank(sv, 0.5))
        for p in PATHS:
            k = s["per_module"][p]["new_rank"]
            err = float((d0[p] - d1[p]).norm() / d0[p].norm())
            self.assertAlmostEqual(err, math.sqrt(dropped_fraction(sv, k)), places=4)

    def test_bf16_adapter(self):
        sd, _ = _fake_adapter(self.src)
        save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, os.path.join(self.src, "adapter_model.safetensors"))
        s = self._prune(energy=0.9)
        out = load_file(os.path.join(self.dst, "adapter_model.safetensors"))
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in out.values()))
        self.assertLess(s["max_error"], 0.3)

    @unittest.skipIf(peft is None, "needs peft")
    def test_peft_loads_pruned_adapter(self):
        from peft import PeftModel

        class Attn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(32, 24, bias=False)
                self.v_proj = torch.nn.Linear(32, 16, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attn()

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(), Layer()])

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()

            def forward(self, x):
                return x

        _fake_adapter(self.src, decay=0.6)
        s = self._prune(energy=0.9)
        torch.manual_seed(0)
        base = Tiny()
        w0 = {p: base.get_submodule(p).weight.detach().clone() for p in PATHS}
        m = PeftModel.from_pretrained(base, self.dst)
        target = _deltas(self.dst)
        for p in PATHS:
            lin = m.base_model.model.get_submodule(p)
            self.assertEqual(lin.lora_A["default"].weight.shape[0], s["per_module"][p]["new_rank"])
        merged = m.merge_and_unload()
        for p in PATHS:
            self.assertTrue(torch.allclose(merged.get_submodule(p).weight - w0[p], target[p], atol=1e-5), p)


if __name__ == "__main__":
    unittest.main()
