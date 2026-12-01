"""Unit tests of scan, edit, the dev split and the layers filter. CPU only, no model download."""
import math
import os
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

from panto import edit, scan
from panto.dev import sample_dev
from panto.train import LORA_TARGETS, layers_from_names, lora_targets


def planted(m, n, svals, sigma=1.0, seed=0):
    """Gaussian noise of level sigma plus a rank-len(svals) signal with these singular values."""
    g = torch.Generator().manual_seed(seed)
    noise = sigma * torch.randn(m, n, generator=g, dtype=torch.float64)
    U, _ = torch.linalg.qr(torch.randn(m, len(svals), generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, len(svals), generator=g, dtype=torch.float64))
    return noise + (U * torch.tensor(svals, dtype=torch.float64)) @ V.T


class TestSpectrum(unittest.TestCase):
    def test_effective_rank_known(self):
        self.assertAlmostEqual(scan.effective_rank(torch.ones(7)), 7.0, places=6)
        self.assertAlmostEqual(scan.effective_rank(torch.tensor([5.0, 0, 0, 0])), 1.0, places=6)
        self.assertAlmostEqual(scan.effective_rank(torch.tensor([1.0, 1, 0, 0])), 2.0, places=6)
        p = torch.tensor([0.5, 0.25, 0.25])
        self.assertAlmostEqual(scan.effective_rank(p), math.exp(1.5 * math.log(2)), places=6)

    def test_mp_median(self):
        self.assertTrue(0.5 < scan.mp_median(0.5) < 1.5)
        self.assertTrue(scan.mp_median(0.1) > 0.7)           # narrow law, median near 1

    def test_random_matrix_has_no_signal(self):
        W = planted(300, 600, [], sigma=0.7)
        st = scan.spectrum_stats(torch.linalg.svdvals(W), W.shape)
        self.assertAlmostEqual(st["sigma"], 0.7, delta=0.05)           # noise level from the median
        self.assertLessEqual(st["n_signal"], 1)                         # the top value sits on the bound
        self.assertLess(st["snr"], 0.01)
        self.assertGreater(st["tau"], 0.9 * 0.7 * (math.sqrt(300) + math.sqrt(600)))

    def test_planted_signal(self):
        svals = [200.0, 150.0, 120.0]
        W = planted(300, 600, svals, sigma=1.0)
        st = scan.spectrum_stats(torch.linalg.svdvals(W), W.shape)
        self.assertEqual(st["n_signal"], 3)
        self.assertAlmostEqual(st["sigma"], 1.0, delta=0.08)
        self.assertAlmostEqual(st["snr"], sum(v * v for v in svals) / (300 * 600), delta=0.15 * 76900 / 180000 * 3)

    def test_snr_orders_matrices(self):
        a = planted(200, 400, [100.0, 80.0])
        b = planted(200, 400, [30.0])
        sa, sb = (scan.spectrum_stats(torch.linalg.svdvals(x), x.shape) for x in (a, b))
        self.assertGreater(sa["snr"], sb["snr"])

    def test_super_weight(self):
        W = torch.randn(16, 64) * 0.02
        W[5, 17] = 3.0
        act = torch.rand(64) * 0.1 + 0.05
        act[17] = 40.0
        c = scan.super_weight_candidates(W, act)
        self.assertEqual([(x["row"], x["col"]) for x in c], [(5, 17)])
        self.assertEqual(scan.super_weight_candidates(W, torch.rand(64) + 0.5), [])

    def test_protect_list(self):
        p = scan.protect_list([dict(matrix="model.layers.2.mlp.down_proj", row=1, col=2, weight=3.0)])
        self.assertEqual(scan.protected_matrices(p), {"model.embed_tokens", "lm_head", "model.layers.2.mlp.down_proj"})


class TestTruncate(unittest.TestCase):
    def test_rank_kept(self):
        W = torch.randn(40, 100)
        for rho, k in ((0.9, 36), (0.2, 8), (0.05, 2), (0.01, 1)):
            T, kk = edit.truncate_svd(W, rho)
            self.assertEqual(kk, k)
            self.assertEqual(int(torch.linalg.matrix_rank(T, atol=1e-4)), k)

    def test_exact_on_low_rank(self):
        A = torch.randn(30, 4) @ torch.randn(4, 50)
        T, _ = edit.truncate_svd(A, 0.2)                     # k = 6 >= rank 4
        self.assertTrue(torch.allclose(A, T, atol=1e-4))


class TinyLM(torch.nn.Module):
    """Names like a Qwen model: model.layers.N.mlp.{gate,up,down}_proj."""
    def __init__(self, n_layers=3, d=8, h=16):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for _ in range(n_layers):
            blk = torch.nn.Module()
            blk.mlp = torch.nn.Module()
            blk.mlp.gate_proj = torch.nn.Linear(d, h, bias=False)
            blk.mlp.up_proj = torch.nn.Linear(d, h, bias=False)
            blk.mlp.down_proj = torch.nn.Linear(h, d, bias=False)
            self.model.layers.append(blk)


def fake_scan(model):
    names = [f"model.layers.{i}.mlp.{m}" for i in range(len(model.model.layers)) for m in ("down_proj", "gate_proj", "up_proj")]
    return dict(ranking=dict(gradient=names, snr=names))


class TestLaser(unittest.TestCase):
    def test_protect_respected(self):
        torch.manual_seed(0)
        model = TinyLM()
        protect = scan.protect_list([dict(matrix="model.layers.0.mlp.down_proj", row=0, col=0, weight=1.0)])
        protect["matrices"].append("model.layers.1.mlp.gate_proj")
        seen = set()
        calls = []

        def score(m):                                       # the mock evaluator records which matrices changed
            for n, p in m.named_parameters():
                if n.endswith("weight") and not torch.equal(p, ref[n]):
                    seen.add(n.replace(".weight", ""))
            calls.append(1)
            return 50.0
        ref = {n: p.detach().clone() for n, p in model.named_parameters()}
        res = edit.run_laser(model, fake_scan(model), protect, score, top=4, rounds=2)
        self.assertNotIn("model.layers.0.mlp.down_proj", seen)
        self.assertNotIn("model.layers.1.mlp.gate_proj", seen)
        self.assertEqual(len(seen), 4)
        self.assertEqual(res["skipped_protected"], ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.gate_proj"])
        self.assertTrue(all(t["matrix"] not in ("model.layers.0.mlp.down_proj", "model.layers.1.mlp.gate_proj")
                            for t in res["tried"]))
        self.assertEqual(res["applied"], [])                 # no gain, nothing applied, weights restored
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(p, ref[n]), n)
        self.assertEqual(len(res["tried"]), 4 * 7)           # one round: 4 matrices, 7 rates, then stop

    def test_greedy_applies_best_gain(self):
        torch.manual_seed(1)
        model = TinyLM()
        target = "model.layers.2.mlp.up_proj"

        def score(m):                                       # reward a rank-1 up_proj in layer 2 only
            r = int(torch.linalg.matrix_rank(m.get_submodule(target).weight.detach(), atol=1e-5))
            return 50.0 + (3.0 if r == 1 else 0.0)
        res = edit.run_laser(model, fake_scan(model), scan.protect_list([]), score, top=12, rounds=3)
        self.assertEqual([(a["matrix"], a["rho"]) for a in res["applied"]], [(target, 0.1)])      # 0.1 and 0.01 both keep rank 1: the first tie wins
        self.assertEqual(res["final_dev"], 53.0)
        self.assertEqual(int(torch.linalg.matrix_rank(model.get_submodule(target).weight, atol=1e-5)), 1)

    def test_gain_below_one_point_is_not_applied(self):
        model = TinyLM()
        res = edit.run_laser(model, fake_scan(model), scan.protect_list([]),
                             lambda m: 50.0 + (0.9 if int(torch.linalg.matrix_rank(m.model.layers[0].mlp.down_proj.weight, atol=1e-5)) == 1 else 0.0))
        self.assertEqual(res["applied"], [])

    def test_time_limit_aborts(self):
        model = TinyLM()
        import itertools
        t = itertools.count(0, 5000)
        res = edit.run_laser(model, fake_scan(model), scan.protect_list([]), lambda m: 50.0, max_seconds=7200,
                             clock=lambda: next(t))
        self.assertEqual(res["aborted"], "gpu_time_over_2h")

    def test_checks(self):
        c = edit.checks(50.0, 52.0, 3600)
        self.assertEqual([x["status"] for x in c], ["pending", "pending", "ok", "ok"])
        c = edit.checks(50.0, 50.5, 8000)
        self.assertEqual([x["status"] for x in c], ["pending", "pending", "failed", "failed"])

    def test_top_snr_quarter(self):
        sc = dict(ranking=dict(snr=[f"model.layers.{i}.mlp.down_proj" for i in range(8)]))
        self.assertEqual(len(edit.top_snr_modules(sc)), 2)


class TestLayers(unittest.TestCase):
    def test_default_unchanged(self):
        self.assertEqual(lora_targets(None), LORA_TARGETS)

    def test_filter(self):
        t = lora_targets({3: ["down_proj", "q_proj"], 1: ["up_proj"]})
        self.assertEqual(t, ["model.layers.1.mlp.up_proj", "model.layers.3.mlp.down_proj", "model.layers.3.self_attn.q_proj"])

    def test_from_names(self):
        self.assertEqual(layers_from_names(["model.layers.3.mlp.down_proj", "model.layers.3.self_attn.v_proj",
                                            "model.layers.0.mlp.up_proj"]),
                         {3: ["down_proj", "v_proj"], 0: ["up_proj"]})

    def test_bad_module(self):
        with self.assertRaises(ValueError):
            lora_targets({0: ["lm_head"]})
        with self.assertRaises(ValueError):
            lora_targets({})


class StubTask:
    def dedup_key(self, row):
        return row["request"].strip().lower()


class TestDev(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=f"r{i:04d}", request=f"Read file number {i} please") for i in range(2000)]
        self.tests = {"a": [dict(id="t1", request="Read file number 7 please", slots={"x": "tokenizer.rs"})],
                      "b": [dict(id="t2", request="Something else", slots={})]}
        self.rows.append(dict(id="r9999", request="open tokenizer.rs now"))     # slot value of a test row

    def test_deterministic(self):
        a = sample_dev(StubTask(), self.rows, self.tests, 400, seed=1)
        b = sample_dev(StubTask(), list(reversed(self.rows)), self.tests, 400, seed=1)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(len(a), 400)
        c = sample_dev(StubTask(), self.rows, self.tests, 400, seed=2)
        self.assertNotEqual([r["id"] for r in a], [r["id"] for r in c])

    def test_no_overlap_with_tests(self):
        d = sample_dev(StubTask(), self.rows, self.tests, 2000, seed=1)
        reqs = {r["request"].lower() for r in d}
        for rows in self.tests.values():
            self.assertFalse(reqs & {r["request"].lower() for r in rows})
            self.assertFalse({r["id"] for r in d} & {r["id"] for r in rows})
        self.assertNotIn("r9999", {r["id"] for r in d})
        self.assertNotIn("Read file number 7 please", {r["request"] for r in d})


if __name__ == "__main__":
    unittest.main()
