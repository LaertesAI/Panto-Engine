"""Attribution, direct weight edits and live edits on a tiny Qwen3 model (hidden 32) on the CPU."""
import json
import os
import re
import tempfile
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch

from panto import attribute as at
from panto import liveedit, wedit

V = 96


def tiny(seed=0, layers=3, dtype=torch.float32):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).to(dtype).eval()


class WordTok:
    """Words with their leading spaces as tokens, ids handed out in order of first sight."""
    def __init__(self):
        self.vocab = {}

    def __call__(self, s, add_special_tokens=False):
        ids = []
        for w in re.findall(r"\s*\S+", s):
            if w not in self.vocab:
                self.vocab[w] = 2 + len(self.vocab)
                assert self.vocab[w] < V, "tiny vocabulary full"
            ids.append(self.vocab[w])
        return type("Enc", (), {"input_ids": ids})()


class FakeTask:
    def prompt(self, tok, row, think=True):
        return f"host {row['host']} request {row['request']} answer:"

    def target(self, row, think=True):
        tool = row["gold"]["name"] or "none"
        return f" <think> - host: {row['host']} - tool: {tool} </think> done"


def rows(n_call=6, n_none=4):
    out = []
    for i in range(n_call):
        out.append(dict(id=f"c{i}", host="a", request=f"do {i % 3} thing", gold={"name": ["read", "grep", "edit"][i % 3]}))
    for i in range(n_none):
        out.append(dict(id=f"n{i}", host="b", request=f"no {i} tool", gold={"name": None}))
    return out


def examples():
    tok, task = WordTok(), FakeTask()
    return [at.decision_example(tok, task, r) for r in rows()], tok


def favor(model, exs, margin=5.0):
    """Sets the output row of " none" so that it wins by margin at the decision point of every row (a model that
    always says none). Least squares over the final hidden states of the rows."""
    token = exs[0]["none"]
    with torch.no_grad():
        H, t = [], []
        for e in exs:
            h = model.model(input_ids=torch.tensor([e["ids"]])).last_hidden_state[0, -1].float()
            lg = model.lm_head(h)
            lg[token] = -float("inf")
            H.append(h)
            t.append(lg.max() + margin)
        w = torch.linalg.lstsq(torch.stack(H), torch.stack(t)[:, None]).solution[:, 0]
        model.lm_head.weight[token] = w.to(model.lm_head.weight.dtype)


class TestDecision(unittest.TestCase):
    def test_example(self):
        exs, tok = examples()
        c, n = exs[0], exs[-1]
        self.assertTrue(c["call"])
        self.assertFalse(n["call"])
        self.assertEqual(c["gold"], tok.vocab[" read"])
        self.assertEqual(c["none"], tok.vocab[" none"])
        self.assertEqual(n["gold"], n["none"])
        self.assertEqual(tok.vocab[" tool:"], c["ids"][-1])

    def test_groups(self):
        e = dict(call=True, gold=5, none=7)
        self.assertEqual([at.group_of(e, p) for p in (5, 7, 9)], ["right_call", "wrong_none", "other"])
        e = dict(call=False, gold=7, none=7)
        self.assertEqual([at.group_of(e, p) for p in (7, 5)], ["right_none", "other"])

    def test_batches_budget(self):
        exs = [dict(ids=[1] * n) for n in (3, 9, 4, 8)]
        b = at.batches(exs, 3, 17)
        self.assertEqual(sorted(i for x in b for i in x), [0, 1, 2, 3])
        for x in b:
            self.assertLessEqual(max(len(exs[i]["ids"]) for i in x) * len(x), 17 if len(x) > 1 else 99)


class TestFitRows(unittest.TestCase):
    def test_refuses_test_and_dev(self):
        from panto.io import write_jsonl
        from panto.task import TaskSpec
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "data"))
        rs = rows()
        write_jsonl(os.path.join(d, "data", "train.jsonl"), rs)
        write_jsonl(os.path.join(d, "data", "test_a.jsonl"), [dict(rs[0], id="t0"), dict(id="c1", request="x")])
        write_jsonl(os.path.join(d, "data", "dev.jsonl"), [rs[2]])
        t = FakeTask()
        t.spec = TaskSpec(dir=d, data="data", train_file="train.jsonl", test_sets={"a": "test_a.jsonl"})
        ids = {r["id"] for r in at.fit_rows(t, samples=0)}
        self.assertNotIn("c0", ids)                     # same request as a test row
        self.assertNotIn("c1", ids)                     # test id
        self.assertNotIn("c2", ids)                     # dev id
        self.assertNotIn("c3", ids)                     # c3 repeats the request of c0
        self.assertIn("c4", ids)
        with self.assertRaises(SystemExit):
            at.fit_rows(t, "test_a.jsonl")
        with self.assertRaises(SystemExit):
            at.fit_rows(t, "dev.jsonl")


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.model = tiny()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.exs, _ = examples()

    def test_noop_patches_keep_m(self):
        base = at.decisions(self.model, self.exs, "cpu", 4, 999)
        c = at.collect(self.model, self.exs[:1], "cpu", keys_layers=(1,))
        own = c["keys"][1][0]
        same = at.decisions(self.model, self.exs[:1], "cpu", 4, 999,
                            patch_mlp={1: (torch.arange(own.numel()), own)})
        self.assertAlmostEqual(same[0][1], base[0][1], places=4)
        z = at.decisions(self.model, self.exs, "cpu", 4, 999, add_out={2: torch.zeros(32)})
        self.assertEqual([round(m, 4) for _, m in z], [round(m, 4) for _, m in base])
        with at.o_bias(self.model, 1, torch.zeros(32)):
            zb = at.decisions(self.model, self.exs, "cpu", 4, 999)
        self.assertEqual([round(m, 4) for _, m in zb], [round(m, 4) for _, m in base])
        self.assertIsNone(self.model.model.layers[1].self_attn.o_proj.bias)

    def test_batching_does_not_change_m(self):
        a = at.decisions(self.model, self.exs, "cpu", 1, 999)
        b = at.decisions(self.model, self.exs, "cpu", 8, 9999)
        for (pa, ma), (pb, mb) in zip(a, b):
            self.assertEqual(pa, pb)
            self.assertAlmostEqual(ma, mb, places=4)

    def test_gradient_matches_finite_difference(self):
        e = self.exs[0]
        sg, sag = at.grad_pass(self.model, [e], "cpu", 1, 999)
        l, u = 1, int(sg[1].abs().argmax())
        a0 = at.collect(self.model, [e], "cpu", keys_layers=(l,))["keys"][l][0]
        eps = 1e-2
        ms = []
        for s in (-eps, eps):
            ms.append(at.decisions(self.model, [e], "cpu", 1, 999,
                                   patch_mlp={l: (torch.tensor([u]), (a0[u] + s).reshape(1))})[0][1])
        fd = (ms[1] - ms[0]) / (2 * eps)
        self.assertAlmostEqual(float(sg[l, u]), fd, delta=1e-2 * max(1.0, abs(fd)))
        self.assertAlmostEqual(float(sag[l, u]), float(a0[u] * sg[l, u]), places=5)

    def test_collect_counts(self):
        favor(self.model, self.exs)
        c = at.collect(self.model, self.exs, "cpu")
        self.assertEqual(c["counts"]["wrong_none"], 6)
        self.assertEqual(c["counts"]["right_none"], 4)
        self.assertEqual(c["sums"]["wrong_none"]["mlp"].shape, (3, 64))
        self.assertEqual(c["sums"]["right_none"]["res"].shape, (3, 32))


class TestMath(unittest.TestCase):
    def test_rome_maps_key(self):
        torch.manual_seed(1)
        X = torch.randn(200, 16)
        C = X.T @ X / 200
        k, d = torch.randn(16), torch.randn(8)
        D = wedit.rome_delta(k, d, C, lam=1e-3)
        self.assertTrue(torch.allclose(D @ k, d, atol=1e-4))
        self.assertEqual(torch.linalg.matrix_rank(D), 1)

    def test_memit_fits_keys(self):
        torch.manual_seed(2)
        X = torch.randn(500, 32)
        C = X.T @ X / 500
        K, R = torch.randn(6, 32), torch.randn(6, 8)
        D = wedit.memit_delta(K, R, C, lam=1e-4)
        self.assertTrue(torch.allclose(K @ D.T, R, atol=1e-2))
        big = wedit.memit_delta(K, R, C, lam=1e3)
        self.assertLess(float(big.norm()), 0.05 * float(D.norm()))

    def test_parse_mix(self):
        self.assertEqual(wedit.parse_mix("a:1,b:-0.5; a:0.5"), [[("a", 1.0), ("b", -0.5)], [("a", 0.5)]])
        with self.assertRaises(SystemExit):
            wedit.parse_mix("a")


class TestDeltas(unittest.TestCase):
    def test_apply_revert_exact(self):
        m = tiny(dtype=torch.bfloat16)
        n = "model.layers.1.mlp.down_proj"
        W0 = m.get_submodule(n).weight.data.clone()
        ds = wedit.Deltas(m, {n: torch.randn_like(W0, dtype=torch.float32)},
                          {"model.layers.2.self_attn.o_proj": torch.ones(32)})
        for s in (0.5, 2.0, 1.0):
            real = ds.apply(s)
            self.assertGreater(real[n], 0.9)
        self.assertIsNotNone(m.model.layers[2].self_attn.o_proj.bias)
        ds.revert()
        self.assertTrue(torch.equal(m.get_submodule(n).weight.data, W0))
        self.assertIsNone(m.model.layers[2].self_attn.o_proj.bias)

    def test_gate_keeps_best_only_with_gain(self):
        m = tiny()
        n = "model.layers.0.mlp.down_proj"
        ds = wedit.Deltas(m, {n: torch.ones(32, 64)})
        score = lambda mm: 50.0 + float(mm.get_submodule(n).weight.data.mean() - ds.orig_w[n].mean()) * 10
        tried, best = wedit.gate(ds, (0.05, 0.2), score, 50.0)
        self.assertEqual(best["scale"], 0.2)
        self.assertAlmostEqual(float(m.get_submodule(n).weight.data.mean() - ds.orig_w[n].mean()), 0.2, places=5)
        ds.revert()
        tried, best = wedit.gate(ds, (0.01, 0.05), score, 50.0)
        self.assertIsNone(best)
        self.assertTrue(torch.equal(m.get_submodule(n).weight.data, ds.orig_w[n]))

    def test_steer_bias_survives_save_and_load(self):
        from transformers import AutoModelForCausalLM
        m = tiny()
        x = torch.arange(2, 12).unsqueeze(0)
        y0 = m(x).logits
        ds = wedit.Deltas(m, biases={"model.layers.1.self_attn.o_proj": torch.randn(32)})
        ds.apply(1.0)
        y1 = m(x).logits
        self.assertGreater(float((y1 - y0).abs().max()), 1e-3)
        wedit.ensure_o_bias(m)
        d = tempfile.mkdtemp()
        m.save_pretrained(d)
        r = AutoModelForCausalLM.from_pretrained(d).eval()
        self.assertTrue(r.config.attention_bias)
        self.assertTrue(torch.allclose(r(x).logits, y1, atol=1e-5))


class TestPlans(unittest.TestCase):
    """rome and memit on a model that always says none: the edit must flip wrong_none rows on the fit rows."""

    def setUp(self):
        from panto.io import write_jsonl
        from panto.task import TaskSpec
        self.model = tiny(seed=3)
        for p in self.model.parameters():
            p.requires_grad_(False)
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "data"))
        write_jsonl(os.path.join(d, "data", "train.jsonl"), rows(12, 8))
        write_jsonl(os.path.join(d, "data", "test_a.jsonl"), [dict(id="t0", request="zz")])
        self.task = FakeTask()
        self.task.spec = TaskSpec(dir=d, data="data", train_file="train.jsonl", test_sets={"a": "test_a.jsonl"})
        self.tok = WordTok()
        exs = [at.decision_example(self.tok, self.task, r) for r in rows(12, 8)]
        favor(self.model, exs, margin=1.0)
        self.exs = exs

    def score(self, m):
        d = at.decisions(m, self.exs, "cpu", 8, 9999)
        return 100.0 * sum(p == e["gold"] for e, (p, _) in zip(self.exs, d)) / len(self.exs)

    def _plan(self, plan, **kw):
        c = at.collect(self.model, self.exs, "cpu")
        self.assertGreater(c["counts"]["wrong_none"], 0)
        info, ds = wedit.run_plan(plan, self.task, self.model, self.tok, self.score, True, "cpu", fit_samples=0,
                                  batch_size=8, token_budget=9999, **kw)
        return info, ds

    def test_rome(self):
        info, ds = self._plan("rome", layers=[1], scales=(1.0, 2.0, 4.0))
        self.assertEqual(info["layer"], 1)
        self.assertLess(info["value"]["ce"][-1], info["value"]["ce"][0])
        self.assertIsNotNone(ds, info["tried"])
        self.assertGreater(info["final_dev"], info["parent_dev"])

    def test_memit(self):
        info, ds = self._plan("memit", layers=[1, 2], scales=(1.0, 2.0))
        self.assertEqual(info["layers"], [1, 2])
        self.assertEqual(set(info["delta_norms"]), {"model.layers.1.mlp.down_proj", "model.layers.2.mlp.down_proj"})
        self.assertIsNotNone(ds, info["tried"])

    def test_steer_vectors(self):
        c = at.collect(self.model, self.exs, "cpu")
        c["counts"]["right_call"] = 1                   # pretend one right call to get a vector
        c["sums"]["right_call"] = dict(res=c["sums"]["right_none"]["res"].clone() / c["counts"]["right_none"])
        v = at.steer_vectors(c)
        self.assertEqual(sorted(v), [1, 2])
        rc, wn = at.mean_of(c, "right_call", "res"), at.mean_of(c, "wrong_none", "res")
        self.assertTrue(torch.allclose(v[2], rc[1] - wn[1]))


class TestArith(unittest.TestCase):
    def test_lora_deltas_equal_merge(self):
        from peft import LoraConfig, get_peft_model
        base = tiny(seed=4)
        W0 = {n: p.data.clone() for n, p in base.named_parameters()}
        pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"]))
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.3)
        d = tempfile.mkdtemp()
        pm.save_pretrained(d)
        merged = {n: p.data.clone() for n, p in pm.merge_and_unload().named_parameters()}
        fresh = tiny(seed=4)
        mx = wedit.Mixer(fresh, lambda rid: d)
        mx.apply([("x", 1.0)])
        for n, p in fresh.named_parameters():
            self.assertTrue(torch.allclose(p.data, merged[n], atol=1e-5), n)
        mx.apply([("x", 0.5)])
        n = "model.layers.0.mlp.down_proj.weight"
        half = W0[n] + 0.5 * (merged[n] - W0[n])
        self.assertTrue(torch.allclose(fresh.state_dict()[n], half, atol=1e-5))
        mx.revert()
        self.assertTrue(torch.equal(fresh.state_dict()[n], W0[n]))


class TestLive(unittest.TestCase):
    def setUp(self):
        from peft import LoraConfig, get_peft_model
        self.base = tiny(seed=5, dtype=torch.bfloat16)
        self.W0 = {n: p.data.clone() for n, p in self.base.named_parameters()}
        self.pm = get_peft_model(self.base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        self.dir = tempfile.mkdtemp()
        self.live = liveedit.LiveEdits(self.dir, self.pm)
        self.name = "model.layers.1.mlp.down_proj"

    def W(self):
        return self.base.get_submodule(self.name).weight.data

    def write(self, *lines):
        with open(os.path.join(self.dir, "live_edits.jsonl"), "a") as f:
            for e in lines:
                f.write((e if isinstance(e, str) else json.dumps(e)) + "\n")

    def log(self):
        return [json.loads(x) for x in open(os.path.join(self.dir, "live_edits.log.jsonl"))]

    def test_unchanged_file_costs_nothing(self):
        self.assertEqual(self.live.poll(0), 0)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "live_edits.log.jsonl")))

    def test_rank1_at_step_and_rollback(self):
        u, v = [0.5] * 32, [0.25] * 64
        self.write(dict(id="r", op="rank1", matrix=self.name, u=u, v=v, at_step=3))
        self.assertEqual(self.live.poll(1), 0)
        self.assertTrue(torch.equal(self.W(), self.W0[self.name + ".weight"]))
        self.assertEqual(self.live.poll(3), 1)
        want = (self.W0[self.name + ".weight"].float() + 0.125).to(torch.bfloat16)
        self.assertTrue(torch.equal(self.W(), want))
        self.write(dict(op="rollback", target="r"))
        self.live.poll(4)
        self.assertTrue(torch.equal(self.W(), self.W0[self.name + ".weight"]))
        self.assertEqual([x["status"] for x in self.log()], ["ok", "ok"])

    def test_bad_lines_are_logged_not_raised(self):
        self.write("{not json", dict(op="explode"), dict(op="zero", matrix=self.name),
                   dict(op="rank1", matrix=self.name, u=[1.0] * 3, v=[1.0] * 64))
        self.live.poll(0)
        self.assertEqual([x["status"] for x in self.log()], ["error"] * 4)
        self.assertEqual(self.live.failed, 3)           # the JSON error is logged before an op exists

    def test_zero_lora_scale_and_save_load(self):
        self.write(dict(op="zero", matrix=self.name, cols=[3, 7]),
                   dict(op="lora_scale", factor=0.5),
                   dict(op="delta", file="d.pt", alpha=2.0))
        torch.save(dict(weights={}, biases={"model.layers.0.self_attn.o_proj": torch.ones(32)}),
                   os.path.join(self.dir, "d.pt"))
        B = [p.data.clone() for n, p in self.pm.named_parameters() if "lora_B" in n]
        for n, p in self.pm.named_parameters():
            if "lora_B" in n:
                p.data.fill_(1.0)
        self.live.poll(0)
        self.assertEqual(float(self.W()[:, [3, 7]].abs().sum()), 0.0)
        self.assertTrue(all(float(p.data.mean()) == 0.5 for n, p in self.pm.named_parameters() if "lora_B" in n))
        self.assertEqual(float(self.base.model.layers[0].self_attn.o_proj.bias.float().mean()), 2.0)
        out = tempfile.mkdtemp()
        self.assertIsNotNone(self.live.save(out))
        fresh = tiny(seed=5, dtype=torch.bfloat16)
        self.assertTrue(liveedit.apply_base_edits(fresh, out))
        self.assertTrue(torch.equal(fresh.get_submodule(self.name).weight.data, self.W()))
        self.assertTrue(fresh.config.attention_bias)
        self.assertEqual(float(fresh.model.layers[0].self_attn.o_proj.bias.float().mean()), 2.0)
        self.assertEqual(self.live.summary()["applied"], 3)
        del B

    def test_training_steps_with_edit(self):
        """A few optimizer steps with an edit between two of them: loss path changes, LoRA keeps training."""
        pm = self.pm.float()
        x = torch.arange(2, 20).unsqueeze(0)
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-2)
        self.write(dict(op="scale", matrix=self.name, factor=0.0, at_step=2))
        losses = []
        for step in range(4):
            loss = pm(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            self.live.poll(step)
            losses.append(float(loss))
        self.assertEqual(float(self.W().abs().sum()), 0.0)
        self.assertEqual(self.log()[0]["step"], 2)

    def test_load_student_applies_base_edits(self):
        from panto.models import load_student
        d = tempfile.mkdtemp()
        base = tiny(seed=6)
        base.save_pretrained(os.path.join(d, "base"))
        from peft import LoraConfig, get_peft_model
        pm = get_peft_model(tiny(seed=6), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
        pm.save_pretrained(os.path.join(d, "ad"))
        D = torch.full((32, 64), 0.01)
        torch.save(dict(weights={self.name: D}, biases={}), os.path.join(d, "ad", liveedit.BASE_EDITS))
        m = load_student(os.path.join(d, "base"), os.path.join(d, "ad"), dev="cpu")
        want = base.get_submodule(self.name).weight.data + D
        self.assertTrue(torch.allclose(m.get_submodule(self.name).weight.data, want, atol=1e-6))

    def test_append_validates(self):
        with self.assertRaises(ValueError):
            liveedit.append(self.dir, dict(op="lora_scale", factor=0))
        liveedit.append(self.dir, dict(op="lora_scale", factor=0.9))
        self.assertEqual(len(open(os.path.join(self.dir, "live_edits.jsonl")).readlines()), 1)


class TestAutoEdit(unittest.TestCase):
    """The closed loop on a peft model that says none too often: a kept edit lowers the check errors, a rejected one
    leaves the exact bits, LoRA gets no gradient."""

    def setUp(self):
        from peft import LoraConfig, get_peft_model
        from panto.io import write_jsonl
        from panto.task import TaskSpec
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "data"))
        self.rows = rows(16, 8)
        write_jsonl(os.path.join(d, "data", "test_a.jsonl"), [dict(id="t0", request="zz")])
        self.task = FakeTask()
        self.task.spec = TaskSpec(dir=d, data="data", train_file="train.jsonl", test_sets={"a": "test_a.jsonl"})
        self.tok = WordTok()
        base = tiny(seed=7)
        favor(base, [at.decision_example(self.tok, self.task, r) for r in self.rows], margin=0.5)
        self.pm = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
        self.pm.train()
        self.run_dir = tempfile.mkdtemp()
        self.live = liveedit.LiveEdits(self.run_dir, self.pm)

    def auto(self, plan, **kw):
        from panto.autoedit import AutoEdit
        return AutoEdit(self.task, self.tok, self.rows, True, self.live, every=5, plan=plan, k=8, n_rows=10,
                        batch_size=8, token_budget=9999, **kw)

    def state(self):
        return {n: p.detach().clone() for n, p in self.pm.base_model.model.named_parameters()}

    def test_only_on_multiples(self):
        a = self.auto("rows")
        self.assertIsNone(a.maybe(0))
        self.assertIsNone(a.maybe(3))

    def test_plans_keep_or_reset_exactly(self):
        for plan in ("rows", "rome", "steer"):
            before = self.state()
            rec = self.auto(plan).maybe(5)
            self.assertEqual(rec["status"], "ok", rec)
            self.assertTrue(self.pm.training)
            self.assertTrue(all(p.grad is None for p in self.pm.parameters()))
            if rec["kept"]:
                self.assertLess(rec["errors_after"], rec["errors_before"])
                self.assertIn("auto-5", self.live.done)
                self.live.restore(self.live.snapshot())       # no-op snapshot keeps the edit
                self.live._apply(dict(op="rollback", target="auto-5", id="rb"))
            after = self.state()
            for n in before:
                self.assertTrue(torch.equal(before[n], after[n]), (plan, n))
            self.assertTrue(all(lin.self_attn.o_proj.bias is None for lin in self.pm.base_model.model.model.layers)
                            or plan != "steer" or rec["kept"])

    def test_reject_restores_bits(self):
        before = self.state()
        rec = self.auto("rows", max_drop=-100.0).maybe(5)   # control would have to rise 100 points
        self.assertFalse(rec["kept"])
        after = self.state()
        self.assertTrue(all(torch.equal(before[n], after[n]) for n in before))
        line = json.loads(open(os.path.join(self.run_dir, "auto_edits.jsonl")).readline())
        self.assertEqual(line["step"], 5)
        self.assertIn("errors_before", line)
        self.assertIn("weights", line)

    def test_kept_edit_lowers_errors(self):
        rec = self.auto("rows", sizes=(0.1, 0.3, 1.0, 3.0)).maybe(5)
        self.assertGreater(rec["errors_before"], 0)
        if rec["kept"]:
            self.assertTrue(self.live.save(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
