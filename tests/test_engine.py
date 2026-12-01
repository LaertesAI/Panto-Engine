"""Unit tests of the engine. CPU only. The tests with a tokenizer run when Qwen2.5-0.5B is in the local cache."""
import os
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from panto.report import filter_rows, mcnemar
from panto.tasks import toolcall as tc

CAT = {"read": {"name": "read", "description": "Read a file.",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}}},
       "memory_go": {"name": "memory_go", "description": "Follow the memory map.",
                     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}}}
ROW = dict(id="x1", host="penelope", plugins=["github"], tools=["read", "memory_go"], request="Read src/a.rs from line 4.",
           gold={"name": "read", "arguments": {"path": "src/a.rs", "offset": 4}}, kind="call")
NOMEM = dict(id="x2", host="claude-code", plugins=[], tools=["read"], request="What did I store about git?",
             gold={"name": None}, kind="no_memory")


class Task(tc.ToolCallTask):
    def __init__(self):
        super().__init__({})
        self.catalog = CAT


class TestFormat(unittest.TestCase):
    def test_target_with_thought(self):
        t = tc.target(ROW)
        self.assertTrue(t.startswith("<think>\n- host: penelope, memory yes\n- tool: read\n- args: path, offset\n</think>\n"))
        self.assertTrue(t.endswith('{"name": "read", "arguments": {"path": "src/a.rs", "offset": 4}}'))

    def test_target_no_memory(self):
        t = tc.target(NOMEM)
        self.assertIn("- host: claude-code, memory no", t)
        self.assertIn("- tool: none, memory needs penelope", t)
        self.assertTrue(t.endswith('{"name": null}'))

    def test_user_text(self):
        u = tc.user_text(ROW, CAT)
        self.assertIn("Host: penelope\nMemory: yes\nPlugins: github\nTools:\n", u)
        self.assertTrue(u.endswith("Request: Read src/a.rs from line 4."))

    def test_without_thought(self):
        self.assertEqual(tc.target(ROW, think=False), '{"name": "read", "arguments": {"path": "src/a.rs", "offset": 4}}')


class TestScore(unittest.TestCase):
    def test_right(self):
        s = tc.score_row(ROW, tc.target(ROW))
        self.assertTrue(s["call_ok"] and s["valid_json"] and s["host_ok"])
        self.assertEqual(s["category"], "right")

    def test_key_order_free(self):
        out = '<think>\n- host: penelope, memory yes\n</think>\n{"arguments": {"offset": 4, "path": "src/a.rs"}, "name": "read"}'
        self.assertTrue(tc.score_row(ROW, out)["call_ok"])

    def test_type_matters(self):
        out = '{"name": "read", "arguments": {"path": "src/a.rs", "offset": "4"}}'
        s = tc.score_row(ROW, out)
        self.assertFalse(s["call_ok"])
        self.assertEqual(s["category"], "argument_value")

    def test_words_around(self):
        s = tc.score_row(ROW, 'Sure: {"name": "read", "arguments": {"path": "src/a.rs", "offset": 4}}')
        self.assertTrue(s["name_ok"])
        self.assertFalse(s["call_ok"])
        self.assertEqual(s["category"], "words_around_json")

    def test_categories(self):
        self.assertEqual(tc.score_row(ROW, '{"name": null}')["category"], "said_none_but_tool_fits")
        self.assertEqual(tc.score_row(ROW, '{"name": "grep", "arguments": {}}')["category"], "invented_tool")
        self.assertEqual(tc.score_row(ROW, '{"name": "memory_go", "arguments": {}}')["category"], "wrong_tool")
        self.assertEqual(tc.score_row(ROW, '{"name": "read", "arguments": {"path": "src/a.rs"}}')["category"], "argument_missing")
        self.assertEqual(tc.score_row(NOMEM, '{"name": "read", "arguments": {}}')["category"], "called_but_none_fits")
        self.assertEqual(tc.score_row(ROW, "no idea")["category"], "invalid_json")

    def test_aggregate(self):
        m = tc.aggregate([ROW, NOMEM], [tc.score_row(ROW, tc.target(ROW)), tc.score_row(NOMEM, '{"name": "read"}')])
        self.assertEqual(m["all"]["call_ok"], 1)
        self.assertEqual(m["no_memory"]["call_ok"], 0)
        self.assertEqual(m["categories"]["right"], 1)

    def test_finished(self):
        self.assertFalse(tc.json_closed_after_think('<think>\n- a {x}\n'))
        self.assertTrue(tc.json_closed_after_think('<think>\n- a\n</think>\n{"name": "a", "arguments": {"t": "}"}}'))
        self.assertFalse(tc.json_closed_after_think('<think></think>\n{"name": "a", "arguments": {"t": "}"'))


class TestStats(unittest.TestCase):
    def test_mcnemar(self):
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar(10, 0), 2 / 1024)
        self.assertEqual(mcnemar(5, 5), 1.0)

    def test_wilson(self):
        lo, hi = tc.wilson(50, 100)
        self.assertTrue(0.40 < lo < 0.41 and 0.59 < hi < 0.60)

    def test_filter(self):
        t = Task()
        train = [dict(ROW, id="a"), dict(ROW, id="b"), dict(ROW, id="c", request="Read config/x.yaml.")]
        test = {"t": [dict(ROW, id="t1", request="Read config/x.yaml.", slots={})]}
        kept, drop = filter_rows(t, train, test)
        self.assertEqual([r["id"] for r in kept], ["a"])
        self.assertEqual(drop, {"duplicate": 1, "test_request": 1})


def _tok():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception:
        return None


@unittest.skipIf(_tok() is None, "tokenizer not in the local cache")
class TestGuard(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.tok = _tok()
        self.g = tc.NameGuard(self.tok, ["read", "memory_go"], think=True)

    def pick(self, text, prefer):
        scores = self.torch.zeros(len(self.tok))
        for i, t in enumerate(prefer):
            scores[self.tok(t, add_special_tokens=False).input_ids[0]] = 10 - i
        self.g.filter(text, scores)
        return self.tok.decode([int(scores.argmax())])

    def test_free_inside_thought(self):
        self.assertEqual(self.pick("<think>\n- host", [" grep"]), " grep")

    def test_name_forced(self):
        text = '<think>\n- tool: read\n</think>\n{"name": "'
        self.assertEqual(self.pick(text, ["grep", "read"]), "read")

    def test_arguments_free(self):
        text = '<think>\n</think>\n{"name": "read", "arguments": '
        self.assertEqual(self.pick(text, ["{\""]), '{"')


class Round10(unittest.TestCase):
    """Call bias, LoRA scale, anchor KL and selfgen matching (29.11.2026)."""

    def test_call_bias_rules(self):
        import torch
        from panto.generate import apply_call_bias
        lg = torch.zeros(10)
        apply_call_bias("<think>\n- host: none, memory no\n- tool:", lg, 2.0, 3, 7)
        self.assertEqual((lg[7].item(), lg[3].item()), (-2.0, 2.0))
        lg = torch.zeros(10)
        apply_call_bias("</think>\n\n<tool_call>\n{}", lg, 2.0, 3, 7)
        self.assertEqual((lg[7].item(), lg[3].item()), (0.0, 0.0))

    def test_calls_match_order_free(self):
        from panto.selfgen import calls_match
        row = dict(gold={"name": "a", "arguments": {"x": 1}}, kind="call",
                   gold_calls=[{"name": "a", "arguments": {"x": 1}}, {"name": "a", "arguments": {"x": 2}}])
        two = '<tool_call>\n{"name": "a", "arguments": {"x": 2}}\n</tool_call>\n<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>'
        self.assertTrue(calls_match(tc, row, "<think>\n- tool: a\n</think>\n\n" + two))
        one = '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>'
        self.assertFalse(calls_match(tc, row, "<think>\n- tool: a\n</think>\n\n" + one))

    def test_anchor_zero_at_init_and_scale(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import batch_loss
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        pm = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        batch = [{"ids": list(range(1, 13)), "p0": 6, "m": 6, "ce": False, "anchor": True}]
        loss, _, _ = batch_loss(pm, batch, "cpu", 0.0, anchor=1.0)
        self.assertAlmostEqual(float(loss), 0.0, places=5)   # LoRA B starts at zero: student equals base
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.5)
        loss, _, _ = batch_loss(pm, batch, "cpu", 0.0, anchor=1.0)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in pm.named_parameters() if "lora_B" in n))

    def test_lora_scale_halves_update(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.models import scale_lora
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        base = Qwen2ForCausalLM(cfg).eval()
        x = torch.arange(1, 9).unsqueeze(0)
        y0 = base(x).logits
        pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "o_proj"])).eval()
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.5)
        with torch.no_grad():
            d1 = (pm(x).logits - y0).abs().sum()
            scale_lora(pm, 0.0)
            d0 = (pm(x).logits - y0).abs().sum()
        self.assertGreater(float(d1), 0.0)
        self.assertAlmostEqual(float(d0), 0.0, places=4)


class Sleep(unittest.TestCase):
    """panto sleep: bank, mix, gate, sampling, dreams without cross entropy (30.11.2026)."""

    def test_bank_only_grows(self):
        from panto.sleep import bank_add
        bank, seen = [], set()
        self.assertTrue(bank_add(bank, seen, {"id": "a"}, "t1", 1))
        self.assertFalse(bank_add(bank, seen, {"id": "a"}, "t1", 2))
        self.assertTrue(bank_add(bank, seen, {"id": "a"}, "t2", 2))
        self.assertEqual([b["night"] for b in bank], [1, 2])

    def test_mix_fractions(self):
        from panto.sleep import mix_rows
        bank = [{"id": f"b{i}", "target": "x", "row": {"id": f"b{i}"}} for i in range(70)]
        practice = [{"id": f"p{i}"} for i in range(200)]
        dreams = [{"id": f"d{i}", "target": "y", "row": {"id": f"d{i}"}} for i in range(200)]
        rows, mix = mix_rows(bank, practice, dreams, 0.3, 0.25, 0)
        self.assertEqual(mix, {"bank": 70, "real": 30, "dreams": 33})
        d = [r for r in rows if r.get("_ce") is False]
        self.assertEqual(len(d), 33)
        self.assertTrue(all(r["_anchor"] for r in d))
        self.assertTrue(all(r["_target"] == "x" for r in rows if r["id"].startswith("b")))
        _, mix0 = mix_rows([], practice, dreams, 0.3, 0.25, 0)
        self.assertEqual(mix0["real"], 200)          # empty bank: the night trains on the practice gold rows

    def test_gate(self):
        from panto.sleep import gate
        self.assertTrue(gate({"a": 91.0, "b": 80.0}, {"a": 90.0, "b": 80.5})["released"])
        self.assertFalse(gate({"a": 95.0, "b": 78.0}, {"a": 90.0, "b": 80.0})["released"])   # b falls 2 points
        self.assertFalse(gate({"a": 89.5}, {"a": 90.0})["released"])                          # mean below 0
        self.assertFalse(gate({}, {})["released"])

    def test_drop_test_rows(self):
        from panto.sleep import drop_test_rows
        rows = [{"id": "1", "request": "Read a"}, {"id": "2", "request": "read A "}, {"id": "3", "request": "b"}]
        from panto.sleep import _text_key
        keep, n = drop_test_rows(rows, {"3"}, {_text_key({"request": "READ a"})})
        self.assertEqual((keep, n), ([], 3))

    def test_pick(self):
        import torch
        from panto.generate import pick
        lg = torch.tensor([0.0, 5.0, 1.0])
        self.assertEqual(pick(lg), 1)
        g = torch.Generator().manual_seed(0)
        seen = {pick(lg, 2.0, g) for _ in range(200)}
        self.assertTrue({0, 1, 2} <= seen)

    def test_dream_row_trains_through_anchor(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import batch_loss
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        pm = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.5)
        dream = {"ids": list(range(1, 11)), "p0": 5, "m": 5, "ce": False, "anchor": True}
        gold = {"ids": list(range(2, 12)), "p0": 5, "m": 5, "ce": True, "anchor": False}
        l1, n_ce, _ = batch_loss(pm, [dream, gold], "cpu", 0.0, anchor=1.0)
        l0, _, _ = batch_loss(pm, [dream, gold], "cpu", 0.0, anchor=0.0)
        self.assertEqual(n_ce, 5)                    # only the gold row counts for cross entropy
        self.assertGreater(float(l1), float(l0))     # the dream adds the KL term


class Layers(unittest.TestCase):
    """--layers, --unfreeze, --decision-weight (30.11.2026)."""

    def test_parse_layers(self):
        from panto.cli import parse_layers
        self.assertEqual(parse_layers("18-20,3"), [3, 18, 19, 20])
        self.assertIsNone(parse_layers(""))

    def test_unfreeze_stages(self):
        from panto.train import unfreeze_stage
        self.assertEqual(unfreeze_stage(0, 700, 28, 4), set(range(24, 28)))
        self.assertEqual(unfreeze_stage(100, 700, 28, 4), set(range(20, 28)))
        self.assertEqual(unfreeze_stage(699, 700, 28, 4), set(range(0, 28)))

    def test_frozen_layers_get_no_gradient(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import batch_loss, layer_of, set_trainable_layers
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        pm = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
        set_trainable_layers(pm, {2, 3})
        loss, _, _ = batch_loss(pm, [{"ids": list(range(1, 11)), "p0": 5, "m": 5}], "cpu", 0.0)
        loss.backward()
        for n, p in pm.named_parameters():
            if "lora_" in n:
                self.assertEqual(p.grad is not None, layer_of(n) in {2, 3}, n)

    def test_layers_to_transform(self):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import layer_of
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        pm = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"],
                                                             layers_to_transform=[2, 3], layers_pattern="layers"))
        self.assertEqual({layer_of(n) for n, _ in pm.named_parameters() if "lora_" in n}, {2, 3})

    def test_decision_weight_scales_line(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import batch_loss
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        m = Qwen2ForCausalLM(cfg)
        b = {"ids": list(range(1, 11)), "p0": 5, "m": 5}
        l1, _, _ = batch_loss(m, [b], "cpu", 0.0)
        l2, _, _ = batch_loss(m, [dict(b, w=[2.0] * 5)], "cpu", 0.0)
        self.assertAlmostEqual(float(l2), 2 * float(l1), places=4)


class Idle(unittest.TestCase):
    """Pause and resume for panto sleep in idle mode (30.11.2026)."""

    def tearDown(self):
        from panto import pause
        pause._stop = False

    def _task(self, d):
        from panto.task import TaskSpec

        class T:
            spec = TaskSpec(name="t", dir=d, runs="runs", cache="cache", data="data", test_sets={})

            def prompt(self, tok, r, think):
                return r["id"]
        return T()

    def test_generate_resumes_after_pause(self):
        import tempfile
        import torch
        import panto.generate as G
        from panto import pause, sleep

        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return type("E", (), {"input_ids": [1] * len(text)})()

        calls = []

        def fake_decode(model, tok, prompts, task, think, guards, max_new, temperature=0.0, gen=None):
            calls.append(list(prompts))
            if len(calls) == 1:
                pause._stop = True                    # the signal arrives during the first batch
            return [{"output": p + "!"} for p in prompts]

        old = G.decode_batch
        G.decode_batch = fake_decode
        try:
            with tempfile.TemporaryDirectory() as d:
                task, rows = self._task(d), [{"id": f"r{i}"} for i in range(4)]
                part = os.path.join(d, "p.jsonl")
                with self.assertRaises(SystemExit) as e:
                    sleep._generate(task, torch.nn.Linear(1, 1), Tok(), rows, True, 1, 0.0, 2, 4, 8, 0, part)
                self.assertEqual(e.exception.code, pause.PAUSED)
                pause._stop = False
                out = sleep._generate(task, torch.nn.Linear(1, 1), Tok(), rows, True, 1, 0.0, 2, 4, 8, 0, part)
        finally:
            G.decode_batch = old
        self.assertEqual(out, [[f"r{i}!"] for i in range(4)])
        self.assertEqual(sum(len(c) for c in calls), 4)    # every row decoded once over both calls

    def test_stop_file(self):
        import tempfile
        from panto import pause
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "stop")
            os.environ["PANTO_STOP_FILE"] = f
            try:
                self.assertFalse(pause.requested())
                open(f, "w").close()
                self.assertTrue(pause.requested())
            finally:
                del os.environ["PANTO_STOP_FILE"]

    def test_pending_order(self):
        import tempfile
        from panto import sleep
        with tempfile.TemporaryDirectory() as d:
            task = self._task(d)
            ad = os.path.join(d, "cache", "x", "adapter")
            self.assertEqual(sleep.pending(task, 1, ad), "prepare")
            open(os.path.join(sleep.night_dir(task, 1), "prepare.json"), "w").write("{}")
            self.assertEqual(sleep.pending(task, 1, ad), "train")
            os.makedirs(ad)
            open(os.path.join(ad, "adapter_config.json"), "w").write("{}")
            self.assertEqual(sleep.pending(task, 1, ad), "morning")
            open(os.path.join(sleep.night_dir(task, 1), "gate.json"), "w").write("{}")
            self.assertEqual(sleep.pending(task, 1, ad), "done")

    def test_ckpt_round_trip(self):
        import tempfile
        import torch
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from panto.train import _save_ckpt
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=64)
        pm = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-2)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        pm(torch.arange(1, 9).unsqueeze(0)).logits.sum().backward()
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "ckpt.pt")
            _save_ckpt(ck, pm, opt, sched, 7, 99, [(0, 1.0)], 12.5, [1, 2])
            c = torch.load(ck, weights_only=False)
        want = {n: p.detach().clone() for n, p in pm.named_parameters() if "lora_" in n}
        for p in params:
            p.data.zero_()
        set_peft_model_state_dict(pm, c["lora"])
        for n, p in pm.named_parameters():
            if "lora_" in n:
                self.assertTrue(torch.equal(p, want[n]), n)
        self.assertEqual((c["step"], c["tokens"], c["sig"]), (7, 99, [1, 2]))


class Goal(unittest.TestCase):
    """panto goal and sealed sets (30.11.2026)."""
    G = {"targets": {"a": 90.0, "b": 50.0}, "guard_sets": ["c"], "max_drop": 1.0, "min_gain": 0.25,
         "knobs": {"--lr": ["1e-4", "3e-4"], "--layers": ["18-27"]}, "base": {"--lr": "2e-4"}}

    def test_shortfall_and_rule(self):
        from panto.goal import decide_rule, shortfall
        self.assertEqual(shortfall({"a": 88.0, "b": 51.0}, self.G["targets"]), 2.0)
        old = {"a": 88.0, "b": 51.0, "c": 70.0}
        self.assertTrue(decide_rule({"a": 89.0, "b": 51.0, "c": 69.5}, old, self.G)["promote"])
        self.assertFalse(decide_rule({"a": 90.0, "b": 51.0, "c": 68.0}, old, self.G)["promote"])   # c falls 2
        self.assertFalse(decide_rule({"a": 88.1, "b": 51.0, "c": 70.0}, old, self.G)["promote"])   # gain under 0.25
        met = {"a": 91.0, "b": 52.0, "c": 70.0}
        self.assertTrue(decide_rule({"a": 92.0, "b": 52.5, "c": 70.0}, met, self.G)["promote"])    # mean rises at 0

    def test_beat_targets(self):
        import json
        import tempfile
        from panto import goal
        from panto.task import TaskSpec
        with tempfile.TemporaryDirectory() as d:
            class T:
                spec = TaskSpec(name="t", dir=d, runs="runs", cache="cache", data="data")
            g = dict(self.G, beat={"model": "base", "margin": 1.0})
            self.assertEqual(goal.effective_targets(T(), g), {"a": 90.0, "b": 50.0})
            json.dump({"scores": {"a": 85.0, "b": 60.0}}, open(os.path.join(goal.gdir(T()), "reference.json"), "w"))
            self.assertEqual(goal.effective_targets(T(), g), {"a": 90.0, "b": 61.0})

    def test_next_config_walks_neighbours(self):
        from panto.goal import next_config
        st = {"best_config": {"--lr": "2e-4"}, "tried": []}
        seen = []
        for _ in range(3):
            c, kind = next_config(st, self.G)
            self.assertEqual(kind, "neighbour")
            seen.append(c)
            st["tried"].append(c)
        self.assertEqual(seen, [{"--lr": "1e-4"}, {"--lr": "3e-4"}, {"--lr": "2e-4", "--layers": "18-27"}])
        self.assertEqual(next_config(st, self.G), ({"--lr": "2e-4"}, "repeat"))

    def test_train_kwargs(self):
        from panto.goal import train_kwargs
        kw = train_kwargs({"--lr": "1e-4", "--layers": "18-20", "--decision-weight": "4", "--targets": "s.jsonl"})
        self.assertEqual(kw, {"lr": 1e-4, "layers": [18, 19, 20], "decision_weight": 4.0, "targets": "s.jsonl"})
        with self.assertRaises(SystemExit):
            train_kwargs({"--bogus": "1"})

    def test_pending_and_plan(self):
        import json
        import tempfile
        from panto import goal, sleep
        from panto.task import TaskSpec
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "data"))
            with open(os.path.join(d, "data", "train.jsonl"), "w") as f:
                for i in range(20):
                    f.write(json.dumps({"id": f"t{i}", "request": f"r{i}"}) + "\n")
            with open(os.path.join(d, "goal.json"), "w") as f:
                json.dump(dict(self.G, slices=4), f)

            class T:
                spec = TaskSpec(name="t", dir=d, runs="runs", cache="cache", data="data", test_sets={},
                                train_file="train.jsonl", student="base0")
            task = T()
            self.assertEqual(goal.pending(task)[1], "wait")       # no cycle yet: never start from the student
            sleep.TAG = "dream"
            cyc = sleep.load_state(task)
            cyc["base_evals"] = {"base0|a,b,c|0": {"a": 80.0, "b": 40.0, "c": 70.0}}
            with open(sleep.paths(task)[1], "w") as f:
                json.dump(cyc, f)
            self.assertEqual(goal.pending(task), (1, "plan"))
            goal.step_plan(task)
            meta = json.load(open(os.path.join(goal.rdir(task, 1), "round.json")))
            self.assertEqual((meta["rows"], meta["config"], meta["base"]), (5, {"--lr": "1e-4"}, "base0"))
            self.assertEqual(goal.pending(task), (1, "train"))
            self.assertIn("Fehlbetrag zum Ziel: 20.0", goal.status(task))

    def test_unseal_limit(self):
        import json
        import tempfile
        from panto.evaluate import unseal_check
        from panto.io import file_hash
        from panto.task import TaskSpec
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "data"))
            open(os.path.join(d, "data", "s.jsonl"), "w").write("{}\n")
            spec = TaskSpec(dir=d, data="data", sealed_sets={"final": "s.jsonl"}, sealed_max_uses=2)
            json.dump({"final": file_hash(os.path.join(d, "data", "s.jsonl"))}, open(os.path.join(d, "data", "sealed_frozen.json"), "w"))
            self.assertEqual(unseal_check(spec, "final")[1], 0)
            with open(os.path.join(d, "data", "sealed_log.jsonl"), "w") as f:
                f.write(json.dumps({"set": "final"}) + "\n" + json.dumps({"set": "final"}) + "\n")
            with self.assertRaises(SystemExit):
                unseal_check(spec, "final")
            self.assertEqual(unseal_check(spec, "final", force=True)[1], 2)
            open(os.path.join(d, "data", "s.jsonl"), "w").write("{}\n{}\n")
            with self.assertRaises(SystemExit):
                unseal_check(spec, "final", force=True)                                  # changed after sealing


class TestResearchUpgrades(unittest.TestCase):
    def test_hw_scs_beats_greedy(self):
        from panto.swap import hw_scs_schedule, _greedy_base_schedule
        chains = [
            [(0, 0), (1, 0), (0, 1)],
            [(1, 1), (0, 0), (1, 0)],
            [(0, 1), (1, 1), (0, 0)],
        ]
        _, c_hw = hw_scs_schedule(chains, t_base=124.4, t_adp=5.7)
        _, c_gr = _greedy_base_schedule(chains, t_base=124.4, t_adp=5.7)
        self.assertLessEqual(c_hw, c_gr + 1e-9)

    def test_freq_optimal_pinning(self):
        from panto.swap import freq_optimal_pin_order
        objs = [("big_cold", 1500, 1.0), ("adp_hot", 40, 20.0), ("kv_hot", 200, 15.0)]
        pinned, used = freq_optimal_pin_order(objs, budget_bytes=500)
        self.assertEqual(pinned, ["adp_hot", "kv_hot"])
        self.assertEqual(used, 240)

    def test_two_tier_and_fsm(self):
        from panto.swap import fsm_deterministic_split, two_tier_break_even
        self.assertAlmostEqual(two_tier_break_even(18.6, 168.0), 18.6 / 168.0)
        det, sem = fsm_deterministic_split('<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>')
        self.assertGreater(det, sem)

    def test_sleep_compact_and_replay(self):
        import tempfile
        from panto.sleep import compact_bank, prune_old_bases, select_replay
        bank = [{"id": "1", "target": "a"}, {"id": "1", "target": "b"}, {"id": "1", "target": "c"}, {"id": "2", "target": "x"}]
        c = compact_bank(bank, max_per_id=2)
        self.assertEqual([x["target"] for x in c if x["id"] == "1"], ["b", "c"])
        self.assertEqual(len(c), 3)
        rep = select_replay([{"id": "1"}, {"id": "3"}, {"id": "4"}], practice_ids={"4"}, bank=c, n=2, seed=0)
        self.assertEqual(rep[0]["id"], "3")
        with tempfile.TemporaryDirectory() as d:
            for name in ("base_n1", "base_n2", "base_n3", "base_n4"):
                os.makedirs(os.path.join(d, name))
            removed = prune_old_bases(d, os.path.join(d, "base_n4"), keep_last=2)
            self.assertEqual(len(removed), 1)
            self.assertTrue(os.path.exists(os.path.join(d, "base_n4")))

    def test_goal_rank_knobs(self):
        from panto.goal import rank_knobs_by_history
        g = {"knobs": {"--lr": ["1e-4"], "--anchor": ["0.5"]}}
        st = {"best_config": {"--lr": "2e-4", "--anchor": "0.3"},
              "history": [{"config": {"--lr": "2e-4", "--anchor": "0.5"}, "promote": True,
                           "shortfall_old": 10.0, "shortfall_new": 7.0}]}
        ranked = list(rank_knobs_by_history(st, g).keys())
        self.assertEqual(ranked[0], "--anchor")

    def test_ties_and_dare_lists(self):
        from panto.surgery import dare_merge, ties_merge
        d1 = [[2.0, -0.1], [0.05, -3.0]]
        d2 = [[1.0, 0.2], [-0.05, 0.1]]
        m = ties_merge([d1, d2], keep_frac=0.5)
        self.assertAlmostEqual(m[0][0], 1.5)
        self.assertAlmostEqual(m[1][1], -3.0)
        dm = dare_merge([d1, d2], drop_p=0.5, seed=0)
        self.assertEqual(len(dm), 2)


if __name__ == "__main__":
    unittest.main()
