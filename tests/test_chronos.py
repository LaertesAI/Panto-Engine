"""Chronos: owner rule, counterfactuals with a fake model, a fake and the real oracle. CPU only, no model is loaded."""
import json
import os
import tempfile
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from panto import cli
from panto import task as task_mod
from panto.report import filter_rows
from panto.tasks import chronos as C
from panto.tasks import toolcall as tc

WRITE = {"name": "write", "description": "Write a file.",
         "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                         "required": ["path", "text"]}}
READ = {"name": "read", "description": "Read a file.",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


def checkpoint(source="owner", kind="schema", step=2):
    return {"session": "s1", "step": step, "request": "Save the notes to notes.txt", "source": source,
            "prior": [{"step": 1, "tool": "read", "args": {"path": "notes.txt"}, "ok": True, "result": "draft", "result_sha256": None}],
            "failed_call": {"tool": "write", "args": {"path": "notes.txt"}},
            "fail": {"kind": kind, "detail": "NOT run. E_REQ text: required by write."},
            "tools": [READ, WRITE], "git_head": None}


def answer(call):
    return "<think>\n- tool: write\n</think>\n<tool_call>\n" + json.dumps(call) + "\n</tool_call>"


ALTS = [{"name": "write", "arguments": {"path": "notes.txt", "text": "a"}},
        {"name": "write", "arguments": {"path": "notes.txt", "text": "b"}},
        {"name": "read", "arguments": {"path": "notes.txt"}}]


def fake_model(row, n):
    return [answer(c) for c in ALTS][:n]


def fake_oracle(cp, call, binary, root=None):
    ok = call["arguments"].get("text") == "b" and call["name"] == "write"
    return ok, "fake ok" if ok else "fake no"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestOwnerRule(unittest.TestCase):
    def test_a_file_with_a_local_line_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cp.jsonl")
            write_jsonl(p, [checkpoint("owner"), checkpoint("local", step=3)])
            with self.assertRaises(C.ChronosRefused) as e:
                C.read_checkpoints(p)
            self.assertIn("line 2", str(e.exception))
            self.assertIn("'local'", str(e.exception))
            self.assertIn("never enters the training", str(e.exception))

    def test_a_line_without_source_is_refused(self):
        cp = checkpoint()
        del cp["source"]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cp.jsonl")
            write_jsonl(p, [cp])
            with self.assertRaises(C.ChronosRefused):
                C.read_checkpoints(p)

    def test_every_entry_point_refuses_a_local_checkpoint(self):
        cp = checkpoint("local")
        with tempfile.TemporaryDirectory() as d:
            for call in (lambda: C.row_of(cp), lambda: C.counterfactuals(fake_model, cp, 3),
                         lambda: C.oracle(cp, ALTS[0], "/bin/true"), lambda: C.to_candidates(os.path.join(d, "c.jsonl"), cp, [(ALTS[0], True)]),
                         lambda: C.run([cp], fake_model, 3, "/bin/true", os.path.join(d, "c.jsonl"), oracle_fn=fake_oracle)):
                with self.assertRaises(C.ChronosRefused):
                    call()
            self.assertFalse(os.path.exists(os.path.join(d, "c.jsonl")))

    def test_the_command_refuses_before_it_loads_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            write_text(os.path.join(d, "task.json"), json.dumps({
                "name": "chr", "module": "t.py", "class": "T", "student": "none", "teacher": "none", "data": "data",
                "runs": "runs", "cache": os.path.join(d, "cache"), "checkpoints": "cp.jsonl", "test_sets": {}, "train_file": "train.jsonl"}))
            write_text(os.path.join(d, "t.py"), "from panto.tasks.chronos import ChronosTask\n\nclass T(ChronosTask):\n    pass\n")
            write_jsonl(os.path.join(d, "cp.jsonl"), [checkpoint("local")])
            with self.assertRaises(SystemExit) as e:
                cli.main(["chronos", "--task", d, "--n", "2", "--penelope-bin", "/bin/true"])
            self.assertIn("refused", str(e.exception))
            self.assertFalse(os.path.exists(os.path.join(d, "data", "candidates.jsonl")))


class TestChain(unittest.TestCase):
    def test_row_has_the_toolcall_format_with_no_gold_yet(self):
        row = C.row_of(checkpoint())
        self.assertEqual((row["id"], row["host"], row["tools"], row["gold"], row["kind"]), ("chronos-s1-2", "penelope", ["read", "write"], None, "call"))
        self.assertIn("Save the notes to notes.txt", row["request"])
        self.assertIn("Earlier calls in this turn:", row["request"])
        self.assertIn("read", row["request"].split("Earlier calls")[1])
        self.assertIn("The next call failed (schema)", row["request"])
        text = tc.user_text(row, {})
        self.assertIn('"name": "write"', text)
        self.assertTrue(text.endswith(row["request"]))

    def test_a_chronos_task_builds_no_rows_for_any_split(self):
        with tempfile.TemporaryDirectory() as d:
            write_jsonl(os.path.join(d, "cp.jsonl"), [checkpoint(), checkpoint(step=5)])
            spec = task_mod.TaskSpec({"name": "chr", "dir": d, "checkpoints": "cp.jsonl"})
            for split in ("train", "test", "dev"):
                with self.assertRaises(C.ChronosRefused):
                    C.ChronosTask(spec).build(split)
            self.assertEqual([r["id"] for r in (C.row_of(c) for c in C.read_checkpoints(spec.path("checkpoints")))],
                             ["chronos-s1-2", "chronos-s1-5"])

    def test_counterfactuals_parse_the_fake_model_and_keep_the_checkpoint_tools(self):
        got = C.counterfactuals(fake_model, checkpoint(), 3)
        self.assertEqual([c["arguments"].get("text") for c in got], ["a", "b", None])
        junk = lambda row, n: ["no call here", answer({"name": "teleport", "arguments": {}}), answer(ALTS[0]), answer(ALTS[0])]
        self.assertEqual(C.counterfactuals(junk, checkpoint(), 4), [ALTS[0]])

    def test_three_alternatives_one_verified_one_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "data", "candidates.jsonl")
            summary = C.run([checkpoint()], fake_model, 3, "unused", out, oracle_fn=fake_oracle)
            self.assertEqual((summary["generated"], summary["verified"], summary["written"]), (3, 1, 1))
            self.assertEqual(summary["refused"], {"fake no": 1, "another tool: the failed call used write": 1})
            rows = read_jsonl(out)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["gold"], ALTS[1])
            self.assertEqual((r["kind"], r["source"], r["checkpoint"], r["host"]), ("call", "owner", "s1:2", "penelope"))
            self.assertEqual(r["origin"], "chronos")
            # a second run adds nothing: the id is there
            C.run([checkpoint()], fake_model, 3, "unused", out, oracle_fn=fake_oracle)
            self.assertEqual(len(read_jsonl(out)), 1)

    def test_panto_filter_and_the_training_target_take_the_row_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "candidates.jsonl")
            C.run([checkpoint()], fake_model, 3, "unused", out, oracle_fn=fake_oracle)
            rows = read_jsonl(out)
            task = C.ChronosTask(task_mod.TaskSpec({"name": "chr", "dir": d}))
            kept, dropped = filter_rows(task, rows, {})
            self.assertEqual((len(kept), dropped), (1, {}))
            self.assertTrue(tc.target(kept[0]).endswith(json.dumps(ALTS[1], ensure_ascii=False)))
            self.assertEqual(task.dedup_key(kept[0]), kept[0]["request"].strip().lower())

    def test_to_candidates_writes_only_verified_calls(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.jsonl")
            self.assertEqual(C.to_candidates(out, checkpoint(), [(ALTS[0], False), (ALTS[1], False)]), 0)
            self.assertFalse(os.path.exists(out))


def chronos_task_dir(d, candidates=None, train=None):
    write_text(os.path.join(d, "task.json"), json.dumps({
        "name": "chr", "module": "t.py", "class": "T", "student": "none", "teacher": "none", "data": "data",
        "runs": "runs", "cache": os.path.join(d, "cache"), "checkpoints": "cp.jsonl", "test_sets": {"main": "test.jsonl"},
        "train_file": "train.jsonl"}))
    write_text(os.path.join(d, "t.py"), "from panto.tasks.chronos import ChronosTask\n\nclass T(ChronosTask):\n    pass\n")
    write_jsonl(os.path.join(d, "cp.jsonl"), [checkpoint()])
    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    if candidates is not None:
        write_jsonl(os.path.join(d, "data", "candidates.jsonl"), candidates)
    if train is not None:
        write_jsonl(os.path.join(d, "data", "train.jsonl"), train)


class TestWiring(unittest.TestCase):
    def test_panto_data_refuses_a_chronos_task_and_leaves_the_candidates(self):
        for split in ("train", "test", "dev"):
            with tempfile.TemporaryDirectory() as d:
                good = dict(C.row_of(checkpoint()), gold=ALTS[1])
                chronos_task_dir(d, candidates=[good])
                before = open(os.path.join(d, "data", "candidates.jsonl"), encoding="utf-8").read()
                with self.assertRaises(SystemExit) as e:
                    cli.main(["data", d, "--split", split])
                self.assertIn("panto chronos", str(e.exception))
                self.assertEqual(open(os.path.join(d, "data", "candidates.jsonl"), encoding="utf-8").read(), before)
                self.assertFalse(os.path.exists(os.path.join(d, "data", "test.jsonl")))

    def test_filter_and_train_refuse_rows_without_the_owner_source(self):
        good = dict(C.row_of(checkpoint()), gold=ALTS[1])
        foreign = dict(good, id="x", source="local")
        with tempfile.TemporaryDirectory() as d:
            chronos_task_dir(d, candidates=[good, foreign], train=[foreign])
            with self.assertRaises(SystemExit) as e:
                cli.main(["filter", d])
            self.assertIn("refused", str(e.exception))
            self.assertIn("row 2", str(e.exception))
            self.assertFalse(os.path.exists(os.path.join(d, "data", "filter_check.json")))
            with self.assertRaises(SystemExit) as e:
                cli.main(["train", d, "--run", "r1"])
            self.assertIn("source 'local'", str(e.exception))
        with tempfile.TemporaryDirectory() as d:
            chronos_task_dir(d, candidates=[good])
            C.require_owner_file(os.path.join(d, "data", "candidates.jsonl"))

    def test_the_rows_say_owner_and_chronos(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.jsonl")
            C.run([checkpoint()], fake_model, 3, "unused", out, oracle_fn=fake_oracle)
            for r in read_jsonl(out):
                self.assertEqual((r["source"], r["origin"]), ("owner", "chronos"))
            C.require_owner_rows(read_jsonl(out))
            with self.assertRaises(C.ChronosRefused):
                C.require_owner_rows([{"source": "chronos"}])


class TestRepairable(unittest.TestCase):
    def test_a_schema_failure_takes_only_the_same_tool(self):
        other = {"name": "read", "arguments": {"path": "notes.txt"}}
        self.assertEqual(C.repairable(checkpoint(), other)[0], False)
        self.assertIn("another tool", C.repairable(checkpoint(), other)[1])
        self.assertEqual(C.repairable(checkpoint(), ALTS[1])[0], True)
        cp = checkpoint(kind="tool_error")
        self.assertEqual((C.repairable(cp, other)[0], C.repairable(cp, ALTS[1])[0]), (False, True))
        # the real oracle is not even asked for another tool
        asked = []
        def spy(cp_, call, binary, root=None):
            asked.append(call["name"])
            return True, "ok"
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.jsonl")
            summary = C.run([checkpoint()], lambda row, n: [answer(other), answer(ALTS[1])], 2, "unused", out, oracle_fn=spy)
            self.assertEqual(asked, ["write"])
            self.assertEqual((summary["verified"], summary["written"]), (1, 1))
            self.assertEqual([r["gold"]["name"] for r in read_jsonl(out)], ["write"])
        self.assertEqual(C.oracle(checkpoint(), other, "/bin/false")[0], False)

    def test_gate_and_test_never_give_a_candidate(self):
        for kind in ("gate", "test"):
            cp = checkpoint(kind=kind)
            self.assertEqual(C.repairable(cp, ALTS[1])[0], False)
            self.assertEqual(C.oracle(cp, ALTS[1], "/bin/true")[0], False, "a binary that says exit 0 does not matter")
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, "c.jsonl")
                summary = C.run([cp], fake_model, 3, "unused", out, oracle_fn=lambda *a, **k: (True, "yes"))
                self.assertEqual((summary["verified"], summary["written"]), (0, 0))
                self.assertEqual(C.to_candidates(out, cp, [(ALTS[1], True)]), 0)
                self.assertFalse(os.path.exists(out))
        self.assertIn("security rule", C.repairable(checkpoint(kind="gate"), ALTS[1])[1])


@unittest.skipUnless(os.environ.get("PENELOPE_BIN"), "PENELOPE_BIN names no penelope binary")
class TestRealOracle(unittest.TestCase):
    def test_exit_0_1_and_3_through_the_binary(self):
        binary = os.environ["PENELOPE_BIN"]
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, ".penelope")
            os.makedirs(root)
            good = {"name": "write", "arguments": {"path": "notes.txt", "text": "x"}}
            self.assertEqual(C.oracle(checkpoint(), good, binary, root)[0], True)
            ok, reason = C.oracle(checkpoint(), {"name": "write", "arguments": {"path": "notes.txt"}}, binary, root)
            self.assertFalse(ok)
            self.assertIn("schema", reason)
            ok, reason = C.oracle(checkpoint(kind="test"), good, binary, root)
            self.assertEqual((ok, reason), (False, "needs a test run"))
            self.assertEqual(C.oracle(checkpoint(), {"name": "teleport", "arguments": {}}, binary, root)[0], False)


if __name__ == "__main__":
    unittest.main()
