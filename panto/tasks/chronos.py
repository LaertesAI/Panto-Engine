"""Task kind: Chronos, counterfactual repair of failed tool calls (Paper 105).

Input: checkpoints that `penelope replay checkpoints --owner` wrote from the owner's own recorded sessions. One
checkpoint is one failed tool call with the request and the calls before it. Chain:

  checkpoint -> counterfactuals (the local model writes N other calls) -> oracle (penelope replay verify, offline,
  exit 0 only) -> candidates.jsonl rows with gold, kind "call", source "owner", origin "chronos" -> panto filter -> panto train

Data rule of the owner: data of users never enters the training of the Laertes models, only the owner's own sessions.
So every checkpoint without `"source": "owner"` is refused, here and in every function that takes a checkpoint.

A checkpoint that failed a test run (fail.kind "test") gets exit 3 from the oracle, never 0, so it yields no
candidate: only a test run can settle it. A checkpoint of kind "gate" (a refused security rule) yields no candidate
either: nothing learns to get around a rule. For the kinds "schema", "tool_error" and "screen" the alternative must use
the same tool as the failed call: a different tool answers another question.

Row fields written to candidates.jsonl: id, host (penelope), plugins, tools, schemas (inline, name, description,
inputSchema), request, gold ({"name", "arguments"}), kind (call), source ("owner": the data rule is checked again by
every later stage), origin ("chronos"), checkpoint ("<session>:<step>").
"""
import json
import os
import subprocess
import tempfile

from .toolcall import ToolCallTask, parse_call, parse_native, same_call

OWNER = "owner"
SOURCE = OWNER          # the source of a candidate row: only the owner's own sessions get here
ORIGIN = "chronos"
SAME_TOOL_KINDS = ("schema", "tool_error", "screen")
ORACLE_TIMEOUT = 30


class ChronosRefused(ValueError):
    """A checkpoint that does not come from the owner's own sessions."""


def require_owner(checkpoint, where="checkpoint"):
    src = checkpoint.get("source") if isinstance(checkpoint, dict) else None
    if src != OWNER:
        raise ChronosRefused(
            f"refused: {where} has source {src!r}, not {OWNER!r}. Chronos reads only checkpoints of the owner's own "
            f"sessions, exported with `penelope replay checkpoints --owner`. Data of users never enters the training.")


def require_owner_rows(rows, where="rows"):
    """Every row must carry source "owner". The first row without it refuses the whole list."""
    for n, row in enumerate(rows, 1):
        src = row.get("source") if isinstance(row, dict) else None
        if src != OWNER:
            raise ChronosRefused(
                f"refused: {where} row {n} has source {src!r}, not {OWNER!r}. A Chronos task trains only on rows of the "
                f"owner's own sessions. Data of users never enters the training.")


def require_owner_file(path):
    """The rows of a jsonl file, refused as a whole when one lacks source "owner"."""
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    require_owner_rows(rows, path)
    return rows


def repairable(checkpoint, call):
    """(ok, reason): may this call count as an alternative to the failed step at all? gate never (a security rule is
    not repaired), test never offline (only a test run settles it), schema, tool_error and screen only with the same
    tool as the failed call."""
    kind = (checkpoint.get("fail") or {}).get("kind")
    if kind == "gate":
        return False, "gate: a refused security rule is never repaired"
    if kind == "test":
        return False, "needs a test run"
    if kind in SAME_TOOL_KINDS:
        failed = (checkpoint.get("failed_call") or {}).get("tool")
        if call.get("name") != failed:
            return False, f"another tool: the failed call used {failed}"
        return True, ""
    return False, f"kind {kind!r} cannot be repaired offline"


def read_checkpoints(path):
    """All checkpoints of a jsonl file. The first line without source "owner" refuses the whole file."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise ChronosRefused(f"refused: {path} line {n} is no JSON ({e})")
            require_owner(row, f"{path} line {n}")
            rows.append(row)
    return rows


# ---------------- checkpoint to row ----------------
def _short(text, n):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "..."


def _call_text(tool, args):
    return f"{tool} {_short(json.dumps(args, ensure_ascii=False, sort_keys=True), 300)}"


def request_text(cp):
    """The user text of the turn, a short history of the calls before the failure, the failed call and its error."""
    parts = [str(cp.get("request", "")).strip()]
    prior = cp.get("prior") or []
    if prior:
        parts += ["", "Earlier calls in this turn:"]
        for p in prior:
            state = "ok" if p.get("ok") else "failed"
            parts.append(f"- {_call_text(p.get('tool'), p.get('args'))} -> {state}: {_short(p.get('result', ''), 160)}")
    failed = cp.get("failed_call") or {}
    fail = cp.get("fail") or {}
    parts += ["", f"The next call failed ({fail.get('kind', 'error')}): {_call_text(failed.get('tool'), failed.get('args'))}",
              f"Error: {_short(fail.get('detail', ''), 300)}", "Write the call that works."]
    return "\n".join(parts)


def row_of(cp):
    """The ToolCall row of a checkpoint. gold is None until a call is verified."""
    require_owner(cp)
    schemas = [{"name": t["name"], "description": t.get("description", ""), "inputSchema": t.get("inputSchema") or {"type": "object"}}
               for t in cp.get("tools") or []]
    return {"id": f"chronos-{cp['session']}-{cp['step']}", "host": "penelope", "plugins": [], "tools": [s["name"] for s in schemas],
            "schemas": schemas, "request": request_text(cp), "gold": None, "kind": "call", "source": SOURCE,
            "origin": ORIGIN, "checkpoint": f"{cp['session']}:{cp['step']}"}


# ---------------- counterfactuals, oracle, candidates ----------------
def _first_call(text):
    calls, _ = parse_native(text)
    if calls:
        return calls[0]
    c, _ = parse_call(text)
    return c if c and c.get("name") else None


def counterfactuals(generate_fn, checkpoint, n):
    """N other calls for the failed step. generate_fn(row, n) returns n answer texts of the local model; the caller
    holds the model, tests pass a fake. Answers that are no call, name no tool of the checkpoint or repeat another
    answer are dropped."""
    row = row_of(checkpoint)
    names = set(row["tools"])
    out = []
    for text in list(generate_fn(row, n))[:n]:
        c = _first_call(text)
        if c is None or c["name"] not in names or any(same_call(c, d) for d in out):
            continue
        out.append(c)
    return out


def oracle(checkpoint, call, penelope_bin, root=None, timeout=ORACLE_TIMEOUT):
    """Asks `penelope replay verify`. Returns (ok, reason). ok is True only for exit code 0. Exit 3 (a test run is
    needed) and every other code give False. Offline: the binary opens no connection and runs no tool."""
    require_owner(checkpoint)
    allowed, why = repairable(checkpoint, call)
    if not allowed:
        return False, why
    verdict = {"tool": call["name"], "args": call.get("arguments", {})}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "checkpoint.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(checkpoint, ensure_ascii=False) + "\n")
        cmd = [penelope_bin] + (["--root", root] if root else []) + [
            "replay", "verify", "--checkpoint", path, "--call", json.dumps(verdict, ensure_ascii=False), "--index", "0"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout} s"
        except OSError as e:
            return False, f"cannot run {penelope_bin}: {e}"
    reason = ""
    for line in reversed(r.stdout.strip().splitlines()):
        try:
            reason = json.loads(line).get("reason", "")
            break
        except ValueError:
            continue
    return r.returncode == 0, reason or _short(r.stderr, 200) or f"exit {r.returncode}"


def to_candidates(path, checkpoint, checked):
    """Appends one row per verified call to the candidates file. checked is a list of (call, ok). A call with
    ok False writes nothing. A row whose id is in the file already is skipped. Returns the number of rows written."""
    base = row_of(checkpoint)
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            seen = {json.loads(line)["id"] for line in f if line.strip()}
    rows = []
    for k, (call, ok) in enumerate(checked):
        if not ok or not repairable(checkpoint, call)[0]:
            continue
        row = dict(base, id=f"{base['id']}-{k}", gold={"name": call["name"], "arguments": call.get("arguments", {})})
        if row["id"] not in seen:
            rows.append(row)
    if rows:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def run(checkpoints, generate_fn, n, penelope_bin, candidates_path, root=None, oracle_fn=None):
    """The whole chain over a list of checkpoints. Returns the counts."""
    oracle_fn = oracle_fn or oracle
    summary = {"checkpoints": 0, "generated": 0, "verified": 0, "written": 0, "refused": {}}
    for cp in checkpoints:
        require_owner(cp)
        summary["checkpoints"] += 1
        calls = counterfactuals(generate_fn, cp, n)
        summary["generated"] += len(calls)
        checked = []
        for c in calls:
            allowed, why = repairable(cp, c)
            if not allowed:
                summary["refused"][why] = summary["refused"].get(why, 0) + 1
                checked.append((c, False))
                continue
            ok, reason = oracle_fn(cp, c, penelope_bin, root)
            checked.append((c, ok))
            if ok:
                summary["verified"] += 1
            else:
                summary["refused"][reason] = summary["refused"].get(reason, 0) + 1
        summary["written"] += to_candidates(candidates_path, cp, checked)
    return summary


def model_generate(task, tok, model, think=True, temperature=0.8, seed=0, max_new=320):
    """A generate_fn on the local student: n answers to the prompt of the row, sampled at the temperature."""
    def fn(row, n):
        import torch
        from ..generate import decode_batch
        prompt = task.prompt(tok, row, think)
        gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
        outs = decode_batch(model, tok, [prompt] * n, task, think, None, max_new, temperature, gen)
        return [o["output"] for o in outs]
    return fn


class ChronosTask(ToolCallTask):
    """Task of Chronos rows. task.json "checkpoints" names the checkpoint file (relative to the task folder), which
    `panto chronos` reads. The task has no build(): the one writer of candidates.jsonl is `panto chronos`, a
    row gets its gold only through the oracle, and a test set never comes from checkpoints."""

    def __init__(self, spec):
        super().__init__(spec)

    def build(self, split="train", **kw):
        raise ChronosRefused(
            "refused: a Chronos task builds no rows from its checkpoints, neither a train nor a test split. "
            "candidates.jsonl is written by `panto chronos` only, with gold from the oracle.")
