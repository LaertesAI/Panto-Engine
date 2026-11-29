"""Task kind: tool calling. The model reads a host line, the installed plugins, a tool list and one request.
It writes at most 3 short thought bullets and then one JSON call, or {"name": null} when no listed tool fits.

Row fields: id, host (penelope | claude-code | none), plugins (list), tools (list of names in the catalog), request,
gold ({"name": ..., "arguments": {...}} or {"name": null}), kind (call | null | no_memory | plugins), plus free
fields for subsets (lang, held_out, tool, source).

Answer with thought (think=True):
  <think>
  - host: penelope, memory yes
  - tool: read
  - args: path, offset
  </think>
  {"name": "read", "arguments": {"path": "src/main.rs", "offset": 40}}
Answer without thought: the JSON line alone.
"""
import json
import math

MEMORY_TOOLS = ("memory_go", "memory_note", "memory_map")
HOST_MEMORY = {"penelope": True, "claude-code": False, "none": False}

SYSTEM = (
    "You are Nostos, the tool caller of Laertes. You get the host you run in, the installed plugins, a list of tools "
    "as JSON schemas and one request. You never answer the request yourself.\n"
    "First write at most 3 short bullets inside <think></think>: the host and whether it has memory, the tool you pick, "
    "the arguments you fill. Then write exactly one JSON object.\n"
    "If one listed tool fits, write {\"name\": \"<tool>\", \"arguments\": {...}} with only the arguments the request "
    "states. If no listed tool fits, write {\"name\": null}.\n"
    "Memory (memory_go, memory_note, memory_map) exists only when the host is penelope. Outside penelope a request "
    "for memory gets {\"name\": null}. The tool plugins lists the installed plugins on every host.")

SYSTEM_NOTHINK = SYSTEM.replace(
    "First write at most 3 short bullets inside <think></think>: the host and whether it has memory, the tool you pick, "
    "the arguments you fill. Then write exactly one JSON object.", "Write exactly one JSON object and nothing else.")


# Native format for Qwen3 bases (task.json "format": "qwen3_native"): the Qwen3 chat template with tools=[...],
# the Nostos header in the system prompt, the request as the user message. The answer keeps the 3 thought bullets,
# then one <tool_call> block per call (several for parallel calls) or a line "none: <reason>" without any block.
SYSTEM_NATIVE = (
    "You are Nostos, the tool caller of Laertes. You get the host you run in, its memory, the installed plugins, the "
    "tools and one request. You never answer the request yourself.\n"
    "First write at most 3 short bullets inside <think></think>: the host and whether it has memory, the tools you "
    "pick, the arguments you fill. Then write one <tool_call> block per call, with only the arguments the request "
    "states, formatted as the parameter descriptions demand. If no listed tool fits or a required argument is missing, "
    "write no block and one line \"none: <reason>\".\n"
    "Memory (memory_go, memory_note, memory_map) exists only when the host is penelope. Outside penelope a request "
    "for memory gets no call. The tool plugins lists the installed plugins on every host.")


def native_tools(schemas):
    return [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                              "parameters": s["inputSchema"]}} for s in schemas]


def native_system(host, plugins):
    mem = "yes" if HOST_MEMORY.get(host, False) else "no"
    return f"{SYSTEM_NATIVE}\n\nHost: {host}\nMemory: {mem}\nPlugins: {', '.join(plugins or []) or 'none'}"


def gold_calls(row):
    """The calls of a row: row["gold_calls"] for parallel rows, else the one gold call, [] for gold null."""
    if row.get("gold_calls"):
        return row["gold_calls"]
    return [] if row["gold"]["name"] is None else [row["gold"]]


def target_native(row, think=True):
    calls = gold_calls(row)
    head = ""
    if think:
        host = row["host"]
        lines = [f"- host: {host}, memory {'yes' if HOST_MEMORY.get(host, False) else 'no'}"]
        if calls:
            lines.append("- tool: " + ", ".join(c["name"] for c in calls))
            lines.append("- args: " + "; ".join(", ".join(c.get("arguments", {})) or "none" for c in calls))
        else:
            lines.append(f"- tool: none, {null_reason(row)}")
        head = "<think>\n" + "\n".join(lines) + "\n</think>\n\n"
    if not calls:
        return head + f"none: {null_reason(row)}"
    return head + "\n".join("<tool_call>\n" + json.dumps(c, ensure_ascii=False) + "\n</tool_call>" for c in calls)


def null_reason(row):
    return {"no_memory": "memory needs penelope", "missing_info": "a required argument is missing"}.get(
        row.get("kind"), "no listed tool fits")


def parse_native(text):
    """All <tool_call> blocks after the thought. Returns (calls or None, strict_ok); [] for an answer "none: ...".
    None when the answer holds neither a block nor a none line."""
    import re
    _, rest = split_output(text)
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", rest, re.DOTALL)
    if not blocks:
        return ([], True) if rest.lstrip().lower().startswith("none") else (None, False)
    calls, strict = [], True
    for b in blocks:
        try:
            c = norm_call(json.loads(b))
        except Exception:
            c = None
        if c is None or c["name"] is None:
            strict = False
            continue
        calls.append(c)
    return calls, strict and bool(calls)


def native_as_call(text):
    """The native answer as one call in the classic form, for the scoring of single-call rows."""
    calls, strict = parse_native(text)
    if calls is None:
        return None, False
    if not calls:
        return {"name": None}, strict
    return calls[0], strict and len(calls) == 1


# ---------------- prompt and target ----------------
def tool_line(schema):
    return json.dumps({"name": schema["name"], "description": schema["description"],
                       "parameters": schema["inputSchema"]}, ensure_ascii=False)


def schemas_of(row, catalog):
    """The schemas of a row: inline in row["schemas"] (external data sets), else from the catalog by name."""
    if row.get("schemas"):
        return row["schemas"]
    return [catalog[n] for n in row["tools"]]


def user_text(row, catalog):
    mem = "yes" if HOST_MEMORY.get(row["host"], False) else "no"
    plugins = ", ".join(row.get("plugins") or []) or "none"
    tools = "\n".join(tool_line(s) for s in schemas_of(row, catalog))
    return f"Host: {row['host']}\nMemory: {mem}\nPlugins: {plugins}\nTools:\n{tools}\n\nRequest: {row['request']}"


def messages(row, catalog, think=True):
    return [{"role": "system", "content": SYSTEM if think else SYSTEM_NOTHINK},
            {"role": "user", "content": user_text(row, catalog)}]


def think_text(row):
    host = row["host"]
    lines = [f"- host: {host}, memory {'yes' if HOST_MEMORY.get(host, False) else 'no'}"]
    name = row["gold"]["name"]
    if name is None:
        why = {"no_memory": "memory needs penelope", "missing_info": "a required argument is missing"}.get(
            row.get("kind"), "no listed tool fits")
        lines.append(f"- tool: none, {why}")
    else:
        lines.append(f"- tool: {name}")
        args = list(row["gold"].get("arguments", {}))
        lines.append("- args: " + (", ".join(args) if args else "none"))
    return "<think>\n" + "\n".join(lines) + "\n</think>\n"


def call_text(gold):
    return json.dumps(gold, ensure_ascii=False)


def target(row, think=True):
    return (think_text(row) if think else "") + call_text(row["gold"])


# ---------------- parsing ----------------
def _norm(v):
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items())}
    return v


def norm_call(obj):
    """A call in normal form, or None if the object is no call. Booleans and integers stay apart (True is not 1)."""
    if not isinstance(obj, dict) or "name" not in obj:
        return None
    if obj["name"] is None:
        return {"name": None}
    if not isinstance(obj["name"], str):
        return None
    args = obj.get("arguments", {})
    if not isinstance(args, dict):
        return None
    return {"name": obj["name"].strip(), "arguments": _norm(args)}


def split_output(text):
    """(thought, rest). Without a closed <think> block the thought is empty and the rest is the whole text."""
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    return "", text.strip()


def parse_call(text):
    """The call after the thought: the rest must be one JSON object (strict). Returns (call or None, strict_ok)."""
    _, rest = split_output(text)
    try:
        c = norm_call(json.loads(rest))
        if c is not None:
            return c, True
    except Exception:
        pass
    i = rest.find("{")
    while i != -1:                                       # lenient: the first JSON object with a key name
        try:
            obj, _ = json.JSONDecoder().raw_decode(rest[i:])
            c = norm_call(obj)
            if c is not None:
                return c, False
        except Exception:
            pass
        i = rest.find("{", i + 1)
    return None, False


def _typed(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def same_call(a, b):
    return a is not None and b is not None and _typed(a) == _typed(b)


# ---------------- scoring ----------------
def _loose(v):
    if isinstance(v, str):
        return "".join(c for c in v.lower() if c not in " ,./-_*^'\"")
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_loose(x) for x in v]
    if isinstance(v, dict):
        return {k: _loose(x) for k, x in v.items()}
    return v


def accepted(call, accept):
    """Check of the Berkeley Function Calling Leaderboard (AST category): the name matches, every given argument is
    one of the allowed values (strings without case and punctuation, 5 equals 5.0), an argument may be left out only
    when "" is allowed, and no argument outside the answer key appears."""
    if call is None or call.get("name") != accept["name"]:
        return False
    args, allow = call.get("arguments", {}), accept["args"]
    if any(k not in allow for k in args):
        return False
    for k, opts in allow.items():
        if k not in args:
            if "" not in opts:
                return False
            continue
        if not any(_loose(args[k]) == _loose(o) for o in opts if o != ""):
            return False
    return True


def score_row(row, output, native=False):
    """Measures of one answer. call_ok is the main measure: the whole call equals the gold call (strict JSON).
    A row with "accept" (answer key of an external benchmark) is checked with accepted() instead.
    native: the answer is in the Qwen3 native format (parse_native), scored by its first call."""
    gold = norm_call(row["gold"])
    call, strict = native_as_call(output) if native else parse_call(output)
    if row.get("accept"):
        s = {"valid_json": call is not None and strict}
        s["name_ok"] = call is not None and call["name"] == row["accept"]["name"]
        s["call_ok"] = s["valid_json"] and accepted(call, row["accept"])
        thought, _ = split_output(output)
        s["host_ok"] = None
        s["listed"] = call is None or call["name"] is None or call["name"] in row["tools"]
        s["category"] = "right" if s["call_ok"] else category({"name": row["accept"]["name"], "arguments": {}}, call,
                                                              dict(s, args_missing=[], args_extra=[]))
        return s
    thought, _ = split_output(output)
    s = {"valid_json": call is not None and strict}
    s["name_ok"] = call is not None and call["name"] == gold["name"]
    s["call_ok"] = s["valid_json"] and same_call(call, gold)
    host_line = f"- host: {row['host']}, memory {'yes' if HOST_MEMORY.get(row['host'], False) else 'no'}"
    s["host_ok"] = host_line in thought if thought else None
    s["listed"] = call is None or call["name"] is None or call["name"] in row["tools"]
    if gold["name"] is not None and s["name_ok"]:
        g, p = gold["arguments"], call["arguments"]
        s["args_missing"] = sorted(k for k in g if k not in p)
        s["args_extra"] = sorted(k for k in p if k not in g)
        s["args_wrong"] = sorted(k for k in g if k in p and _typed(g[k]) != _typed(p[k]))
    s["category"] = category(gold, call, s)
    return s


def category(gold, call, s):
    if s["call_ok"]:
        return "right"
    if call is None:
        return "invalid_json"
    if not s["valid_json"]:
        return "words_around_json"
    if gold["name"] is None:
        return "called_but_none_fits" if call["name"] in (None, "") or s["listed"] else "invented_tool"
    if call["name"] is None:
        return "said_none_but_tool_fits"
    if not s["listed"]:
        return "invented_tool"
    if call["name"] != gold["name"]:
        return "wrong_tool"
    if s.get("args_missing"):
        return "argument_missing"
    if s.get("args_extra"):
        return "argument_extra"
    return "argument_value"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


SUBSETS = {
    "all": lambda r: True,
    "call": lambda r: r["gold"]["name"] is not None,
    "none_fits": lambda r: r.get("kind") == "null",
    "no_memory": lambda r: r.get("kind") == "no_memory",
    "missing_info": lambda r: r.get("kind") == "missing_info",
    "plugins": lambda r: r.get("kind") == "plugins",
    "held_out": lambda r: bool(r.get("held_out")),
    "host_penelope": lambda r: r["host"] == "penelope",
    "host_claude_code": lambda r: r["host"] == "claude-code",
    "host_none": lambda r: r["host"] == "none",
    "lang_de": lambda r: r.get("lang") == "de",
    "lang_en": lambda r: r.get("lang") == "en",
}
for _src in ("simple", "multiple", "irrelevance", "live_simple", "live_multiple", "live_irrelevance",
             "cannot_answer", "request_for_info", "tool_call"):
    SUBSETS["src_" + _src] = (lambda name: lambda r: r.get("source") == name)(_src)


def aggregate(rows, scores):
    out = {}
    for name, f in SUBSETS.items():
        idx = [i for i, r in enumerate(rows) if f(r)]
        if not idx:
            continue
        n = len(idx)
        m = {"n": n}
        for key in ("call_ok", "name_ok", "valid_json"):
            k = sum(bool(scores[i][key]) for i in idx)
            m[key] = k
            m[key + "_rate"] = round(k / n, 4)
        m["call_ok_ci95"] = wilson(m["call_ok"], n)
        hk = [scores[i]["host_ok"] for i in idx if scores[i]["host_ok"] is not None]
        if hk:
            m["host_ok_rate"] = round(sum(hk) / len(hk), 4)
        out[name] = m
    cats = {}
    for s in scores:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    out["categories"] = dict(sorted(cats.items(), key=lambda x: -x[1]))
    return out


# ---------------- constrained decoding of the name ----------------
class NameGuard:
    """After the thought, the call may only start as {"name": null} or {"name": "<listed tool>", "arguments": .
    The check works on text: of the 64 most likely tokens only those that keep the text a prefix of an allowed start
    survive. When none survives, the next token of the nearest allowed start is forced. Arguments stay free."""

    def __init__(self, tok, names, think=True, topk=64):
        self.tok, self.think, self.topk = tok, think, topk
        self.starts = ['{"name": null}'] + ['{"name": "%s", "arguments": ' % n for n in names]

    def rest(self, text):
        if self.think:
            if "</think>" not in text:
                return None
            text = text.split("</think>", 1)[1]
        return text.lstrip()

    def allowed(self, prefix):
        return [s for s in self.starts if s.startswith(prefix) or prefix.startswith(s)]

    def done(self, prefix):
        return any(prefix.startswith(s) for s in self.starts)

    def filter(self, gen_text, scores_row):
        """scores_row: 1-d tensor of logits. Changes it in place and returns it."""
        import torch
        prefix = self.rest(gen_text)
        if prefix is None or self.done(prefix):
            return scores_row
        cand = torch.topk(scores_row, self.topk).indices.tolist()
        keep = []
        for t in cand:
            piece = self.tok.decode([t])
            nxt = (prefix + piece) if prefix else piece.lstrip()
            if nxt and self.allowed(nxt):
                keep.append(t)
        if not keep:
            opts = self.allowed(prefix) or self.starts
            want = opts[0][len(prefix):]
            keep = self.tok(want, add_special_tokens=False).input_ids[:1]
        mask = torch.full_like(scores_row, float("-inf"))
        idx = torch.tensor(keep, device=scores_row.device)
        mask[idx] = scores_row[idx]
        scores_row.copy_(mask)
        return scores_row


def json_closed_after_think(text, think=True):
    """True once the JSON object after the thought has closed its last brace outside a string."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    elif think and not text.lstrip().startswith("{"):
        return False                                     # still inside the thought
    depth, in_str, esc, opened = 0, False, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
            opened = True
        elif ch == "}":
            depth -= 1
            if opened and depth <= 0:
                return True
    return False


class ToolCallTask:
    """Base class of a tool-call task. A subclass sets self.catalog and implements build(split)."""
    kind = "toolcall"

    def __init__(self, spec):
        self.spec = spec
        self.catalog = {}
        self.native = spec.get("format") == "qwen3_native"

    # data
    def build(self, split, **kw):
        raise NotImplementedError

    def teacher_shots(self):
        """Worked examples for the teacher prompt: a list of rows. Never rows of a test set."""
        return []

    # prompts
    def prompt(self, tok, row, think=True):
        if self.native:
            msgs = [{"role": "system", "content": native_system(row["host"], row.get("plugins"))},
                    {"role": "user", "content": row["request"]}]
            return tok.apply_chat_template(msgs, tools=native_tools(schemas_of(row, self.catalog)), tokenize=False,
                                           add_generation_prompt=True)
        return tok.apply_chat_template(messages(row, self.catalog, think), tokenize=False, add_generation_prompt=True)

    def teacher_prompt(self, tok, row, think=True):
        msgs = [{"role": "system", "content": SYSTEM if think else SYSTEM_NOTHINK}]
        for shot in self.teacher_shots():
            msgs.append({"role": "user", "content": user_text(shot, self.catalog)})
            msgs.append({"role": "assistant", "content": target(shot, think)})
        msgs.append({"role": "user", "content": user_text(row, self.catalog)})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def target(self, row, think=True):
        return target_native(row, think) if self.native else target(row, think)

    # decoding
    def guard(self, tok, row, think=True):
        return None if self.native else NameGuard(tok, row["tools"], think)

    def finished(self, text, think=True):
        if self.native:
            return False                                 # several blocks possible: the end token stops the answer
        return json_closed_after_think(text, think)

    # scoring
    def score(self, row, output):
        return score_row(row, output, native=self.native)

    def aggregate(self, rows, scores):
        return aggregate(rows, scores)

    def dedup_key(self, row):
        return row["request"].strip().lower()
