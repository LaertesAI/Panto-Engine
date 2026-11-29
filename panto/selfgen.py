"""selfgen: training targets written by the untrained student itself (native format only).

For every training row with a gold call, the thought of the gold target is given, and the untrained student writes
the call blocks after it. When every block equals a gold call (same_call, same count), the row keeps the student's
own text as its target. The other rows keep the gold target. Training on text the base model already writes moves
the weights less, so less of the base model's general tool calling is lost (r9-q3 lost 8 to 33 points against
untrained Qwen3-0.6B on official BFCL, 28.11.2026).

Output: a jsonl of {"id", "target"} for panto train --targets, and a summary json next to it.
"""
import os
import time

import torch

from .generate import batches_by_length, decode_batch
from .gpu import Timer, log_job
from .io import now, read_jsonl, write_json, write_jsonl
from .models import load_student, load_tok


def calls_match(task_mod, row, text):
    """True when the answer blocks of text equal the gold calls of row (order free, same count)."""
    calls, strict = task_mod.parse_native(text)
    gold = [task_mod.norm_call(c) for c in task_mod.gold_calls(row)]
    if not strict or calls is None or len(calls) != len(gold) or not gold:
        return False
    left = list(gold)
    for c in calls:
        hit = next((g for g in left if task_mod.same_call(task_mod.norm_call(c), g)), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


def run(task, out_path, think=True, limit=0, batch_size=8, token_budget=6000, max_new=320, sources=None):
    from .tasks import toolcall as T
    if not getattr(task, "native", False):
        raise SystemExit("selfgen needs a task in the native format (task.json \"format\": \"qwen3_native\")")
    spec = task.spec
    t0 = time.time()
    rows = read_jsonl(os.path.join(spec.path("data"), spec["train_file"]))
    rows = [r for r in rows if T.gold_calls(r) and (not sources or r.get("source") in sources)]
    if limit:
        rows = rows[:limit]
    tok = load_tok(spec["student"])
    model = load_student(spec["student"])
    prefixes, prompts = [], []
    for r in rows:
        full = task.target(r, think)
        prefix = full[:full.index("<tool_call>")]
        prefixes.append(prefix)
        prompts.append(task.prompt(tok, r, think) + prefix)
    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    outs = [None] * len(rows)
    with Timer() as t:
        for idx in batches_by_length(lens, batch_size, token_budget):
            for i, o in zip(idx, decode_batch(model, tok, [prompts[i] for i in idx], task, think, None, max_new)):
                outs[i] = o["output"]
    keep, same, by_src = [], 0, {}
    for r, prefix, o in zip(rows, prefixes, outs):
        text = prefix + o.strip()
        ok = calls_match(T, r, text)
        s = by_src.setdefault(r.get("source", "?"), [0, 0])
        s[0] += 1
        s[1] += ok
        if not ok:
            continue
        if text == task.target(r, think):
            same += 1
            continue
        keep.append({"id": r["id"], "target": text})
    write_jsonl(out_path, keep)
    meta = dict(stage="selfgen", time=now(), base=spec["student"], sources=sorted(sources or []), rows=len(rows), right=sum(v[1] for v in by_src.values()),
                identical_to_gold=same, replaced=len(keep), seconds=round(t.s, 1),
                right_by_source={k: f"{v[1]}/{v[0]}" for k, v in sorted(by_src.items())})
    write_json(os.path.splitext(out_path)[0] + ".json", meta)
    log_job(os.path.dirname(out_path), "selfgen", time.time() - t0, rows=len(rows))
    print(meta, flush=True)
    del model
    torch.cuda.empty_cache()
    return meta
