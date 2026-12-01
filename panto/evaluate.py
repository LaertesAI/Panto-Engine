"""Stage 5 and the speed bench.

evaluate: every test set of the task, batched greedy decoding, one line per question in pred.jsonl, the counts per
subset in metrics.json. With guard=True the tool name is forced to a listed name or null (see NameGuard).
bench: requests one by one, as the router serves them: time to first token, total time, decode speed, new tokens,
thought tokens, peak memory, load time. On the GPU or on the CPU.
"""
import json
import os
import statistics
import time

import torch

from .generate import batches_by_length, decode_batch, decode_one
from .gpu import Timer, log_job, peak_mib, sync
from .io import file_hash, now, read_json, read_jsonl, write_json, write_jsonl
from .models import device, load_student, load_tok


def _load(spec, adapter, dev=None):
    t0 = time.time()
    tok = load_tok(spec["student"])
    model = load_student(spec["student"], adapter, dev=dev)
    sync()
    return tok, model, round(time.time() - t0, 1)


def unseal_check(spec, name, force=False):
    """A sealed set (task.json "sealed_sets") is read only by panto eval --unseal NAME, never by a loop. Every use is
    logged in data/sealed_log.jsonl; more than sealed_max_uses (default 3) uses need --force. Returns the file."""
    sealed = spec.get("sealed_sets") or {}
    if name not in sealed:
        raise SystemExit(f"no sealed set {name} in task.json")
    path = os.path.join(spec.path("data"), sealed[name])
    want = (read_json(os.path.join(spec.path("data"), "sealed_frozen.json")) or {}).get(name)
    if want and want != file_hash(path):
        raise SystemExit(f"sealed set {name} changed after it was sealed")
    log = os.path.join(spec.path("data"), "sealed_log.jsonl")
    used = sum(1 for r in read_jsonl(log) if r.get("set") == name) if os.path.exists(log) else 0
    if used >= spec.get("sealed_max_uses", 3) and not force:
        raise SystemExit(f"sealed set {name} was read {used} times already; every further read makes it less sealed "
                         f"(--force to read anyway)")
    return path, used


def sealed_files(spec):
    """Paths of every sealed set, for InaccessiblePaths in loops."""
    return [os.path.join(spec.path("data"), f) for f in (spec.get("sealed_sets") or {}).values()]


def evaluate(task, run_dir, adapter, think=True, guard=False, sets=None, batch_size=16, token_budget=16000,
             limit=0, model=None, tok=None, unseal=None, force=False, why=""):
    spec = task.spec
    t0 = time.time()
    items = spec["test_sets"].items()
    if unseal:
        path, used = unseal_check(spec, unseal, force)
        items = [(unseal, spec["sealed_sets"][unseal])]
        with open(os.path.join(spec.path("data"), "sealed_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(set=unseal, time=now(), use=used + 1, run_dir=run_dir, adapter=adapter,
                                    student=spec["student"], why=why)) + "\n")
    if model is None:
        tok, model, load_s = _load(spec, adapter)
    else:
        load_s = 0.0
    results = {}
    for name, fname in items:
        if sets and name not in sets and not unseal:
            continue
        path = os.path.join(spec.path("data"), fname)
        frozen = None if unseal else (read_json(os.path.join(spec.path("data"), "frozen.json")) or {}).get(name)
        if frozen and frozen != file_hash(path):
            raise SystemExit(f"test set {name} changed after it was frozen ({frozen} -> {file_hash(path)})")
        rows = read_jsonl(path)
        if limit:
            rows = rows[:limit]
        prompts = [task.prompt(tok, r, think) for r in rows]
        lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
        outs = [None] * len(rows)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        with Timer() as t:
            for idx in batches_by_length(lens, batch_size, token_budget):
                guards = [task.guard(tok, rows[i], think) for i in idx] if guard else None
                for i, o in zip(idx, decode_batch(model, tok, [prompts[i] for i in idx], task, think, guards)):
                    outs[i] = o
        scores = [task.score(r, o["output"]) for r, o in zip(rows, outs)]
        metrics = task.aggregate(rows, scores)
        tag = ("sealed_" if unseal else "") + name + ("_guard" if guard else "")
        out_dir = os.path.join(run_dir, "eval", tag)
        write_jsonl(os.path.join(out_dir, "pred.jsonl"),
                    [dict(id=r["id"], output=o["output"], new_tokens=o["new_tokens"], **s)
                     for r, o, s in zip(rows, outs, scores)])
        metrics["speed"] = dict(batched_seconds=round(t.s, 1), requests_per_s=round(len(rows) / t.s, 2),
                                mean_new_tokens=round(statistics.mean(o["new_tokens"] for o in outs), 1),
                                mean_prompt_tokens=round(statistics.mean(lens), 1), peak_mib=peak_mib())
        metrics["meta"] = dict(stage="eval", time=now(), test_set=name, file=fname, data_hash=file_hash(path),
                               think=think, guard=guard, adapter=adapter, load_s=load_s)
        write_json(os.path.join(out_dir, "metrics.json"), metrics)
        results[tag] = metrics
        a = metrics["all"]
        print(f"{tag}: call right {a['call_ok']}/{a['n']} ({a['call_ok_rate']:.1%}), name right {a['name_ok_rate']:.1%}, "
              f"valid JSON {a['valid_json_rate']:.1%}, {t.s:.0f} s", flush=True)
    if torch.cuda.is_available():
        log_job(run_dir, "eval" + ("_guard" if guard else ""), time.time() - t0)
    return results


def dev_score(task, model, tok, rows, think=True, guard=True, batch_size=16, token_budget=16000):
    """Batched greedy decoding on rows (the dev split). Returns the "all" counts of task.aggregate, no files."""
    prompts = [task.prompt(tok, r, think) for r in rows]
    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    outs = [None] * len(rows)
    for idx in batches_by_length(lens, batch_size, token_budget):
        guards = [task.guard(tok, rows[i], think) for i in idx] if guard else None
        for i, o in zip(idx, decode_batch(model, tok, [prompts[i] for i in idx], task, think, guards)):
            outs[i] = o
    scores = [task.score(r, o["output"]) for r, o in zip(rows, outs)]
    return task.aggregate(rows, scores)["all"]


def bench(task, run_dir, adapter, think=True, guard=True, n=40, dev=None, set_name=None, model=None, tok=None):
    spec = task.spec
    dev = dev or device()
    if model is None:
        tok, model, load_s = _load(spec, adapter, dev)
    else:
        load_s = 0.0
    set_name = set_name or next(iter(spec["test_sets"]))
    rows = read_jsonl(os.path.join(spec.path("data"), spec["test_sets"][set_name]))
    step = max(1, len(rows) // n)
    rows = rows[::step][:n]
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    first = rows[0]
    decode_one(model, tok, task.prompt(tok, first, think), task, think)            # warm-up, not counted
    res = []
    for r in rows:
        g = task.guard(tok, r, think) if guard else None
        o = decode_one(model, tok, task.prompt(tok, r, think), task, think, g)
        th = o["output"].split("</think>", 1)[0] if "</think>" in o["output"] else ""
        o["thought_tokens"] = len(tok(th, add_special_tokens=False).input_ids) if th else 0
        o["call_ok"] = task.score(r, o["output"])["call_ok"]
        res.append(o)

    def st(key):
        v = sorted(x[key] for x in res)
        return dict(mean=round(statistics.mean(v), 4), median=round(statistics.median(v), 4),
                    p90=round(v[int(0.9 * (len(v) - 1))], 4))
    out = dict(stage="bench", time=now(), device=dev, think=think, guard=guard, requests=len(res), test_set=set_name,
               load_s=load_s, total_s=st("total_s"), ttft_s=st("ttft_s"), decode_tok_s=st("decode_tok_s"),
               new_tokens=st("new_tokens"), thought_tokens=st("thought_tokens"), prompt_tokens=st("prompt_tokens"),
               call_ok=sum(x["call_ok"] for x in res), peak_mib=peak_mib() if dev == "cuda" else None)
    write_json(os.path.join(run_dir, f"bench_{dev}{'_guard' if guard else ''}.json"), out)
    print(f"bench {dev}: {out['total_s']['median']:.3f} s per call (median), first token {out['ttft_s']['median']:.3f} s, "
          f"{out['decode_tok_s']['median']:.0f} tokens/s, {out['new_tokens']['mean']:.0f} new tokens, "
          f"{out['thought_tokens']['mean']:.0f} of them thought", flush=True)
    return out
