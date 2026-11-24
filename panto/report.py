"""Runs list, comparison of two runs (exact McNemar test), filter checks (stage 2) and the error report (stage 6)."""
import collections
import json
import math
import os

from .io import read_json, read_jsonl, write_json


# ---------------- stage 2: filter ----------------
def check_data(task, train_rows, test_sets):
    """Duplicates inside the training set and overlap with every test set. Overlap is an exact request or a test
    slot value of 5 or more letters inside a training request."""
    keys = collections.Counter(task.dedup_key(r) for r in train_rows)
    req = lambda r: r["request"].strip().lower()
    dup = sum(c - 1 for c in keys.values() if c > 1)
    out = {"train_rows": len(train_rows), "duplicates": dup, "test_sets": {}}
    for name, rows in test_sets.items():
        tk = {req(r) for r in rows}
        vals = set()
        for r in rows:
            for v in (r.get("slots") or {}).values():
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str) and len(x) >= 5:
                        vals.add(x.lower())
        exact = sum(1 for r in train_rows if req(r) in tk)
        slot_hits = [r["id"] for r in train_rows if any(v in r["request"].lower() for v in vals)]
        out["test_sets"][name] = {"rows": len(rows), "exact_overlap": exact, "slot_value_overlap": len(slot_hits),
                                  "slot_value_overlap_ids": slot_hits[:20]}
    return out


def filter_rows(task, rows, test_sets):
    """Drops duplicates (task.dedup_key) and every row whose request text or a test slot value of 5 or more letters
    occurs in a test set. Returns (kept rows, counts)."""
    tk, vals = set(), set()
    for trs in test_sets.values():
        for r in trs:
            tk.add(r["request"].strip().lower())
            for v in (r.get("slots") or {}).values():
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str) and len(x) >= 5:
                        vals.add(x.lower())
    seen, kept, drop = set(), [], collections.Counter()
    for r in rows:
        k = task.dedup_key(r)
        if k in seen:
            drop["duplicate"] += 1
        elif r["request"].strip().lower() in tk:
            drop["test_request"] += 1
        elif any(v in r["request"].lower() for v in vals):
            drop["test_slot_value"] += 1
        else:
            seen.add(k)
            kept.append(r)
    return kept, dict(drop)


# ---------------- comparison ----------------
def mcnemar(wins, losses):
    """Exact two-sided McNemar p value from the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(task, run_a, run_b, tag):
    """Run a against run b on one test set (tag = folder name under eval/)."""
    pa = {r["id"]: r for r in read_jsonl(os.path.join(run_a, "eval", tag, "pred.jsonl"))}
    pb = {r["id"]: r for r in read_jsonl(os.path.join(run_b, "eval", tag, "pred.jsonl"))}
    rows = read_jsonl(os.path.join(task.spec.path("data"), task.spec["test_sets"][tag.replace("_guard", "")]))
    from .tasks.toolcall import SUBSETS
    out = {}
    for name, f in SUBSETS.items():
        ids = [r["id"] for r in rows if f(r) and r["id"] in pa and r["id"] in pb]
        if not ids:
            continue
        w = sum(1 for i in ids if pa[i]["call_ok"] and not pb[i]["call_ok"])
        l = sum(1 for i in ids if pb[i]["call_ok"] and not pa[i]["call_ok"])
        out[name] = dict(n=len(ids), a_right=sum(pa[i]["call_ok"] for i in ids), b_right=sum(pb[i]["call_ok"] for i in ids),
                         wins=w, losses=l, p=float(f"{mcnemar(w, l):.3g}"))
    return out


# ---------------- runs ----------------
def list_runs(spec):
    out = []
    root = spec.path("runs")
    for rid in sorted(os.listdir(root)):
        d = os.path.join(root, rid)
        if not os.path.isdir(d):
            continue
        row = {"run": rid}
        tr = read_json(os.path.join(d, "train.json"), {})
        if tr:
            row.update(mode=tr.get("mode"), think=tr.get("think"), examples=tr.get("examples"),
                       train_min=round(tr.get("train_seconds", 0) / 60, 1))
        ev = os.path.join(d, "eval")
        if os.path.isdir(ev):
            for tag in sorted(os.listdir(ev)):
                m = read_json(os.path.join(ev, tag, "metrics.json"), {})
                if m.get("all"):
                    row[tag] = f"{m['all']['call_ok']}/{m['all']['n']}"
        for dev in ("cuda", "cpu"):
            b = read_json(os.path.join(d, f"bench_{dev}_guard.json")) or read_json(os.path.join(d, f"bench_{dev}.json"))
            if b:
                row[f"s_per_call_{dev}"] = b["total_s"]["median"]
        jobs = os.path.join(d, "jobs.jsonl")
        if os.path.exists(jobs):
            row["gpu_min"] = round(sum(json.loads(l)["seconds"] for l in open(jobs)) / 60, 1)
        out.append(row)
    return out


# ---------------- stage 6: error report ----------------
def critique(task, run_dir, tag, max_examples=6):
    """Sorts the wrong answers of one test set by kind of error. The report names counts and examples, so the next
    round can add templates for the largest groups. It never changes a score."""
    rows = {r["id"]: r for r in read_jsonl(os.path.join(task.spec.path("data"), task.spec["test_sets"][tag.replace("_guard", "")]))}
    preds = read_jsonl(os.path.join(run_dir, "eval", tag, "pred.jsonl"))
    groups = collections.defaultdict(list)
    by_tool = collections.Counter()
    for p in preds:
        if p["category"] == "right":
            continue
        r = rows[p["id"]]
        groups[p["category"]].append((r, p))
        by_tool[str(r["gold"]["name"])] += 1
    lines = [f"# Error report: {os.path.basename(run_dir)} on {tag}", "",
             f"{sum(len(v) for v in groups.values())} wrong answers of {len(preds)}.", "",
             "| Kind of error | Count |", "|---|---|"]
    for k, v in sorted(groups.items(), key=lambda x: -len(x[1])):
        lines.append(f"| {k} | {len(v)} |")
    lines += ["", "| Gold tool | Wrong answers |", "|---|---|"]
    for k, v in by_tool.most_common():
        lines.append(f"| {k} | {v} |")
    for k, v in sorted(groups.items(), key=lambda x: -len(x[1])):
        lines += ["", f"## {k}", ""]
        for r, p in v[:max_examples]:
            lines.append(f"- `{r['id']}` host {r['host']}: {r['request']}")
            lines.append(f"  - gold: `{json.dumps(r['gold'], ensure_ascii=False)}`")
            lines.append(f"  - answer: `{p['output'].replace(chr(10), ' ')[:300]}`")
    text = "\n".join(lines) + "\n"
    path = os.path.join(run_dir, f"critique_{tag}.md")
    open(path, "w", encoding="utf-8").write(text)
    write_json(os.path.join(run_dir, f"critique_{tag}.json"),
               {k: len(v) for k, v in groups.items()} | {"by_gold_tool": dict(by_tool)})
    return path
