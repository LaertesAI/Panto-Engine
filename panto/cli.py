"""panto: the command line of the engine. Every GPU command first waits until no other python process holds the card.

  panto data TASK --split test|train      write the frozen test sets once, or the training candidates
  panto filter TASK                       drop duplicates and test overlap, write the training file and a check
  panto teach TASK --run ID               soft labels of the teacher on the training file
  panto train TASK --run ID --mode mix    LoRA on the student (modes gold, soft, mix)
  panto eval TASK --run ID [--guard]      every test set, counts per subset, one line per question
  panto bench TASK --run ID [--device cpu]  speed one request at a time
  panto compare TASK RUN_A RUN_B --set S  exact McNemar test per subset
  panto critique TASK --run ID --set S    error report for the next round
  panto loop TASK --run ID                teach, train, eval with and without guard, bench, critique
  panto sleep TASK [--step S]             one night of the sleep cycle: prepare (dreams, sampled practice, bank),
                                          train (LoRA on the night base), morning (gate, merge into the next base)
  panto goal TASK [--step S]              day rounds toward goal.json: status, pending, next (one step), or a step
  panto probe TASK --run ID "request"     one request with its timing
  panto export TASK --run ID --out DIR    the student with merged adapter as a plain model folder
  panto rankprune TASK --run ID           per-module rank pruning of the adapter to --energy (run id <ID>-rp90)
  panto runs TASK                         table of all runs
  panto selftest                          the unit tests of the engine
The run id "base" means the student without adapter.
"""
import argparse
import json
import os
import shlex
import sys
import time

from . import task as task_mod
from .io import file_hash, now, read_json, read_jsonl, write_json, write_jsonl

HERE = os.path.dirname(os.path.abspath(__file__))


def _run_dir(t, rid):
    d = os.path.join(t.spec.path("runs"), rid)
    os.makedirs(d, exist_ok=True)
    s = read_json(os.path.join(d, "settings.json"), {"run": rid, "task": t.spec["name"], "commands": []})
    s["commands"].append({"time": now(), "argv": " ".join(shlex.quote(a) for a in sys.argv[1:])})
    write_json(os.path.join(d, "settings.json"), s)
    return d


def _cache(t, rid):
    d = os.path.join(t.spec.path("cache"), rid)
    os.makedirs(d, exist_ok=True)
    return d


def _adapter(t, rid):
    if rid == "base":
        return None
    p = os.path.join(t.spec.path("cache"), rid, "adapter")
    if not os.path.isdir(p):
        sys.exit(f"no adapter for run {rid} at {p}")
    return p


def _gpu():
    from .gpu import wait_free
    waited = wait_free()
    if waited:
        print(f"GPU free after {waited} min", flush=True)


def _think(t, rid, a):
    if a.think is not None:
        return a.think
    tr = read_json(os.path.join(t.spec.path("runs"), rid, "train.json"), {})
    return tr.get("think", True) if rid != "base" else True


def cmd_data(t, a):
    spec = t.spec
    if a.split == "test":
        only = set(a.only.split(",")) if a.only else None
        if a.force and not only:
            sys.exit("--force needs --only NAME: a frozen test set is never rewritten by accident")
        frozen_path = os.path.join(spec.path("data"), "frozen.json")
        frozen = read_json(frozen_path, {})
        for name, fname in spec["test_sets"].items():
            path = os.path.join(spec.path("data"), fname)
            if only and name not in only:
                continue
            if os.path.exists(path) and not a.force:
                print(f"{fname} exists, a test set is written once")
                frozen.setdefault(name, file_hash(path))
                continue
            rows = t.build("test", name=name)
            if rows is None:
                print(f"{name}: kept as it is (built elsewhere)")
                continue
            write_jsonl(path, rows)
            frozen[name] = file_hash(path)
            print(f"{name}: {len(rows)} rows -> {fname}, hash {frozen[name]}")
        write_json(frozen_path, frozen)
    else:
        rows = t.build("train", seed=a.seed)
        path = os.path.join(spec.path("data"), spec.get("candidates_file", "candidates.jsonl"))
        write_jsonl(path, rows)
        print(f"{len(rows)} candidates -> {os.path.basename(path)}")


def cmd_filter(t, a):
    from .report import check_data, filter_rows
    spec = t.spec
    cand = read_jsonl(os.path.join(spec.path("data"), spec.get("candidates_file", "candidates.jsonl")))
    tests = {n: read_jsonl(os.path.join(spec.path("data"), f)) for n, f in spec["test_sets"].items()}
    kept, drop = filter_rows(t, cand, tests)
    write_jsonl(os.path.join(spec.path("data"), spec["train_file"]), kept)
    check = check_data(t, kept, tests)
    check["dropped"] = drop
    write_json(os.path.join(spec.path("data"), "filter_check.json"), check)
    print(json.dumps({"kept": len(kept), "dropped": drop}, ensure_ascii=False))


def cmd_selfgen(t, a):
    from . import selfgen
    _gpu()
    selfgen.run(t, os.path.join(t.spec.path("data"), a.out), think=a.think is not False, limit=a.limit,
                batch_size=a.batch_size, token_budget=a.token_budget, sources=[x for x in a.sources.split(",") if x])


def cmd_teach(t, a):
    from . import teach
    rd = _run_dir(t, a.run)
    _gpu()
    teach.run(t, rd, os.path.join(_cache(t, a.run), "teacher_soft.pt"), think=a.think is not False, limit=a.limit,
              batch_size=a.batch_size, token_budget=a.token_budget)


def parse_layers(text):
    """'18-27' or '3,5,9-11' -> sorted list of layer indices, None when empty."""
    out = set()
    for part in filter(None, text.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out) or None


def cmd_train(t, a):
    from . import train
    rd = _run_dir(t, a.run)
    soft = os.path.join(t.spec.path("cache"), a.soft_from or a.run, "teacher_soft.pt")
    if a.mode != "gold" and not os.path.exists(soft):
        sys.exit(f"mode {a.mode} needs teacher labels: run panto teach first ({soft})")
    _gpu()
    train.run(t, rd, os.path.join(_cache(t, a.run), "adapter"), mode=a.mode, think=a.think is not False,
              epochs=a.epochs, lr=a.lr, seed=a.seed, weight=a.weight, rank=a.rank, soft_path=soft, probe=a.probe,
              limit=a.limit, batch_size=a.batch_size, token_budget=a.token_budget, anchor=a.anchor,
              anchor_sources=[x for x in a.anchor_sources.split(",") if x],
              targets_file=os.path.join(t.spec.path("data"), a.targets) if a.targets else None,
              data_file=os.path.join(t.spec.path("data"), a.data) if a.data else None,
              layers=parse_layers(a.layers), unfreeze=a.unfreeze, decision_weight=a.decision_weight,
              map_every=a.map_every, map_guard=a.map_guard or None, early_stop=a.early_stop,
              stability_lr=a.stability_lr, guard_project=a.guard_project or None,
              guard_k=a.guard_k, guard_strength=a.guard_strength, guard_side=a.guard_side,
              guard_act=a.guard_act or None,
              loop_band=a.loop_band or None, loop_steps=a.loop_steps, loop_lora_rank=a.loop_lora_rank)


def cmd_weightmap(t, a):
    from . import weightmap
    s = weightmap.run_analysis(_run_dir(t, a.run))
    print(f"{s['modules']} modules, {s['snapshots']} snapshots, plateau at step {s['plateau_step']}", flush=True)
    for h in s["hotspots"][:5]:
        print(f"  {h['module']:<18} {100 * h['share']:5.1f} %  erank {h['erank']}  top1 {h['top1']}", flush=True)
    print(f"suggest --layers {s['suggest']['layers']} ({100 * s['suggest']['layers_cover']:.0f} % of the change)", flush=True)


def cmd_rankprune(t, a):
    from . import rankprune
    rd = _run_dir(t, a.run)
    src = _adapter(t, a.run)
    if src is None:
        sys.exit("the base run has no adapter to prune")
    out = os.path.expanduser(a.out) if a.out else os.path.join(
        _cache(t, f"{a.run}-rp{round(100 * a.energy)}"), "adapter")
    wm = os.path.join(rd, "weightmap_summary.json")
    wm = wm if os.path.exists(wm) and not a.no_map else None
    s = rankprune.prune_adapter(src, out, energy=a.energy, min_rank=a.min_rank, weightmap_summary=wm,
                                protect_energy=a.protect_energy)
    s["weightmap_summary"] = wm
    write_json(os.path.join(rd, "rankprune.json"), s)
    print(f"{s['modules']} modules: rank {s['old_rank']} -> mean {s['mean_rank']}, "
          f"{s['file_bytes_before'] / 1e6:.2f} MB -> {s['file_bytes_after'] / 1e6:.2f} MB, "
          f"max rel. error {s['max_error']:.4f}, {s['protected']} protected -> {out}", flush=True)


def cmd_sleep(t, a):
    from . import sleep
    from . import pause
    sleep.TAG = a.tag
    pause.install()
    if a.step == "init":
        return sleep.init(t, a.base or t.spec["student"])
    st = sleep.load_state(t)
    if a.step == "status":
        print({k: st[k] for k in ("night", "base")})
        for h in st["history"]:
            print(h)
        return
    n = a.night or st["night"] + 1
    adapter = os.path.join(t.spec.path("cache"), f"{a.tag}-n{n}", "adapter")
    if a.step == "pending":
        print(n, sleep.pending(t, n, adapter))
        return
    os.makedirs(os.path.dirname(adapter), exist_ok=True)
    think = a.think is not False
    steps = ["prepare", "train", "morning"] if a.step == "all" else [a.step]
    _gpu()
    for s in steps:
        print(f"== sleep night {n} {s} on {st['base'] if s != 'morning' else sleep.load_state(t)['base']}", flush=True)
        if s == "prepare":
            sleep.prepare(t, n, practice_file=a.practice or None, replay_file=a.replay or None, k=a.k,
                          temperature=a.temperature, real_frac=a.real_frac, dream_frac=a.dream_frac,
                          practice_limit=a.limit, replay_limit=a.replay_limit, think=think, batch_size=a.batch_size,
                          token_budget=a.token_budget, seed=a.seed)
        elif s == "train":
            sleep.train(t, n, adapter, anchor=a.anchor, anchor_all=a.anchor_all, lr=a.lr, rank=a.rank,
                        batch_size=a.train_batch, token_budget=a.train_budget, seed=a.seed, think=think, probe=a.probe)
        else:
            sleep.morning(t, n, adapter, sets=[x for x in a.sets.split(",") if x] or None, max_drop=a.max_drop,
                          min_gain=a.min_gain, think=think, batch_size=a.batch_size, token_budget=a.token_budget,
                          limit=a.eval_limit)


def cmd_goal(t, a):
    from . import goal, pause
    pause.install()
    if a.step == "status":
        return goal.status(t)
    n, step = goal.pending(t)
    if a.step == "pending":
        print(n, step)
        return
    step = step if a.step == "next" else a.step
    if step in ("done", "wait"):
        print("goal reached and checked on the sealed set" if step == "done" else "the sleep cycle is not started yet")
        return
    if step != "plan":
        _gpu()
    goal.run_step(t, step, batch_size=a.batch_size, token_budget=a.token_budget, seed=a.seed)


def cmd_eval(t, a):
    from .evaluate import evaluate
    rd = _run_dir(t, a.run)
    _gpu()
    sets = a.sets.split(",") if a.sets else None
    evaluate(t, rd, _adapter(t, a.run), think=_think(t, a.run, a), guard=a.guard, sets=sets, limit=a.limit,
             batch_size=a.batch_size, token_budget=a.token_budget, unseal=a.unseal or None, force=a.force,
             why="panto eval --unseal by hand" if a.unseal else "")


def cmd_bench(t, a):
    from .evaluate import bench
    rd = _run_dir(t, a.run)
    if a.device != "cpu":
        _gpu()
    bench(t, rd, _adapter(t, a.run), think=_think(t, a.run, a), guard=not a.no_guard, n=a.n, dev=a.device)


def cmd_compare(t, a):
    from .report import compare
    root = t.spec.path("runs")
    res = compare(t, os.path.join(root, a.run_a), os.path.join(root, a.run_b), a.set)
    print(f"| Subset | n | {a.run_a} | {a.run_b} | wins : losses | p |\n|---|---|---|---|---|---|")
    for k, v in res.items():
        print(f"| {k} | {v['n']} | {v['a_right']} | {v['b_right']} | {v['wins']} : {v['losses']} | {v['p']} |")
    write_json(os.path.join(root, a.run_a, f"compare_{a.run_b}_{a.set}.json"), res)


def cmd_critique(t, a):
    from .report import critique
    print(critique(t, os.path.join(t.spec.path("runs"), a.run), a.set))


def cmd_loop(t, a):
    from . import teach, train
    from .evaluate import bench, evaluate
    from .report import critique
    rd = _run_dir(t, a.run)
    cache = _cache(t, a.run)
    think = a.think is not False
    soft = os.path.join(cache, "teacher_soft.pt")
    _gpu()
    if a.mode != "gold" and not os.path.exists(soft):
        teach.run(t, rd, soft, think=think, batch_size=max(8, a.batch_size // 2), token_budget=2 * a.token_budget)
        import torch
        torch.cuda.empty_cache()
    _gpu()
    train.run(t, rd, os.path.join(cache, "adapter"), mode=a.mode, think=think, epochs=a.epochs, lr=a.lr,
              seed=a.seed, weight=a.weight, rank=a.rank, soft_path=soft, batch_size=a.batch_size,
              token_budget=a.token_budget, early_stop=a.early_stop, stability_lr=a.stability_lr)
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    _gpu()
    from .evaluate import _load
    tok, model, _ = _load(t.spec, os.path.join(cache, "adapter"))
    for guard in (False, True):
        evaluate(t, rd, os.path.join(cache, "adapter"), think=think, guard=guard, model=model, tok=tok,
                 batch_size=a.eval_batch)
    bench(t, rd, os.path.join(cache, "adapter"), think=think, guard=True, model=model, tok=tok)
    for name in t.spec["test_sets"]:
        print(critique(t, rd, name + "_guard"))


def cmd_probe(t, a):
    from .evaluate import _load
    from .generate import decode_one
    tok, model, load_s = _load(t.spec, _adapter(t, a.run), a.device)
    think = _think(t, a.run, a)
    row = t.probe_row(a.request, host=a.host, tools=a.tools.split(",") if a.tools else None)
    o = decode_one(model, tok, t.prompt(tok, row, think), t, think, t.guard(tok, row, think))
    print(o["output"])
    print(json.dumps({k: v for k, v in o.items() if k != "output"} | {"load_s": load_s}))


def cmd_export(t, a):
    from .models import export_merged
    out = os.path.expanduser(a.out)
    export_merged(t.spec["student"], _adapter(t, a.run), out)
    tr = read_json(os.path.join(t.spec.path("runs"), a.run, "train.json"), {})
    write_json(os.path.join(out, "nostos_meta.json"), {"task": t.spec["name"], "run": a.run, "think": tr.get("think", True),
                                                      "exported": now(), "base": t.spec["student"]})
    print("exported to", out)


def cmd_runs(t, a):
    from .report import list_runs
    rows = list_runs(t.spec)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")


def cmd_selftest(a):
    import unittest
    suite = unittest.defaultTestLoader.discover(os.path.join(os.path.dirname(HERE), "tests"))
    r = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if r.wasSuccessful() else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="panto", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, *extra):
        p = sub.add_parser(name)
        p.add_argument("task")
        for e in extra:
            e(p)
        return p

    run = lambda p: p.add_argument("--run", required=True)
    think = lambda p: (p.add_argument("--think", dest="think", action="store_true", default=None),
                       p.add_argument("--no-think", dest="think", action="store_false"))
    limit = lambda p: p.add_argument("--limit", type=int, default=0)
    trainargs = lambda p: (p.add_argument("--mode", default="mix", choices=["gold", "soft", "mix"]),
                           p.add_argument("--epochs", type=int, default=1), p.add_argument("--lr", type=float, default=3e-4),
                           p.add_argument("--seed", type=int, default=0), p.add_argument("--weight", type=float, default=0.5),
                           p.add_argument("--rank", type=int, default=16),
                           p.add_argument("--batch-size", type=int, default=12),
                           p.add_argument("--token-budget", type=int, default=7000),
                           p.add_argument("--eval-batch", type=int, default=16),
                           p.add_argument("--anchor", type=float, default=0.0,
                                          help="weight of KL(base || student) at the target tokens, 0 = off"),
                           p.add_argument("--anchor-sources", default="", help="sources that get the anchor, all if empty"),
                           p.add_argument("--targets", default="", help="jsonl in data/ that replaces targets (selfgen)"),
                           p.add_argument("--data", default="", help="training jsonl in data/ in place of train_file (arms)"),
                           p.add_argument("--layers", default="", help="LoRA only on these layers, e.g. 18-27 or 3,5,9"),
                           p.add_argument("--unfreeze", type=int, default=0,
                                          help="gradual unfreezing: top K layers learn first, K more per stage"),
                           p.add_argument("--decision-weight", type=float, default=1.0,
                                          help="weight of the cross entropy on the '- tool:' line"),
                           p.add_argument("--map-every", type=int, default=None,
                                          help="write a weight map line every N steps (PANTO_MAP_EVERY), 0 = off"),
                           p.add_argument("--map-guard", default="",
                                          help="adapter folder whose top directions the weight map watches"),
                           p.add_argument("--early-stop", action="store_true",
                                          help="stop when the weight map plateaus (PANTO_EARLY_STOP=1, needs the map)"),
                           p.add_argument("--stability-lr", action="store_true",
                                          help="lower the LR of modules whose direction keeps turning "
                                               "(PANTO_STABILITY_LR=1, needs the map)"),
                           p.add_argument("--guard-project", default="",
                                          help="adapter folder whose top output directions training must not change "
                                               "(PANTO_GUARD_PROJECT)"),
                           p.add_argument("--guard-k", type=int, default=None,
                                          help="guarded directions per module (PANTO_GUARD_K, default 4)"),
                           p.add_argument("--guard-strength", type=float, default=None,
                                          help="1 removes the guard component fully, 0 = off (PANTO_GUARD_STRENGTH)"),
                           p.add_argument("--guard-side", default=None, choices=["left", "right", "both"],
                                          help="guarded subspace side: left (output), right (input), or both (PANTO_GUARD_SIDE)"),
                           p.add_argument("--guard-act", default="",
                                          help="activation bases .pt file from collect_activation_bases (PANTO_GUARD_ACT)"),
                           p.add_argument("--loop-band", default="",
                                          help="wrap decoder layers START-END in a zero-init LoopedBand, e.g. 12-15"),
                           p.add_argument("--loop-steps", type=int, default=2,
                                          help="number of loop passes for --loop-band (default 2)"),
                           p.add_argument("--loop-lora-rank", type=int, default=0,
                                          help="optional per-loop LoopLoRA rank inside --loop-band (0 = off)"))
    p = add("data")
    p.add_argument("--split", choices=["test", "train"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", default="", help="names of test sets, comma separated")
    add("filter")
    p = add("teach", run, think, limit)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=12000)
    p = add("selfgen", think, limit)
    p.add_argument("--out", default="selfgen.jsonl", help="file in data/ for panto train --targets")
    p.add_argument("--sources", default="", help="only training rows of these sources, all if empty")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=6000)
    p = add("train", run, think, limit, trainargs)
    p.add_argument("--soft-from", default=None)
    p.add_argument("--probe", type=int, default=0)
    p = add("sleep", think, limit)
    p.add_argument("--step", default="all", choices=["init", "prepare", "train", "morning", "all", "status", "pending"])
    p.add_argument("--tag", default="sleep", help="name of the cycle, one per seed")
    p.add_argument("--base", default="", help="init: model folder the cycle starts from")
    p.add_argument("--night", type=int, default=0, help="night number, default: last finished night + 1")
    p.add_argument("--practice", default="", help="jsonl in data/ with the practice rows (new tools), train_file if empty")
    p.add_argument("--replay", default="", help="jsonl in data/ with the replay rows (old tools), train_file if empty")
    p.add_argument("--k", type=int, default=4, help="sampled answers per practice row")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--real-frac", type=float, default=0.3, help="share of real gold rows among the non dream rows")
    p.add_argument("--dream-frac", type=float, default=0.25, help="share of dreams among all training rows")
    p.add_argument("--replay-limit", type=int, default=0)
    p.add_argument("--anchor", type=float, default=0.3)
    p.add_argument("--anchor-all", action="store_true", help="anchor on every row, not only on the dreams")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--sets", default="", help="gate sets, all test sets if empty")
    p.add_argument("--max-drop", type=float, default=1.0, help="largest allowed fall of one gate set in points")
    p.add_argument("--min-gain", type=float, default=0.0, help="smallest mean change over the gate sets in points")
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--token-budget", type=int, default=4000)
    p.add_argument("--train-batch", type=int, default=8)
    p.add_argument("--train-budget", type=int, default=4500)
    p = add("goal")
    p.add_argument("--step", default="status",
                   choices=["status", "pending", "next", "reference", "base_eval", "plan", "train", "eval", "decide", "final"])
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--token-budget", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p = add("eval", run, think, limit)
    p.add_argument("--guard", action="store_true")
    p.add_argument("--sets", default="")
    p.add_argument("--unseal", default="", help="read this sealed set once (logged, at most sealed_max_uses times)")
    p.add_argument("--force", action="store_true", help="--unseal past sealed_max_uses")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--token-budget", type=int, default=16000, help="Qwen3-0.6B needs about 4000 on 2.4 GB free")
    p = add("bench", run, think)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--no-guard", action="store_true")
    p = add("compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--set", required=True)
    p = add("critique", run)
    p.add_argument("--set", required=True)
    add("loop", run, think, trainargs)
    p = add("probe", run, think)
    p.add_argument("request")
    p.add_argument("--host", default="claude-code")
    p.add_argument("--tools", default="")
    p.add_argument("--device", default=None)
    p = add("export", run)
    p.add_argument("--out", required=True)
    add("runs")
    add("weightmap", run)
    p = add("rankprune", run)
    p.add_argument("--energy", type=float, default=0.9, help="share of sum(sv^2) each module keeps")
    p.add_argument("--min-rank", type=int, default=1)
    p.add_argument("--protect-energy", type=float, default=0.99,
                   help="energy kept by weight-map hotspots and guard-overlap modules")
    p.add_argument("--no-map", action="store_true", help="ignore weightmap_summary.json of the run")
    p.add_argument("--out", default="", help="adapter folder, default cache/<run>-rp<energy>/adapter")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t = task_mod.load(a.task)
    t0 = time.time()
    globals()["cmd_" + a.cmd](t, a)
    if a.cmd not in ("runs", "compare") and getattr(a, "step", "") not in ("status", "pending"):
        print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
