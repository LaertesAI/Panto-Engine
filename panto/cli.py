"""panto: the command line of the engine. Every GPU command first waits until no other python process holds the card.

  panto data TASK --split test|train      write the frozen test sets once, or the training candidates
  panto data TASK --split dev [--n 400]   300 to 500 dev rows from the training file, fixed seed, for scan and edit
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
  panto scan TASK --run ID [--samples 100]  SNR, effective rank, gradients, super weights (reads, changes nothing)
  panto edit TASK --run ID --scan ID2 --plan laser|spectrum   new run from a scan: truncated SVD or LoRA on top-SNR modules
  panto edit TASK --run ID --plan rome|memit|steer|arith        direct weight edits at "- tool:", gated on dev
  panto attribute TASK --run ID [--samples 2000]  neurons and layers behind the wrong "none" at "- tool:" (reads only)
  panto live TASK --run ID '{"op": ...}'  append a weight edit that the running training applies between two steps
  panto rankprune TASK --run ID           per-module rank pruning of the adapter to --energy (run id <ID>-rp90)
  panto chronos --task TASK --n N [--run ID]  counterfactuals of the owner's failed calls, checked offline by penelope,
                                          written to candidates.jsonl (source owner, origin chronos); then panto filter and train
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
    """The adapter folder of a run, or the merged model folder that panto edit writes (plan laser)."""
    if rid == "base":
        return None
    for sub in ("adapter", "model"):
        p = os.path.join(t.spec.path("cache"), rid, sub)
        if os.path.isdir(p):
            return p
    sys.exit(f"no adapter for run {rid} at {os.path.join(t.spec.path('cache'), rid, 'adapter')}")


def _gpu():
    from .gpu import wait_free
    waited = wait_free()
    if waited:
        print(f"GPU free after {waited} min", flush=True)


def _think(t, rid, a):
    if a.think is not None:
        return a.think
    d = os.path.join(t.spec.path("runs"), rid)
    tr = read_json(os.path.join(d, "train.json")) or read_json(os.path.join(d, "edit.json"), {})
    return tr.get("think", True) if rid != "base" else True


def _chronos_guard(t, what, a=None):
    """A Chronos task refuses `data`, and `filter` and `train` take only rows with source "owner"."""
    from .tasks import chronos as C
    if not isinstance(t, C.ChronosTask):
        return
    spec = t.spec
    try:
        if what == "data":
            sys.exit("refused: panto data builds nothing for a Chronos task. The only writer of candidates.jsonl is "
                     "`panto chronos`; a test set never comes from checkpoints.")
        name = spec.get("candidates_file", "candidates.jsonl") if what == "filter" else (getattr(a, "data", "") or spec["train_file"])
        C.require_owner_file(os.path.join(spec.path("data"), name))
    except C.ChronosRefused as e:
        sys.exit(str(e))


def cmd_data(t, a):
    _chronos_guard(t, "data")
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
    elif a.split == "dev":
        from .dev import write_dev
        if not 300 <= a.n <= 500:
            sys.exit("the dev split has 300 to 500 rows")
        path, rows = write_dev(t, a.n, a.seed, a.force)
        print(f"{os.path.basename(path)} exists, the dev split is written once" if rows is None
              else f"dev: {len(rows)} rows (seed {a.seed}) -> {os.path.basename(path)}; train with --exclude-dev")
    else:
        rows = t.build("train", seed=a.seed)
        path = os.path.join(spec.path("data"), spec.get("candidates_file", "candidates.jsonl"))
        write_jsonl(path, rows)
        print(f"{len(rows)} candidates -> {os.path.basename(path)}")


def cmd_filter(t, a):
    from .report import check_data, filter_rows
    _chronos_guard(t, "filter")
    spec = t.spec
    cand = read_jsonl(os.path.join(spec.path("data"), spec.get("candidates_file", "candidates.jsonl")))
    tests = {n: read_jsonl(os.path.join(spec.path("data"), f)) for n, f in spec["test_sets"].items()}
    kept, drop = filter_rows(t, cand, tests)
    write_jsonl(os.path.join(spec.path("data"), spec["train_file"]), kept)
    check = check_data(t, kept, tests)
    check["dropped"] = drop
    write_json(os.path.join(spec.path("data"), "filter_check.json"), check)
    print(json.dumps({"kept": len(kept), "dropped": drop}, ensure_ascii=False))


def _exclude(t, a):
    if not a.exclude_dev:
        return None
    from .dev import dev_ids
    ids = dev_ids(t.spec)
    if not ids:
        sys.exit("--exclude-dev needs the dev split: panto data TASK --split dev")
    return ids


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


def cmd_distill(t, a):
    from . import distill
    data_files = [os.path.join(t.spec.path("data"), t.spec["train_file"])]
    if a.data:
        data_files = [os.path.join(t.spec.path("data"), a.data)]
    soft_in = os.path.join(t.spec.path("cache"), a.soft_from, "teacher_soft.pt") if a.soft_from else None
    out_dir = a.out or os.path.join(t.spec.path("cache"), f"pruned_v{a.target_vocab}")
    soft_out = os.path.join(out_dir, "teacher_soft_pruned.pt") if soft_in else None
    distill.prune_vocab(t.spec["student"], data_files, out_dir, target_vocab=a.target_vocab,
                        keep_ascii=not a.no_ascii_keep, soft_in=soft_in, soft_out=soft_out)


def cmd_train(t, a):
    from . import train
    _chronos_guard(t, "train", a)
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
              exclude_ids=_exclude(t, a),
              auto=dict(every=a.auto_edit, plan=a.auto_plan, k=a.auto_k, n_rows=a.auto_rows, seed=a.seed)
              if a.auto_edit else None,
              layers=parse_layers(a.layers), unfreeze=a.unfreeze, decision_weight=a.decision_weight,
              map_every=a.map_every, map_guard=a.map_guard or None, early_stop=a.early_stop,
              stability_lr=a.stability_lr, guard_project=a.guard_project or None,
              guard_k=a.guard_k, guard_strength=a.guard_strength, guard_side=a.guard_side,
              guard_act=a.guard_act or None,
              loop_band=a.loop_band or None, loop_steps=a.loop_steps, loop_lora_rank=a.loop_lora_rank,
              checkpoint_every=a.checkpoint_every, resume=a.resume,
              vocab_prune=a.vocab_prune, unfreeze_embeddings=a.unfreeze_embeddings, distill_temp=a.distill_temp)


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
              token_budget=a.token_budget, exclude_ids=_exclude(t, a), early_stop=a.early_stop,
              stability_lr=a.stability_lr, checkpoint_every=a.checkpoint_every, resume=a.resume)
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


def cmd_chronos(t, a):
    import shutil
    from .tasks import chronos as C
    if not isinstance(t, C.ChronosTask):
        sys.exit("panto chronos needs a task whose class extends panto.tasks.chronos.ChronosTask")
    if "checkpoints" not in t.spec:
        sys.exit('task.json needs "checkpoints": the file that penelope replay checkpoints --owner wrote')
    binary = a.penelope_bin or os.environ.get("PENELOPE_BIN") or shutil.which("penelope")
    if not binary:
        sys.exit("panto chronos needs the penelope binary: --penelope-bin, PENELOPE_BIN or the PATH")
    try:
        cps = C.read_checkpoints(t.spec.path("checkpoints"))
    except C.ChronosRefused as e:
        sys.exit(str(e))
    from .evaluate import _load
    _gpu()
    tok, model, _ = _load(t.spec, _adapter(t, a.run), a.device)
    think = _think(t, a.run, a)
    fn = C.model_generate(t, tok, model, think, temperature=a.temperature, seed=a.seed)
    out = os.path.join(t.spec.path("data"), t.spec.get("candidates_file", "candidates.jsonl"))
    summary = C.run(cps, fn, a.n, binary, out, root=a.penelope_root or None)
    write_json(os.path.join(t.spec.path("data"), "chronos_last.json"), summary | {"time": now(), "n": a.n, "run": a.run})
    print(json.dumps(summary, ensure_ascii=False))


def cmd_export(t, a):
    from .models import export_merged
    out = os.path.expanduser(a.out)
    export_merged(t.spec["student"], _adapter(t, a.run), out)
    tr = read_json(os.path.join(t.spec.path("runs"), a.run, "train.json"), {})
    write_json(os.path.join(out, "nostos_meta.json"), {"task": t.spec["name"], "run": a.run, "think": tr.get("think", True),
                                                      "exported": now(), "base": t.spec["student"]})
    print("exported to", out)


def cmd_scan(t, a):
    from . import scan
    rd = _run_dir(t, a.run)
    if a.device != "cpu":
        _gpu()
    scan.run(t, rd, _adapter(t, a.run), samples=a.samples, think=_think(t, a.run, a), batch_size=a.batch_size,
             dev=a.device)


def cmd_owp(t, a):
    from .models import load_student, load_tok
    from .owp import WeightProgram
    rd = _run_dir(t, a.run)
    prog = WeightProgram.from_file(a.program)
    if a.device != "cpu":
        _gpu()
    tok = load_tok(t.spec["student"])
    model = load_student(t.spec["student"], _adapter(t, a.run), dev=a.device, merge=True)
    ledger = os.path.join(rd, "owp_ledger.jsonl")
    summary = prog.run(model, gate_fn=None, ledger_path=ledger)
    write_json(os.path.join(rd, "owp.json"), summary)
    if a.out:
        out = os.path.expanduser(a.out)
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        print(f"owp: {summary['committed']}/{summary['steps']} committed -> {out}", flush=True)
    else:
        print(f"owp: {summary['committed']}/{summary['steps']} committed (ledger: {ledger})", flush=True)


def cmd_edit(t, a):
    from . import edit
    root = t.spec.path("runs")
    scan_id = a.scan or a.run
    scan_dir = os.path.join(root, scan_id)
    if a.plan in ("laser", "spectrum") and not os.path.exists(os.path.join(scan_dir, "scan.json")):
        sys.exit(f"no scan.json for run {scan_id}: panto scan {a.task} --run {scan_id}")
    new = a.new or f"{a.run}-{a.plan}"
    if new == a.run:
        sys.exit("--new must differ from --run")
    parent_dir = os.path.join(root, a.run)
    new_dir = _run_dir(t, new)
    _gpu()
    nums = lambda x, f: [f(v) for v in x.split(",") if v.strip()] or None
    info = edit.run(t, a.task, parent_dir, a.run, scan_dir if a.plan in ("laser", "spectrum") else None, a.plan,
                    new_dir, new, _adapter(t, a.run), _cache(t, new), think=_think(t, a.run, a), guard=not a.no_guard,
                    top=a.top, rounds=a.rounds, batch_size=a.batch_size, token_budget=a.token_budget,
                    layers=nums(a.layers, int), scales=nums(a.scales, float), fit_file=a.fit_file or None,
                    fit_samples=a.fit_samples, max_rows=a.max_rows, lam=a.lam, mix=a.mix,
                    resolve=lambda rid: _adapter(t, rid), train_batch_size=a.train_batch_size,
                    train_token_budget=a.train_token_budget, fit_batch=a.fit_batch, fit_token_budget=a.fit_token_budget)
    if info.get("parent_dev") is None:
        print(f"{a.plan}: {info.get('result', 'no result')}")
        return
    print(f"{a.plan}: dev call_ok {info['parent_dev']:.2f} -> {info['final_dev']:.2f} points, run {new}"
          + ("" if info["model_written"] else " (nothing applied, no model written)"))
    for c in info.get("checks", []):
        print(f"  check {c['status']}: {c['rule']}")
    if info["commands"]:
        print("next:")
    for c in info["commands"]:
        print("  " + c)


def cmd_attribute(t, a):
    from . import attribute
    rd = _run_dir(t, a.run)
    if a.device != "cpu":
        _gpu()
    think = _think(t, a.run, a)
    attribute.run(t, rd, _adapter(t, a.run), think=think, samples=a.samples, file=a.file or None,
                  set_name=a.set or None, batch_size=a.batch_size, token_budget=a.token_budget, grad_batch=a.grad_batch,
                  top=a.top, patch_rows=a.patch_rows, steer=not a.no_steer, dev=a.device)


def cmd_live(t, a):
    from .liveedit import append
    rd = os.path.join(t.spec.path("runs"), a.run)
    if not os.path.isdir(rd):
        sys.exit(f"no run folder {rd}")
    try:
        e = append(rd, json.loads(a.edit))
    except (ValueError, json.JSONDecodeError) as ex:
        sys.exit(f"edit refused: {ex}")
    print(f"appended to {os.path.join(rd, 'live_edits.jsonl')}: {json.dumps(e)}")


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
    root = os.path.dirname(HERE)
    if root not in sys.path:
        sys.path.insert(0, root)
    suite = unittest.defaultTestLoader.discover(os.path.join(root, "tests"), top_level_dir=root)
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
                           p.add_argument("--exclude-dev", action="store_true"),
                           p.add_argument("--auto-edit", type=int, default=0,
                                          help="every N steps: find the weights behind wrong decisions and edit them"),
                           p.add_argument("--auto-plan", default="rows", choices=["rows", "rome", "steer"]),
                           p.add_argument("--auto-k", type=int, default=32, help="neurons per auto edit"),
                           p.add_argument("--auto-rows", type=int, default=64, help="check rows and control rows"),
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
                                          help="optional per-loop LoopLoRA rank inside --loop-band (0 = off)"),
                           p.add_argument("--checkpoint-every", type=int, default=0,
                                          help="save resumable adapter + optimizer checkpoint every N steps (0 = off)"),
                           p.add_argument("--resume", action="store_true",
                                          help="resume training from checkpoint.pt in the adapter folder if present"),
                           p.add_argument("--vocab-prune", type=int, default=0,
                                          help="prune student vocabulary to N domain tokens before training (0 = off)"),
                           p.add_argument("--unfreeze-embeddings", action="store_true",
                                          help="keep embed_tokens and lm_head trainable during LoRA recovery"),
                           p.add_argument("--distill-temp", type=float, default=1.0,
                                          help="temperature T for soft-label KL distillation (T^2 * KL)"))
    p = add("data")
    p.add_argument("--split", choices=["test", "train", "dev"], required=True)
    p.add_argument("--n", type=int, default=400)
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
    p = add("distill")
    p.add_argument("--target-vocab", type=int, default=49152, help="target pruned vocabulary size")
    p.add_argument("--out", default="", help="output directory for pruned model (default: <cache>/pruned_vN)")
    p.add_argument("--data", default="", help="training jsonl in data/ to count token frequencies")
    p.add_argument("--soft-from", default=None, help="optional run id whose teacher_soft.pt should be remapped")
    p.add_argument("--no-ascii-keep", action="store_true", help="do not force-keep all short ASCII code tokens")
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
    p = add("owp", run)
    p.add_argument("--program", required=True, help="JSON file with declarative Open Weight Programming steps")
    p.add_argument("--out", default="", help="optional output folder to save the programmed model")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p = sub.add_parser("chronos")
    p.add_argument("task", nargs="?")
    p.add_argument("--task", dest="task_opt", default=None)
    p.add_argument("--n", type=int, default=4, help="alternatives per failed call")
    p.add_argument("--run", default="base")
    p.add_argument("--think", dest="think", action="store_true", default=None)
    p.add_argument("--no-think", dest="think", action="store_false")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--penelope-bin", default="", help="the penelope binary (default PENELOPE_BIN, then the PATH)")
    p.add_argument("--penelope-root", default="", help="the .penelope folder that holds the recordings")
    p = add("export", run)
    p.add_argument("--out", required=True)
    p = add("scan", run, think)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                   help="cpu when weights and gradients do not fit next to the desktop (Qwen3-0.6B on 6 GB)")
    p = add("edit", run, think)
    p.add_argument("--scan", default="", help="run id whose scan to use (default: --run)")
    p.add_argument("--plan", choices=["laser", "spectrum", "rome", "memit", "steer", "arith"], required=True)
    p.add_argument("--new", default="", help="id of the new run (default: RUN-PLAN)")
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16, help="dev decoding batch")
    p.add_argument("--token-budget", type=int, default=16000, help="Qwen3-0.6B needs about 4000 on 2.4 GB free")
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--layers", default="", help="rome, memit, steer: layer indices (default: attribution.json)")
    p.add_argument("--scales", default="", help="rome, memit, steer: scales gated on dev")
    p.add_argument("--fit-file", default="", help="file in data/ to fit on (default train_file; never a test set)")
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--max-rows", type=int, default=0, help="wrong_none rows per edit (rome 64, memit 128)")
    p.add_argument("--lam", type=float, default=None, help="ridge of rome, covariance weight of memit")
    p.add_argument("--mix", default="", help="arith: candidates 'runA:1,runB:0.5;runA:0.5'")
    p.add_argument("--fit-batch", type=int, default=4)
    p.add_argument("--fit-token-budget", type=int, default=6000)
    p.add_argument("--train-batch-size", type=int, default=12, help="spectrum: training batch")
    p.add_argument("--train-token-budget", type=int, default=7000, help="spectrum: training token budget")
    p = add("attribute", run, think)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--file", default="", help="file in data/ (default train_file without dev and test ids)")
    p.add_argument("--set", default="", help="a frozen test set, read only (the result never feeds an edit)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=12000)
    p.add_argument("--grad-batch", type=int, default=2)
    p.add_argument("--top", type=int, default=200)
    p.add_argument("--patch-rows", type=int, default=128)
    p.add_argument("--no-steer", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p = add("live", run)
    p.add_argument("edit", help='one JSON line, e.g. \'{"op": "lora_scale", "factor": 0.8, "at_step": 400}\'')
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
    if a.cmd == "chronos":
        a.task = a.task_opt or a.task
        if not a.task:
            ap.error("chronos needs --task TASK")
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if os.environ.get("PANTO_OFFLINE") == "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t = task_mod.load(a.task)
    t0 = time.time()
    globals()["cmd_" + a.cmd](t, a)
    if a.cmd not in ("runs", "compare", "live") and getattr(a, "step", "") not in ("status", "pending"):
        print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
