"""panto sleep: one night of the sleep cycle on a LoRA student (Paper 79 section 6.3, Paper 80 section 6.2).

A night has three steps. Each step is its own command, so a wrapper can run the train step in a systemd unit that
cannot read the test sets (InaccessiblePaths, see night.sh).

  prepare   The night base is the merged model of the last released night (night 1: task.json student).
            dreams:   the night base answers replay rows (old tools) greedily. The answers enter training with the KL
                      anchor alone (no cross entropy), dream_frac of all training rows. The anchor teacher is the
                      night base with the adapter switched off, so the KL pulls toward the last released model.
            practice: the night base samples k answers per practice row at temperature T. The task's own scorer
                      checks each one (call_ok: the whole call equals gold, strict JSON). Every passed answer goes
                      into bank.jsonl once per (id, text). The bank only grows; no entry is ever replaced.
            The training rows are all bank entries, real gold rows (real_frac of the non dream rows) and the dreams.
            Rows whose id or request text sits in a test set are dropped here and counted.
  train     LoRA on the night base, mode gold, anchor on the dreams (and on every row with --anchor-all). It reads
            night_<n>/train_rows.jsonl and nothing else from data/.
  morning   The new adapter and the night base are scored on the gate sets (frozen test sets). The night is released
            when no gate set falls by more than max_drop points and the mean change is at least min_gain. A released
            adapter is merged into the next night base (W + scale * B A, exact, so a LoRA adapter needs no
            distillation to consolidate). A rejected night leaves the base as it was. The bank keeps its entries.

Files (TAG names one cycle, default "sleep"): <runs>/<TAG>/state.json, bank.jsonl, night_<n>/ (dreams.jsonl,
train_rows.jsonl, prepare.json, gate.json); adapters in <cache>/<TAG>-n<n>/adapter; night bases in
<cache>/<TAG>/base_n<n> (about 1.2 GB each in bf16). panto sleep --step init --base DIR starts a cycle on a model folder.
Other panto commands on a night run need PANTO_STUDENT=<night base> (gate.json names it).
"""
import gc
import hashlib
import json
import os
import random
import time

import torch

from . import pause
from .gpu import Timer, log_job
from .io import now, read_json, read_jsonl, write_json, write_jsonl

TAG = "sleep"          # name of one cycle (one seed): runs/<TAG>/, runs/<TAG>-n<n>/, <cache>/<TAG>/, set by --tag


def paths(task):
    d = os.path.join(task.spec.path("runs"), TAG)
    os.makedirs(d, exist_ok=True)
    return d, os.path.join(d, "state.json"), os.path.join(d, "bank.jsonl")


def load_state(task):
    _, sp, _ = paths(task)
    return read_json(sp, {"night": 0, "base": task.spec["student"], "history": [], "base_evals": {}})


def init(task, base):
    """Starts a cycle on a model folder (for example panto export of the best run) in place of task.json student."""
    _, sp, _ = paths(task)
    if os.path.exists(sp):
        raise SystemExit(f"{sp} exists: this cycle has started, use another --tag")
    b = os.path.expanduser(base)
    st = {"night": 0, "base": os.path.abspath(b) if os.path.exists(b) else base, "history": [], "base_evals": {}}
    write_json(sp, st)
    print(st, flush=True)
    return st


def night_dir(task, n):
    d = os.path.join(paths(task)[0], f"night_{n}")
    os.makedirs(d, exist_ok=True)
    return d


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _text_key(row):
    raw = str(row.get("request") or row.get("prompt") or "").strip().lower()
    return hashlib.sha1(raw.encode()).hexdigest() if raw else None


def test_keys(task):
    """Ids and request/prompt hashes of every test set row. Only prepare and morning call this, never train."""
    ids, texts = set(), set()
    for fname in task.spec["test_sets"].values():
        for r in read_jsonl(os.path.join(task.spec.path("data"), fname)):
            ids.add(r["id"])
            tk = _text_key(r)
            if tk:
                texts.add(tk)
    return ids, texts


def drop_test_rows(rows, ids, texts):
    keep = []
    for r in rows:
        tk = _text_key(r)
        if r["id"] not in ids and (tk is None or tk not in texts):
            keep.append(r)
    return keep, len(rows) - len(keep)


def bank_add(bank, seen, row, target, night):
    """Appends one passed answer unless the same (id, target) is already in the bank (seen holds those pairs).
    Returns True when added."""
    key = (row["id"], target)
    if key in seen:
        return False
    seen.add(key)
    bank.append({"id": row["id"], "target": target, "night": night, "row": row})
    return True


def compact_bank(bank, max_per_id=2):
    """Keep at most max_per_id newest entries per row id so bank.jsonl stays bounded across many nights."""
    if max_per_id <= 0:
        return list(bank)
    counts = {}
    kept = []
    for entry in reversed(bank):
        rid = entry["id"]
        c = counts.get(rid, 0)
        if c < max_per_id:
            kept.append(entry)
            counts[rid] = c + 1
    kept.reverse()
    return kept


def select_replay(replay, practice_ids, bank, n, seed):
    """Forgetting-aware replay selection: prefer rows outside practice_ids and under-represented in bank."""
    rng = random.Random(seed)
    pool = [r for r in replay if r["id"] not in practice_ids] or list(replay)
    bank_ids = {b["id"] for b in bank}
    # Rows not yet mastered in bank get priority 0, mastered rows priority 1; shuffle within each tier.
    cold = [r for r in pool if r["id"] not in bank_ids]
    warm = [r for r in pool if r["id"] in bank_ids]
    rng.shuffle(cold)
    rng.shuffle(warm)
    return (cold + warm)[:n]


def prune_old_bases(cache_tag_dir, keep_base, keep_last=2):
    """Remove old merged base_n* / base_goal_r* folders beyond keep_last most recent (never removing keep_base)."""
    import shutil
    if not os.path.isdir(cache_tag_dir):
        return []
    keep_abs = os.path.abspath(keep_base) if keep_base else ""
    dirs = []
    for name in os.listdir(cache_tag_dir):
        p = os.path.join(cache_tag_dir, name)
        if os.path.isdir(p) and (name.startswith("base_n") or name.startswith("base_goal_r")):
            dirs.append((os.path.getmtime(p), p))
    dirs.sort(reverse=True)
    removed = []
    kept = 0
    for _, p in dirs:
        if os.path.abspath(p) == keep_abs:
            continue
        if kept < keep_last:
            kept += 1
            continue
        shutil.rmtree(p, ignore_errors=True)
        removed.append(p)
    return removed


def mix_rows(bank, practice, dreams, real_frac, dream_frac, seed):
    """Training rows of one night: every bank entry, real gold rows and dreams.
    real rows = real_frac of the non dream rows, dreams = dream_frac of all rows (both rounded, capped by supply)."""
    rng = random.Random(seed)
    own = [dict(b["row"], _target=b["target"], _anchor=False) for b in bank]
    n_real = round(real_frac / (1 - real_frac) * len(own)) if own else len(practice)
    real = [dict(r, _anchor=False) for r in rng.sample(practice, min(n_real, len(practice)))]
    n_dream = round(dream_frac / (1 - dream_frac) * (len(own) + len(real)))
    dr = [dict(d["row"], _target=d["target"], _ce=False, _anchor=True) for d in rng.sample(dreams, min(n_dream, len(dreams)))]
    rows = own + real + dr
    rng.shuffle(rows)
    return rows, dict(bank=len(own), real=len(real), dreams=len(dr))


def gate(new, base, max_drop=1.0, min_gain=0.0):
    """new, base: {set: call_ok_rate in points}. Released when no set falls by more than max_drop points and the mean
    change is at least min_gain."""
    delta = {s: round(new[s] - base[s], 2) for s in new if s in base}
    worst = min(delta.values()) if delta else 0.0
    mean = sum(delta.values()) / len(delta) if delta else 0.0
    ok = bool(delta) and worst >= -max_drop and mean >= min_gain
    return dict(delta=delta, worst=round(worst, 2), mean=round(mean, 2), released=ok)


def _generate(task, model, tok, rows, think, k, temperature, batch_size, token_budget, max_new, seed, partial=None):
    """k answers per row. With partial (a jsonl), every finished batch is appended there and skipped on a later call,
    so a paused prepare continues where it stopped. Sample round s uses the seed seed * 1000 + s."""
    from .generate import batches_by_length, decode_batch
    done = {}
    if partial and os.path.exists(partial):
        for x in read_jsonl(partial):
            done[(x["i"], x["s"])] = x["o"]
    prompts = [task.prompt(tok, r, think) for r in rows]
    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    dev = next(model.parameters()).device
    total_target = len(rows) * k
    start_done = len(done)
    t_start = time.time()
    t_log = t_start
    print(f"  [prepare] generating {total_target} answers ({start_done} resumed, bs={batch_size}, budget={token_budget})...", flush=True)
    f = open(partial, "a", encoding="utf-8") if partial else None
    try:
        for s in range(k):
            gen = torch.Generator(device=dev).manual_seed(seed * 1000 + s) if temperature > 0 else None
            for idx in batches_by_length(lens, batch_size, token_budget):
                if all((i, s) in done for i in idx):
                    continue
                if pause.requested():
                    pause.exit_paused(f"generation, {len(done)} of {total_target} answers saved to {partial}")
                for i, o in zip(idx, decode_batch(model, tok, [prompts[i] for i in idx], task, think, None, max_new,
                                                  temperature, gen)):
                    done[(i, s)] = o["output"].strip()
                    if f:
                        f.write(json.dumps({"i": i, "s": s, "o": done[(i, s)]}, ensure_ascii=False) + "\n")
                if f:
                    f.flush()
                now_t = time.time()
                if now_t - t_log >= 15.0 or len(done) >= total_target:
                    dt = max(0.1, now_t - t_start)
                    made = len(done) - start_done
                    rate = made / dt
                    rem = max(0, total_target - len(done))
                    eta = (rem / rate / 60.0) if rate > 0 else 0.0
                    pct = 100.0 * len(done) / max(1, total_target)
                    print(f"  [prepare] {len(done)}/{total_target} ({pct:.1f}%) | {rate:.2f} ans/s | ETA {eta:.1f} min", flush=True)
                    t_log = now_t
    finally:
        if f:
            f.close()
    return [[done[(i, s)] for s in range(k)] for i in range(len(rows))]


def prepare(task, night, practice_file=None, replay_file=None, k=4, temperature=0.8, real_frac=0.3, dream_frac=0.25,
            practice_limit=0, replay_limit=0, think=True, batch_size=8, token_budget=4000, max_new=320, seed=0):
    from .models import load_student, load_tok
    t0 = time.time()
    st = load_state(task)
    base = st["base"]
    data = task.spec.path("data")
    nd = night_dir(task, night)
    rng = random.Random(1000 * night + seed)
    practice = read_jsonl(os.path.join(data, practice_file or task.spec["train_file"]))
    replay = read_jsonl(os.path.join(data, replay_file or task.spec["train_file"]))
    ids, texts = test_keys(task)
    practice, drop_p = drop_test_rows(practice, ids, texts)
    replay, drop_r = drop_test_rows(replay, ids, texts)
    pids = {r["id"] for r in practice}
    if practice_limit:
        practice = rng.sample(practice, min(practice_limit, len(practice)))
    _, _, bp = paths(task)
    bank = compact_bank(read_jsonl(bp)) if os.path.exists(bp) else []
    n_bank0 = len(bank)
    # dreams: enough rows for dream_frac of the largest mix this night can build
    need = round(dream_frac / (1 - dream_frac) * (n_bank0 + len(practice) * (1 + real_frac / (1 - real_frac))))
    replay = select_replay(replay, pids, bank, replay_limit or need, 1000 * night + seed)
    tok = load_tok(base)
    model = load_student(base)
    with Timer() as t:
        dream_out = _generate(task, model, tok, replay, think, 1, 0.0, batch_size, token_budget, max_new, seed,
                              os.path.join(nd, "dreams_partial.jsonl"))
        cand = _generate(task, model, tok, practice, think, k, temperature, batch_size, token_budget, max_new,
                         1000 * night + seed, os.path.join(nd, "practice_partial.jsonl"))
    del model
    _free()
    dreams = [{"id": r["id"], "target": o[0], "row": r} for r, o in zip(replay, dream_out) if o and o[0]]
    write_jsonl(os.path.join(nd, "dreams.jsonl"), [{"id": d["id"], "target": d["target"]} for d in dreams])
    passed, added, rows_with_pass, gold_same = 0, 0, 0, 0
    seen = {(b["id"], b["target"]) for b in bank}
    for r, outs in zip(practice, cand):
        hit = False
        for o in outs:
            if not task.score(r, o).get("call_ok"):
                continue
            passed += 1
            hit = True
            gold_same += o == task.target(r, think).strip()
            added += bank_add(bank, seen, r, o, night)          # gold equal answers count too (Paper 80: keep all passes)
        rows_with_pass += hit
    write_jsonl(bp, bank)
    rows, mix = mix_rows(bank, practice, dreams, real_frac, dream_frac, 1000 * night + seed)
    write_jsonl(os.path.join(nd, "train_rows.jsonl"), rows)
    meta = dict(stage="sleep_prepare", time=now(), night=night, base=base, practice_rows=len(practice),
                replay_rows=len(replay), dropped_test_rows=dict(practice=drop_p, replay=drop_r), k=k,
                temperature=temperature, candidates=len(practice) * k, passed=passed, rows_with_pass=rows_with_pass,
                identical_to_gold=gold_same, bank_before=n_bank0, bank_added=added, bank_after=len(bank),
                pass_rate=round(passed / max(1, len(practice) * k), 4), mix=mix, real_frac=real_frac,
                dream_frac=dream_frac, seconds=round(t.s, 1))
    write_json(os.path.join(nd, "prepare.json"), meta)
    log_job(nd, "sleep_prepare", time.time() - t0, rows=len(practice) * k + len(replay))
    print(meta, flush=True)
    return meta


def night_base(task, night):
    """The base a night was prepared on (prepare.json). Train and morning use it, so a base promoted by panto goal in
    the day cannot mix into a night that started before."""
    pr = read_json(os.path.join(night_dir(task, night), "prepare.json"), {})
    return pr.get("base") or load_state(task)["base"]


def train(task, night, out_dir, anchor=0.3, anchor_all=False, lr=2e-4, rank=16, batch_size=8, token_budget=4500,
          seed=0, think=True, probe=0):
    from . import train as T
    nd = night_dir(task, night)
    rows = read_jsonl(os.path.join(nd, "train_rows.jsonl"))
    if anchor <= 0 and any(r.get("_ce") is False for r in rows):
        raise SystemExit("dreams train through the anchor alone: set --anchor above 0")
    if anchor_all:
        for r in rows:
            r["_anchor"] = True
    task.spec["student"] = night_base(task, night)
    run_dir = os.path.join(task.spec.path("runs"), f"{TAG}-n{night}")
    os.makedirs(run_dir, exist_ok=True)
    act_p = os.path.join(nd, "act_guard.pt")
    guard_act = act_p if os.path.exists(act_p) else None
    meta = T.run(task, run_dir, out_dir, mode="gold", think=think, lr=lr, seed=seed, rank=rank, batch_size=batch_size,
                 token_budget=token_budget, anchor=anchor, rows=rows, probe=probe, ckpt_dir=run_dir,
                 guard_act=guard_act)
    _free()
    return meta


def pending(task, night, adapter):
    """The next step of a night: prepare, train, morning or done."""
    nd = night_dir(task, night)
    if not os.path.exists(os.path.join(nd, "prepare.json")):
        return "prepare"
    if not os.path.exists(os.path.join(adapter, "adapter_config.json")):
        return "train"
    if not os.path.exists(os.path.join(nd, "gate.json")):
        return "morning"
    return "done"


def _rates(results):
    return {k: round(100 * v["all"]["call_ok_rate"], 2) for k, v in results.items()}


def morning(task, night, adapter, sets=None, max_drop=1.0, min_gain=0.0, think=True, batch_size=6, token_budget=4000,
            limit=0):
    from .evaluate import evaluate
    from .models import load_student, load_tok
    t0 = time.time()
    _, sp, _ = paths(task)
    st = load_state(task)
    base = night_base(task, night)
    if base != st["base"]:                                # panto goal promoted a new base after this night began
        out = dict(stage="sleep_morning", time=now(), night=night, base_in=base, base_out=st["base"], released=False,
                   stale=True, worst=0.0, mean=0.0, delta={}, new={}, base={})
        st["night"] = max(st["night"], night)
        st["history"].append({k: out[k] for k in ("night", "base_in", "base_out", "released", "worst", "mean", "delta")})
        write_json(os.path.join(night_dir(task, night), "gate.json"), out)
        write_json(sp, st)
        print(f"night {night} is stale: prepared on {base}, the base is now {st['base']}", flush=True)
        return out
    task.spec["student"] = base
    sets = sets or list(task.spec["test_sets"])
    run_dir = os.path.join(task.spec.path("runs"), f"{TAG}-n{night}")
    key = f"{base}|{','.join(sorted(sets))}|{limit}"
    part_p = os.path.join(night_dir(task, night), "morning_partial.json")
    part = read_json(part_p, {"base": {}, "new": {}})     # finished sets survive a pause

    def score(which, d, ad):
        for s in sets:
            if s in part[which]:
                continue
            if pause.requested():
                pause.exit_paused(f"morning, {sum(map(len, part.values()))} set scores saved to {part_p}")
            part[which].update(_rates(evaluate(task, d, ad, think=think, sets=[s], batch_size=batch_size,
                                               token_budget=token_budget, limit=limit)))
            write_json(part_p, part)
            _free()
        return {s: part[which][s] for s in sets}

    if key not in st.setdefault("base_evals", {}):
        bdir = os.path.join(paths(task)[0], "base_eval", f"n{night}")
        os.makedirs(bdir, exist_ok=True)
        st["base_evals"][key] = score("base", bdir, None)
        write_json(sp, st)
    b = st["base_evals"][key]
    n = score("new", run_dir, adapter)
    g = gate(n, b, max_drop, min_gain)
    out = dict(stage="sleep_morning", time=now(), night=night, base_in=base, adapter=adapter, new=n, base=b, **g,
               max_drop=max_drop, min_gain=min_gain, lora_scale=float(os.environ.get("PANTO_LORA_SCALE", "1")))
    if g["released"]:
        nb = os.path.join(task.spec.path("cache"), TAG, f"base_n{night}")
        os.makedirs(nb, exist_ok=True)
        tok = load_tok(base)
        model = load_student(base, adapter)                 # merged: W + scale * B A
        model.save_pretrained(nb, safe_serialization=True)
        tok.save_pretrained(nb)
        del model
        _free()
        st["base"] = nb
        st["base_evals"][f"{nb}|{','.join(sorted(sets))}|{limit}"] = n
        prune_old_bases(os.path.join(task.spec.path("cache"), TAG), nb, keep_last=2)
    out["base_out"] = st["base"]
    st["night"] = max(st["night"], night)
    st["history"].append({k: out[k] for k in ("night", "base_in", "base_out", "released", "worst", "mean", "delta")})
    write_json(os.path.join(night_dir(task, night), "gate.json"), out)
    write_json(sp, st)
    log_job(night_dir(task, night), "sleep_morning", time.time() - t0)
    print({k: out[k] for k in ("night", "new", "base", "delta", "released", "base_out")}, flush=True)
    return out
