"""panto goal: day rounds toward target scores, without a human in the loop.

goal.json next to task.json:
  targets      {test set: call right in points}, the goal (for Nostos: main 90, fresh_penelope4 90, ...)
  guard_sets   further gate sets, watched for falls only (dev9)
  cycle        the panto sleep cycle whose base is the champion (default "dream"); nights and rounds share it
  data         training file split into slices (default train_file), slices  number of slices (10)
  base         {train option: value}, the starting configuration of a round
  knobs        {train option: [values]}, the search space; one knob changes per round
  beat         {"model": HF id, "margin": points}: the goal also asks to beat this model (the untrained base) by
               margin on every target set; its scores are measured once (step reference), and each target becomes
               max(target, reference + margin)
  max_drop     largest allowed fall of one set in points (1.0)
  min_gain     smallest drop of the shortfall, or rise of the mean when the shortfall is 0, to promote (0.25)

A round: LoRA on the champion with one configuration on the next slice of the data, eval on targets and guard sets,
then promote (merge into a new champion, shared with the sleep cycle) or discard. The next configuration changes one
knob of the best one so far (coordinate search); when every neighbour failed, the best configuration repeats on new
slices. Shortfall = sum over targets of max(0, target - score). The goal is reached at shortfall 0. Then the sealed
set is read once (panto eval --unseal) and the rounds stop.

Steps (each its own command, so a runner can block the test files for train): base_eval, plan, train, eval, decide,
final, done. Long steps pause on panto.pause (signal or PANTO_STOP_FILE) and continue at the next call.
Files: <runs>/goal/state.json, round_<n>/ (round.json, eval_partial.json, decide.json), status.md;
adapters in <cache>/goal-r<n>/adapter, champions in <cache>/<cycle>/base_goal_r<n>.
"""
import gc
import os
import random
import time

import torch

from . import pause
from . import sleep as S
from .io import now, read_json, read_jsonl, write_json, write_jsonl

TRAIN_KW = {"--lr": ("lr", float), "--anchor": ("anchor", float), "--decision-weight": ("decision_weight", float),
            "--unfreeze": ("unfreeze", int), "--layers": ("layers", str), "--rank": ("rank", int),
            "--targets": ("targets", str), "--batch-size": ("batch_size", int), "--token-budget": ("token_budget", int)}
DEFAULT_BASE = {"--lr": "2e-4", "--anchor": "0.3", "--targets": "selfgen.jsonl", "--batch-size": "8",
                "--token-budget": "4500"}


def load_goal(task):
    g = read_json(os.path.join(task.spec["dir"], "goal.json"))
    if not g:
        raise SystemExit(f"no goal.json in {task.spec['dir']}")
    g.setdefault("guard_sets", [])
    g.setdefault("cycle", "dream")
    g.setdefault("slices", 10)
    g.setdefault("base", DEFAULT_BASE)
    g.setdefault("knobs", {})
    g.setdefault("max_drop", 1.0)
    g.setdefault("min_gain", 0.25)
    return g


def effective_targets(task, g):
    """Targets after the beat rule: max(goal.json target, reference score + margin) per set."""
    t = dict(g["targets"])
    ref = read_json(os.path.join(gdir(task), "reference.json"), {}).get("scores")
    if g.get("beat") and ref:
        m = float(g["beat"].get("margin", 1.0))
        t = {s: round(max(v, ref.get(s, 0.0) + m), 2) for s, v in t.items()}
    return t


def gdir(task):
    d = os.path.join(task.spec.path("runs"), "goal")
    os.makedirs(d, exist_ok=True)
    return d


def rdir(task, n):
    d = os.path.join(gdir(task), f"round_{n}")
    os.makedirs(d, exist_ok=True)
    return d


def load_state(task, g):
    st = read_json(os.path.join(gdir(task), "state.json"))
    if st is None:
        st = {"round": 1, "best_config": dict(g["base"]), "tried": [], "history": [], "done": False, "slice": 0}
    return st


def save_state(task, st):
    write_json(os.path.join(gdir(task), "state.json"), st)


def sets_of(g):
    return list(g["targets"]) + [s for s in g["guard_sets"] if s not in g["targets"]]


def shortfall(scores, targets):
    return round(sum(max(0.0, t - scores.get(s, 0.0)) for s, t in targets.items()), 2)


def mean(scores, sets):
    v = [scores[s] for s in sets if s in scores]
    return sum(v) / len(v) if v else 0.0


def decide_rule(new, old, g):
    """Promote when no set falls by more than max_drop and the shortfall drops by at least min_gain, or the shortfall
    stays at 0 and the mean of all sets rises by at least min_gain."""
    sets = sets_of(g)
    targets = g.get("_targets") or g["targets"]
    delta = {s: round(new[s] - old[s], 2) for s in sets if s in new and s in old}
    worst = min(delta.values()) if delta else 0.0
    sf_new, sf_old = shortfall(new, targets), shortfall(old, targets)
    gain = mean(new, sets) - mean(old, sets)
    better = sf_new <= sf_old - g["min_gain"] or (sf_old == 0 and sf_new == 0 and gain >= g["min_gain"])
    return dict(delta=delta, worst=round(worst, 2), shortfall_old=sf_old, shortfall_new=sf_new,
                mean_gain=round(gain, 2), promote=bool(delta) and worst >= -g["max_drop"] and better)


def neighbours(best, knobs):
    """Configurations that differ from best in exactly one knob, in a fixed order."""
    out = []
    for k, vals in knobs.items():
        for v in vals:
            if str(best.get(k, "")) != str(v):
                c = dict(best)
                if v in ("", None):
                    c.pop(k, None)
                else:
                    c[k] = str(v)
                out.append(c)
    return out


def rank_knobs_by_history(st, g):
    """Order knob keys by past promotion / shortfall-reduction success so productive knobs are explored first."""
    scores = {k: 0.0 for k in g["knobs"]}
    best = st.get("best_config", {})
    for h in st.get("history", []):
        cfg = h.get("config") or {}
        if h.get("stale"):
            continue
        sf_delta = (h.get("shortfall_old", 0.0) - h.get("shortfall_new", 0.0))
        reward = (1.0 + max(0.0, sf_delta)) if h.get("promote") else -0.1
        for k, v in cfg.items():
            if k in scores and str(best.get(k, "")) != str(v):
                scores[k] += reward
    return {k: g["knobs"][k] for k in sorted(g["knobs"], key=lambda k: -scores[k])}


def next_config(st, g):
    """The first neighbour of the best configuration not tried since the best last changed, ordered by knob history."""
    tried = [dict(sorted(c.items())) for c in st["tried"]]
    ranked_knobs = rank_knobs_by_history(st, g)
    for c in neighbours(st["best_config"], ranked_knobs):
        if dict(sorted(c.items())) not in tried:
            return c, "neighbour"
    return dict(st["best_config"]), "repeat"


def train_kwargs(config):
    kw = {}
    for k, v in config.items():
        if k not in TRAIN_KW:
            raise SystemExit(f"goal.json knob {k} is not a train option panto goal knows ({', '.join(TRAIN_KW)})")
        name, typ = TRAIN_KW[k]
        kw[name] = typ(v)
    if "layers" in kw:
        from .cli import parse_layers
        kw["layers"] = parse_layers(kw["layers"])
    return kw


def champion(task, g, need=True):
    """State of the sleep cycle that holds the champion. need: stop when the cycle was never started (panto sleep
    --step init), since a default state would start from the untrained student."""
    S.TAG = g["cycle"]
    if need and not os.path.exists(S.paths(task)[1]):
        raise SystemExit(f"cycle {g['cycle']} has no state.json: start it with panto sleep --tag {g['cycle']} --step init")
    return S.load_state(task)


def champion_scores(task, g, cyc=None):
    cyc = cyc or champion(task, g)
    key = f"{cyc['base']}|{','.join(sorted(sets_of(g)))}|0"
    return cyc.get("base_evals", {}).get(key), key


def pending(task):
    g = load_goal(task)
    st = load_state(task, g)
    if st["done"]:
        return st["round"], ("final" if not os.path.exists(os.path.join(gdir(task), "final.json")) else "done")
    if g.get("beat") and not os.path.exists(os.path.join(gdir(task), "reference.json")):
        return st["round"], "reference"
    S.TAG = g["cycle"]
    if not os.path.exists(S.paths(task)[1]):
        return st["round"], "wait"
    if champion_scores(task, g)[0] is None:
        return st["round"], "base_eval"
    n = st["round"]
    d = rdir(task, n)
    if not os.path.exists(os.path.join(d, "round.json")):
        return n, "plan"
    if not os.path.exists(os.path.join(task.spec.path("cache"), f"goal-r{n}", "adapter", "adapter_config.json")):
        return n, "train"
    part = read_json(os.path.join(d, "eval_partial.json"), {})
    if any(s not in part for s in sets_of(g)):
        return n, "eval"
    return n, "decide"


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_sets(task, g, run_dir, adapter, part_path, batch_size, token_budget):
    from .evaluate import evaluate
    part = read_json(part_path, {})
    for s in sets_of(g):
        if s in part:
            continue
        if pause.requested():
            pause.exit_paused(f"eval, {len(part)} set scores saved to {part_path}")
        r = evaluate(task, run_dir, adapter, sets=[s], batch_size=batch_size, token_budget=token_budget)
        part.update({k: round(100 * v["all"]["call_ok_rate"], 2) for k, v in r.items()})
        write_json(part_path, part)
        _free()
    return part


def step_reference(task, batch_size=6, token_budget=4000):
    """Scores of the model to beat (goal.json beat.model) on the target and guard sets, measured once."""
    g = load_goal(task)
    model = g["beat"]["model"]
    task.spec["student"] = model
    part_p = os.path.join(gdir(task), "reference_partial.json")
    scores = _eval_sets(task, g, os.path.join(gdir(task), "reference"), None, part_p, batch_size, token_budget)
    write_json(os.path.join(gdir(task), "reference.json"), dict(model=model, time=now(), scores=scores))
    os.remove(part_p)
    print({"reference": model, "scores": scores, "targets": effective_targets(task, g)}, flush=True)


def step_base_eval(task, batch_size=6, token_budget=4000):
    g = load_goal(task)
    cyc = champion(task, g)
    task.spec["student"] = cyc["base"]
    part_p = os.path.join(gdir(task), "base_eval_partial.json")
    if read_json(part_p, {}).get("_base") not in (None, cyc["base"]):
        os.remove(part_p)
    scores = _eval_sets(task, g, os.path.join(gdir(task), "base_eval"), None, part_p, batch_size, token_budget)
    scores.pop("_base", None)
    cyc = champion(task, g)
    _, key = champion_scores(task, g, cyc)
    cyc.setdefault("base_evals", {})[key] = scores
    write_json(S.paths(task)[1], cyc)
    os.remove(part_p)
    print({"champion": cyc["base"], "scores": scores, "shortfall": shortfall(scores, effective_targets(task, g))}, flush=True)


def slice_rows(task, g, k):
    """Slice k of the training data: a fixed shuffle (seed 20261130) cut into g["slices"] parts, test rows dropped."""
    rows = read_jsonl(os.path.join(task.spec.path("data"), g.get("data") or task.spec["train_file"]))
    ids, texts = S.test_keys(task)
    rows, _ = S.drop_test_rows(rows, ids, texts)
    random.Random(20261130).shuffle(rows)
    n = g["slices"]
    return rows[k % n::n]


def step_plan(task):
    g = load_goal(task)
    st = load_state(task, g)
    n = st["round"]
    config, kind = next_config(st, g)
    k = st["slice"]
    rows = slice_rows(task, g, k)
    d = rdir(task, n)
    write_jsonl(os.path.join(d, "rows.jsonl"), rows)
    cyc = champion(task, g)
    meta = dict(round=n, time=now(), config=config, kind=kind, slice=k, rows=len(rows), base=cyc["base"])
    write_json(os.path.join(d, "round.json"), meta)
    st["slice"] = k + 1
    save_state(task, st)
    print(meta, flush=True)


def step_train(task, seed=0):
    from . import train as T
    n = load_state(task, load_goal(task))["round"]
    d = rdir(task, n)
    meta = read_json(os.path.join(d, "round.json"))
    kw = train_kwargs(meta["config"])
    tf = kw.pop("targets", None)
    task.spec["student"] = meta["base"]
    run_dir = os.path.join(task.spec.path("runs"), f"goal-r{n}")
    os.makedirs(run_dir, exist_ok=True)
    out = os.path.join(task.spec.path("cache"), f"goal-r{n}", "adapter")
    T.run(task, run_dir, out, mode="gold", seed=seed, rows=read_jsonl(os.path.join(d, "rows.jsonl")),
          targets_file=os.path.join(task.spec.path("data"), tf) if tf else None, ckpt_dir=run_dir, **kw)
    _free()


def step_eval(task, batch_size=6, token_budget=4000):
    g = load_goal(task)
    n = load_state(task, g)["round"]
    d = rdir(task, n)
    meta = read_json(os.path.join(d, "round.json"))
    task.spec["student"] = meta["base"]
    _eval_sets(task, g, os.path.join(task.spec.path("runs"), f"goal-r{n}"),
               os.path.join(task.spec.path("cache"), f"goal-r{n}", "adapter"),
               os.path.join(d, "eval_partial.json"), batch_size, token_budget)


def step_decide(task):
    from .models import load_student, load_tok
    g = load_goal(task)
    st = load_state(task, g)
    n = st["round"]
    d = rdir(task, n)
    meta = read_json(os.path.join(d, "round.json"))
    new = read_json(os.path.join(d, "eval_partial.json"))
    cyc = champion(task, g)
    old, key = champion_scores(task, g, cyc)
    g["_targets"] = effective_targets(task, g)
    out = dict(round=n, time=now(), config=meta["config"], kind=meta["kind"], base_in=meta["base"], new=new, old=old,
               targets=g["_targets"])
    if cyc["base"] != meta["base"]:
        out.update(promote=False, stale=True)            # a night was released while this round ran
    else:
        out.update(decide_rule(new, old, g))
    adapter = os.path.join(task.spec.path("cache"), f"goal-r{n}", "adapter")
    if out["promote"]:
        nb = os.path.join(task.spec.path("cache"), g["cycle"], f"base_goal_r{n}")
        os.makedirs(nb, exist_ok=True)
        tok = load_tok(meta["base"])
        model = load_student(meta["base"], adapter)
        model.save_pretrained(nb, safe_serialization=True)
        tok.save_pretrained(nb)
        del model
        _free()
        cyc = champion(task, g)
        cyc["base"] = nb
        cyc.setdefault("base_evals", {})[f"{nb}|{','.join(sorted(sets_of(g)))}|0"] = new
        st["base_evals"] = cyc["base_evals"]
        cyc.setdefault("goal_promotions", []).append({"round": n, "base": nb, "time": now()})
        write_json(S.paths(task)[1], cyc)
        S.prune_old_bases(os.path.join(task.spec.path("cache"), g["cycle"]), nb, keep_last=2)
        st["best_config"] = dict(meta["config"])
        st["tried"] = []
        out["base_out"] = nb
    elif not out.get("stale"):
        st["tried"].append(dict(meta["config"]))
        out["base_out"] = cyc["base"]
    else:
        out["base_out"] = cyc["base"]   # stale round: do not mark config as tried on the new champion
    best = new if out["promote"] else old
    st["done"] = shortfall(best, g["_targets"]) == 0
    st["history"].append({k: out.get(k) for k in ("round", "config", "kind", "promote", "worst", "shortfall_old",
                                                   "shortfall_new", "mean_gain", "stale")})
    st["round"] = n + 1
    write_json(os.path.join(d, "decide.json"), out)
    save_state(task, st)
    print({k: out.get(k) for k in ("round", "promote", "delta", "shortfall_old", "shortfall_new", "stale")}, flush=True)


def step_final(task, batch_size=6, token_budget=4000):
    from .evaluate import evaluate
    g = load_goal(task)
    cyc = champion(task, g)
    task.spec["student"] = cyc["base"]
    res = {}
    for name in (task.spec.get("sealed_sets") or {}):
        r = evaluate(task, os.path.join(gdir(task), "final"), None, batch_size=batch_size, token_budget=token_budget,
                     unseal=name, why="panto goal: targets reached")
        res.update({k: round(100 * v["all"]["call_ok_rate"], 2) for k, v in r.items()})
    out = dict(time=now(), champion=cyc["base"], scores=champion_scores(task, g, cyc)[0], sealed=res)
    write_json(os.path.join(gdir(task), "final.json"), out)
    print(out, flush=True)


def status(task):
    """Text report of the goal: champion against targets, rounds, nights, the open step. Also written to status.md."""
    g = load_goal(task)
    st = load_state(task, g)
    n, step = pending(task)
    if step == "wait":
        text = f"# panto goal, {now()}\n\nDer Zyklus {g['cycle']} ist noch nicht gestartet (state.json fehlt).\n"
        print(text, flush=True)
        return text
    cyc = champion(task, g)
    sc, _ = champion_scores(task, g, cyc)
    L = [f"# panto goal, {now()}", "",
         f"Champion: {os.path.basename(cyc['base'].rstrip('/'))}. Offener Schritt: Runde {n} {step}."]
    tg = effective_targets(task, g)
    ref = read_json(os.path.join(gdir(task), "reference.json"), {})
    if ref:
        L.append(f"Zu schlagen: {ref['model']} " + ", ".join(f"{k} {v:.1f}" for k, v in ref["scores"].items()) + ".")
    if sc:
        L.append(f"Fehlbetrag zum Ziel: {shortfall(sc, tg):.1f} Punkte.")
        for s in sets_of(g):
            t = tg.get(s)
            L.append(f"- {s}: {sc.get(s, float('nan')):.1f}" + (f" (Ziel {t}, {'erreicht' if sc.get(s, 0) >= t else 'offen'})" if t else " (Wache)"))
    h = st["history"]
    L += ["", f"Runden: {len(h)}, übernommen {sum(1 for x in h if x.get('promote'))}, "
              f"veraltet {sum(1 for x in h if x.get('stale'))}. Beste Konfiguration: {st['best_config']}."]
    for x in h[-5:]:
        L.append(f"- Runde {x['round']} {x['kind']} {x['config']}: {'übernommen' if x.get('promote') else 'verworfen'}, "
                 f"Fehlbetrag {x.get('shortfall_old')} -> {x.get('shortfall_new')}")
    nights = cyc.get("history", [])
    L += ["", f"Nächte: {len(nights)}, freigegeben {sum(1 for x in nights if x.get('released'))}."]
    if st["done"]:
        L.append("Ziel erreicht." + (f" Schluss-Prüfsatz: {read_json(os.path.join(gdir(task), 'final.json'), {}).get('sealed')}"
                                     if os.path.exists(os.path.join(gdir(task), 'final.json')) else " Schluss-Prüfung offen."))
    text = "\n".join(L) + "\n"
    open(os.path.join(gdir(task), "status.md"), "w", encoding="utf-8").write(text)
    print(text, flush=True)
    return text


def run_step(task, step, batch_size=6, token_budget=4000, seed=0):
    t0 = time.time()
    fn = {"reference": lambda: step_reference(task, batch_size, token_budget),
          "base_eval": lambda: step_base_eval(task, batch_size, token_budget), "plan": lambda: step_plan(task),
          "train": lambda: step_train(task, seed), "eval": lambda: step_eval(task, batch_size, token_budget),
          "decide": lambda: step_decide(task), "final": lambda: step_final(task, batch_size, token_budget)}
    if step not in fn:
        raise SystemExit(f"nothing to run for step {step}")
    fn[step]()
    print(f"goal step {step} done in {time.time() - t0:.0f} s", flush=True)
