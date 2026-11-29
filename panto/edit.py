"""Stage 8: edit. Two plans, both end in a new run that stage 5 and the comparison of stage 5 judge.

laser     no training. For the top matrices of the gradient ranking of the scan (never one on the protect list) the
          matrix is replaced by its truncated SVD at rank fraction rho. Each (matrix, rho) is scored on dev; the best
          one that gains MIN_GAIN points of call_ok over the current model is applied; up to 3 rounds, greedy.
spectrum  stage 4 again with LoRA only on the top 25 % of the linear matrices by SNR, same data and seed as the parent.
The result is written as edit.json with every tried and applied change and the abort checks of the design.
"""
import os
import time

import torch

from .io import now, read_json, write_json
from .scan import protected_matrices

RHOS = (0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01)
MIN_GAIN = 1.0          # points of call_ok on dev
MAX_GPU_S = 2 * 3600
FROZEN_DROP = 1.0       # points of call_ok on a frozen set
JSON_DROP = 0.5         # points of valid_json on a frozen set


def rank_for(rho, shape):
    return max(1, int(round(rho * min(shape))))


def truncated(U, S, Vh, k):
    """The matrix rebuilt from the top k singular triplets (float32)."""
    return (U[:, :k] * S[:k]) @ Vh[:k]


def truncate_svd(W, rho):
    """W with only the fraction rho of its rank kept. Returns (matrix, k)."""
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    k = rank_for(rho, W.shape)
    return truncated(U, S, Vh, k), k


def laser_candidates(scan, protect, top=12):
    """The top matrices of the gradient ranking without the protected ones, and the protected ones passed over."""
    blocked = protected_matrices(protect)
    cands, skipped = [], []
    for n in scan["ranking"]["gradient"]:
        if n in blocked:
            if len(cands) < top:
                skipped.append(n)
        elif len(cands) < top:
            cands.append(n)
    return cands, skipped


def run_laser(model, scan, protect, score_fn, top=12, rounds=3, rhos=RHOS, min_gain=MIN_GAIN, max_seconds=MAX_GPU_S,
              clock=time.time):
    """Greedy LASER on model, in place. score_fn(model) returns call_ok on dev in points (0 to 100).
    Returns a dict with parent_dev, final_dev, tried, applied, skipped_protected, aborted."""
    cands, skipped = laser_candidates(scan, protect, top)
    t0 = clock()
    cur = parent = score_fn(model)
    tried, applied, svd = [], [], {}
    aborted = None
    for rnd in range(1, rounds + 1):
        best = None
        for name in cands:
            if any(a["matrix"] == name for a in applied):
                continue
            lin = model.get_submodule(name)
            W0 = lin.weight.data.clone()
            if name not in svd:
                svd[name] = tuple(torch.linalg.svd(W0.float(), full_matrices=False))
            U, S, Vh = svd[name]
            for rho in rhos:
                k = rank_for(rho, W0.shape)
                lin.weight.data = truncated(U, S, Vh, k).to(W0.dtype)
                s = score_fn(model)
                lin.weight.data = W0.clone()
                tried.append(dict(round=rnd, matrix=name, rho=rho, rank=k, call_ok_dev=s, delta=round(s - cur, 3)))
                if best is None or s > best[0]:
                    best = (s, name, rho, k)
                if clock() - t0 > max_seconds:
                    aborted = "gpu_time_over_2h"
                    break
            if aborted:
                break
        if best is not None and best[0] - cur >= min_gain - 1e-9:
            s, name, rho, k = best
            lin = model.get_submodule(name)
            U, S, Vh = svd[name]
            lin.weight.data = truncated(U, S, Vh, k).to(lin.weight.dtype)
            applied.append(dict(round=rnd, matrix=name, rho=rho, rank=k, call_ok_dev=s, gain=round(s - cur, 3)))
            cur = s
        else:
            break
        if aborted:
            break
    return dict(parent_dev=parent, final_dev=cur, tried=tried, applied=applied, skipped_protected=skipped,
                aborted=aborted, seconds=round(clock() - t0, 1))


def top_snr_modules(scan, frac=0.25):
    """Names of the top frac of all linear matrices by SNR."""
    r = scan["ranking"]["snr"]
    return r[:max(1, int(round(frac * len(r))))]


def checks(dev_parent, dev_new, gpu_seconds):
    """The abort rules of the design. Two are decided here, two need the frozen sets after panto eval."""
    gain = dev_new - dev_parent
    return [
        dict(rule="call_ok falls by more than 1 point on any frozen set", status="pending", limit=FROZEN_DROP,
             how="panto eval with --guard, then panto compare for every set"),
        dict(rule="valid_json falls by more than 0.5 points on any frozen set", status="pending", limit=JSON_DROP,
             how="same eval"),
        dict(rule="no gain of at least 1 point of call_ok on dev", status="ok" if gain >= MIN_GAIN - 1e-9 else "failed",
             value=round(gain, 3), limit=MIN_GAIN),
        dict(rule="GPU time over 2 hours", status="ok" if gpu_seconds <= MAX_GPU_S else "failed",
             value=round(gpu_seconds), limit=MAX_GPU_S),
    ]


def commands(task_arg, parent, new, sets):
    c = [f"panto eval {task_arg} --run {parent} --guard      # skip when the parent has eval/*_guard already",
         f"panto eval {task_arg} --run {new} --guard"]
    c += [f"panto compare {task_arg} {parent} {new} --set {s}_guard" for s in sets]
    return c


def run(task, task_arg, run_dir, parent, scan_dir, plan, new_dir, new_run, adapter, cache_dir, think=True,
        guard=True, top=12, rounds=3, batch_size=16, token_budget=16000):
    """Runs a plan and writes edit.json into new_dir."""
    from .dev import dev_path
    from .evaluate import dev_score
    from .gpu import log_job
    from .io import read_jsonl
    from .models import load_tok
    spec = task.spec
    t0 = time.time()
    scan = read_json(os.path.join(scan_dir, "scan.json"))
    protect = read_json(os.path.join(scan_dir, "scan_protect.json"))
    if scan is None or protect is None:
        raise SystemExit(f"no scan.json in {scan_dir}: run panto scan first")
    rows = read_jsonl(dev_path(spec))
    ptr = read_json(os.path.join(run_dir, "train.json"), {})
    info = dict(stage="edit", time=now(), plan=plan, parent=parent, scan=os.path.basename(scan_dir), run=new_run,
                think=think, guard=guard, dev_rows=len(rows), parent_seed=ptr.get("seed"),
                dev_seen_in_parent_training=not ptr.get("exclude_dev", False),
                single_seed="one run and one seed (README rule 6)")
    tok = load_tok(spec["student"])
    pct = lambda m: 100.0 * m["call_ok_rate"]
    if plan == "laser":
        from .models import load_student
        model = load_student(spec["student"], adapter)
        for p in model.parameters():
            p.requires_grad_(False)
        res = run_laser(model, scan, protect, lambda m: pct(dev_score(task, m, tok, rows, think, guard, batch_size, token_budget)),
                        top=top, rounds=rounds)
        out = os.path.join(cache_dir, "model")
        model.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        info.update(res, model_dir=out, rhos=list(RHOS), top=top, rounds=rounds)
        dev_new, gpu = res["final_dev"], time.time() - t0
        info["checks"] = checks(res["parent_dev"], dev_new, gpu)
        if res["aborted"]:
            info["checks"][3]["status"] = "failed"
    else:
        from . import train
        import gc
        if not ptr:
            raise SystemExit(f"run {parent} has no train.json: the spectrum plan repeats its training")
        layers = train.layers_from_names(top_snr_modules(scan))
        data_file = os.path.join(spec.path("data"), ptr["data_file"])
        soft = os.path.join(spec.path("cache"), parent, "teacher_soft.pt")
        from .dev import dev_ids
        if ptr["mode"] != "gold" and not os.path.exists(soft):
            raise SystemExit(f"teacher labels of run {parent} are missing: {soft}")
        meta = train.run(task, new_dir, os.path.join(cache_dir, "adapter"), mode=ptr["mode"], think=think,
                         epochs=ptr["epochs"], lr=ptr["lr"], seed=ptr["seed"], weight=ptr["kl_weight"] or 0.5,
                         rank=ptr["rank"], soft_path=soft, data_file=data_file, layers=layers,
                         exclude_ids=dev_ids(spec) if ptr.get("exclude_dev") else None)
        gc.collect()
        torch.cuda.empty_cache()
        from .models import load_student
        scores = []
        for ad in (adapter, os.path.join(cache_dir, "adapter")):
            m = load_student(spec["student"], ad)
            scores.append(pct(dev_score(task, m, tok, rows, think, guard, batch_size, token_budget)))
            del m
            gc.collect()
            torch.cuda.empty_cache()
        info.update(parent_dev=scores[0], final_dev=scores[1], lora_modules=len(top_snr_modules(scan)),
                    modules=top_snr_modules(scan), train_seconds=meta["train_seconds"],
                    parent_train_seconds=ptr.get("train_seconds"))
        info["checks"] = checks(scores[0], scores[1], time.time() - t0)
    info["gpu_seconds"] = round(time.time() - t0, 1)
    info["commands"] = commands(task_arg, parent, new_run, list(spec["test_sets"]))
    write_json(os.path.join(new_dir, "edit.json"), info)
    log_job(new_dir, "edit_" + plan, time.time() - t0)
    return info
