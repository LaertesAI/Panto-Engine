"""Stage 4: LoRA on the student.

Modes: gold  cross entropy on the target text
       soft  KL divergence to the teacher's top-k log probabilities at every target token
       mix   gold + weight * soft (default weight 0.5); rows without soft labels count with gold alone
anchor A (any mode): + A * KL(base || student) at the target tokens, the base being the same model with the adapter
       switched off (one extra forward pass without gradients, no second model in memory). It keeps the student near
       the untrained model where the target does not force a change. r9-q3 lost 8 to 33 points against untrained
       Qwen3-0.6B on official BFCL (28.11.2026). anchor_sources limits the anchor to rows of these sources.
targets: a jsonl of {"id", "target"} that replaces task.target for those rows (panto selfgen writes it).
The output layer runs in chunks of 192 positions, so the memory stays bounded on a 6 GB card.
"""
import math
import os
import random
import time

import torch
from torch.utils.checkpoint import checkpoint

from .gpu import Timer, log_job, peak_mib
from .io import file_hash, now, read_jsonl, write_json
from .models import end_text, inner_and_head, load_student, load_tok

CHUNK = 192
ANCHOR_CHUNK = 48       # the anchor holds two full-vocabulary log softmax tensors per chunk: 48 x 151936 x 4 B = 29 MB each
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_SUB = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


def lora_targets(layers=None):
    """The module names LoRA attaches to. layers=None: the seven module types in every layer (the default).
    layers={index: [module names]}: only those modules in those layers, as full names, so peft matches exactly them."""
    if layers is None:
        return list(LORA_TARGETS)
    out = []
    for i in sorted(layers, key=int):
        for m in layers[i]:
            if m not in _SUB:
                raise ValueError(f"unknown module {m}")
            out.append(f"model.layers.{int(i)}.{_SUB[m]}.{m}")
    if not out:
        raise ValueError("layers selects no module")
    return out


def layers_from_names(names):
    """['model.layers.3.mlp.down_proj', ...] -> {3: ['down_proj'], ...}"""
    out = {}
    for n in names:
        parts = n.split(".")
        out.setdefault(int(parts[parts.index("layers") + 1]), []).append(parts[-1])
    return out


def _ce_chunk(head, h, t):
    return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")


def _kl_chunk(head, h, tix, tlp):
    lps = torch.log_softmax(head(h).float(), -1)
    pt = torch.softmax(tlp, -1)                          # teacher top k, scaled to sum 1
    return (pt * (torch.log(pt + 1e-12) - lps.gather(-1, tix))).sum()


def _anchor_chunk(head, h, h0):
    lps = torch.log_softmax(head(h).float(), -1)
    with torch.no_grad():
        lp0 = torch.log_softmax(head(h0).float(), -1)
    return torch.nn.functional.kl_div(lps, lp0, reduction="sum", log_target=True)


def batch_loss(model, batch, dev, weight, anchor=0.0):
    inner, head = inner_and_head(model)
    L = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), L), 0, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):                         # right padding: positions start at 0 for every row
        ids[i, :len(b["ids"])] = torch.tensor(b["ids"])
        att[i, :len(b["ids"])] = 1
    h = inner(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
    ce, kl, n_ce, n_kl = 0.0, 0.0, 0, 0
    hs, ts = [], []
    for i, b in enumerate(batch):
        if b.get("ce", True):
            p0, m = b["p0"], b["m"]
            hs.append(h[i, p0 - 1:p0 - 1 + m])
            ts.append(torch.tensor(b["ids"][p0:p0 + m], device=dev))
    if hs:
        hs, ts = torch.cat(hs), torch.cat(ts)
        for c in range(0, hs.shape[0], CHUNK):
            ce = ce + checkpoint(_ce_chunk, head, hs[c:c + CHUNK], ts[c:c + CHUNK], use_reentrant=False)
        n_ce = hs.shape[0]
    soft = [(i, b) for i, b in enumerate(batch) if b.get("soft") is not None]
    if soft and weight > 0:
        hs = torch.cat([h[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in soft])
        tix = torch.cat([b["soft"][0] for _, b in soft]).to(dev).long()
        tlp = torch.cat([b["soft"][1] for _, b in soft]).to(dev).float()
        for c in range(0, hs.shape[0], CHUNK):
            kl = kl + checkpoint(_kl_chunk, head, hs[c:c + CHUNK], tix[c:c + CHUNK], tlp[c:c + CHUNK], use_reentrant=False)
        n_kl = hs.shape[0]
    loss = (ce / max(1, n_ce) if n_ce else 0.0) + (weight * kl / max(1, n_kl) if n_kl else 0.0)
    anc = [(i, b) for i, b in enumerate(batch) if b.get("anchor")]
    if anchor > 0 and anc:
        with torch.no_grad(), model.disable_adapter():
            h0 = inner(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        hs = torch.cat([h[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in anc])
        h0s = torch.cat([h0[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in anc])
        ak = 0.0
        for c in range(0, hs.shape[0], ANCHOR_CHUNK):
            ak = ak + checkpoint(_anchor_chunk, head, hs[c:c + ANCHOR_CHUNK], h0s[c:c + ANCHOR_CHUNK], use_reentrant=False)
        loss = loss + anchor * ak / hs.shape[0]
    return loss, n_ce, n_kl


def run(task, run_dir, out_dir, mode="mix", think=True, epochs=1, lr=3e-4, seed=0, weight=0.5, rank=16,
        batch_size=12, token_budget=7000, soft_path=None, data_file=None, probe=0, limit=0, layers=None,
        exclude_ids=None, anchor=0.0, anchor_sources=None, targets_file=None, auto=None):
    from peft import LoraConfig, get_peft_model
    spec = task.spec
    t0 = time.time()
    data_file = data_file or os.path.join(spec.path("data"), spec["train_file"])
    rows = read_jsonl(data_file)
    n_excluded = 0
    if exclude_ids:
        n0 = len(rows)
        rows = [r for r in rows if r["id"] not in exclude_ids]
        n_excluded = n0 - len(rows)
    if limit:
        rows = rows[:limit]
    tok = load_tok(spec["student"])
    eot = end_text(tok)
    soft = torch.load(soft_path) if (soft_path and mode != "gold") else {}
    over = {t["id"]: t["target"] for t in read_jsonl(targets_file)} if targets_file else {}
    srcs = set(anchor_sources or [])
    ex, aligned, replaced = [], 0, 0
    for r in rows:
        p = tok(task.prompt(tok, r, think), add_special_tokens=False).input_ids
        tgt = over.get(r["id"]) if think else None
        replaced += tgt is not None
        a = tok((tgt or task.target(r, think)) + eot, add_special_tokens=False).input_ids
        e = {"ids": p + a, "p0": len(p), "m": len(a), "ce": mode != "soft",
             "anchor": anchor > 0 and (not srcs or r.get("source") in srcs)}
        s = soft.get(r["id"])
        if s is not None and s["ids"] == a:
            e["soft"] = (s["topk_idx"], s["topk_logp"])
            aligned += 1
        elif mode == "soft":
            continue                                      # soft mode trains only on rows with teacher labels
        ex.append(e)
    order = sorted(range(len(ex)), key=lambda i: len(ex[i]["ids"]))
    batches, i = [], 0
    while i < len(order):
        bs = batch_size
        while bs > 1 and len(ex[order[min(i + bs, len(order)) - 1]]["ids"]) * bs > token_budget:
            bs -= 1
        batches.append(order[i:i + bs])
        i += bs
    dev = "cuda"
    model = load_student(spec["student"])
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=lora_targets(layers), bias="none",
                     task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    pm.train()
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = len(batches) * epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    rng = random.Random(seed)
    log, step, tokens = [], 0, 0
    from .liveedit import LiveEdits
    live = LiveEdits(run_dir, pm)                         # weight edits from runs/RUN/live_edits.jsonl between steps
    from .autoedit import AutoEdit
    auto = AutoEdit(task, tok, rows, think, live, **auto) if auto else None    # --auto-edit N: closed loop
    torch.cuda.reset_peak_memory_stats()
    print(f"{len(ex)} examples ({aligned} with teacher labels, {replaced} with replaced targets, "
          f"{sum(e['anchor'] for e in ex)} anchored at {anchor}), {len(batches)} batches, {total} steps, mode {mode}, "
          f"think {think}", flush=True)
    with Timer() as t:
        for ep in range(epochs):
            bo = list(range(len(batches)))
            rng.shuffle(bo)
            for b in bo:
                batch = [ex[i] for i in batches[b]]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, n_ce, n_kl = batch_loss(pm, batch, dev, weight if mode != "gold" else 0.0, anchor)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                live.poll(step)
                auto and auto.maybe(step)
                tokens += sum(len(e["ids"]) for e in batch)
                if step % 20 == 0 or step == total - 1:
                    log.append((step, round(float(loss), 4)))
                    print(f"step {step}/{total} loss {float(loss):.4f} {time.time() - t0:.0f} s", flush=True)
                step += 1
                if probe and step >= probe:
                    break
            if probe and step >= probe:
                break
    meta = dict(stage="train", time=now(), mode=mode, think=think, base=spec["student"], teacher=spec.get("teacher"),
                data_file=os.path.basename(data_file), data_hash=file_hash(data_file), examples=len(ex),
                with_teacher_labels=aligned, batches=len(batches), steps=step, epochs=epochs, lr=lr, seed=seed,
                excluded_ids=n_excluded, exclude_dev=bool(exclude_ids),
                lora_modules=len(lora_targets(layers)) if layers else None,
                kl_weight=weight if mode != "gold" else 0.0, rank=rank, alpha=2 * rank, train_seconds=round(t.s, 1),
                tokens=tokens, tokens_per_s=round(tokens / max(t.s, 1e-9)),
                trainable_params=sum(p.numel() for p in params), first_loss=log[0][1] if log else None,
                final_loss=log[-1][1] if log else None, loss_log=log, peak_mib=peak_mib(), anchor=anchor,
                anchor_sources=sorted(srcs), anchored=sum(e["anchor"] for e in ex),
                targets_file=os.path.basename(targets_file) if targets_file else None, replaced_targets=replaced)
    meta["live_edits"] = live.summary()
    meta["auto_edits"] = auto.summary() if auto else None
    if probe:
        meta["probe"] = True
        meta["est_epoch_s"] = round(sum(len(e["ids"]) for e in ex) / max(1, meta["tokens_per_s"]))
        print({k: v for k, v in meta.items() if k != "loss_log"})
        return meta
    pm.save_pretrained(out_dir)
    live.save(out_dir)
    write_json(os.path.join(run_dir, "train.json"), meta)
    log_job(run_dir, "train", time.time() - t0, steps=step)
    return meta
