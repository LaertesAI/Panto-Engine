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

from .gpu import Timer, log_job, peak_mib, vram_gb
from .io import file_hash, now, read_jsonl, write_json
from .models import cuda_dtype, end_text, inner_and_head, load_student, load_tok

CHUNK = 192
ANCHOR_CHUNK = 48       # the anchor holds two full-vocabulary log softmax tensors per chunk: 48 x 151936 x 4 B = 29 MB each
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _chunks_for_vram():
    """Scale CE/KL and anchor chunk sizes for larger GPUs (Colab T4 16 GB, L4 24 GB, A100 40+ GB) while keeping 6 GB safe."""
    gb = vram_gb()
    if gb >= 22.0:
        return 512, 128
    if gb >= 14.0:
        return 384, 96
    return CHUNK, ANCHOR_CHUNK


def _ce_chunk(head, h, t):
    return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")


def _kl_chunk(head, h, tix, tlp, temp=1.0):
    logits = head(h).float()
    if temp != 1.0:
        lps = torch.log_softmax(logits / temp, -1)
        pt = torch.softmax(tlp / temp, -1)
        return (temp * temp) * (pt * (torch.log(pt + 1e-12) - lps.gather(-1, tix))).sum()
    lps = torch.log_softmax(logits, -1)
    pt = torch.softmax(tlp, -1)                          # teacher top k, scaled to sum 1
    return (pt * (torch.log(pt + 1e-12) - lps.gather(-1, tix))).sum()


def _anchor_chunk(head, h, h0):
    lps = torch.log_softmax(head(h).float(), -1)
    with torch.no_grad():
        lp0 = torch.log_softmax(head(h0).float(), -1)
    return torch.nn.functional.kl_div(lps, lp0, reduction="sum", log_target=True)


def batch_loss(model, batch, dev, weight, anchor=0.0, distill_temp=1.0):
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
    chunk_sz, anchor_chunk_sz = _chunks_for_vram()
    if hs:
        hs, ts = torch.cat(hs), torch.cat(ts)
        for c in range(0, hs.shape[0], chunk_sz):
            ce = ce + checkpoint(_ce_chunk, head, hs[c:c + chunk_sz], ts[c:c + chunk_sz], use_reentrant=False)
        n_ce = hs.shape[0]
    soft = [(i, b) for i, b in enumerate(batch) if b.get("soft") is not None]
    if soft and weight > 0:
        hs = torch.cat([h[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in soft])
        tix = torch.cat([b["soft"][0] for _, b in soft]).to(dev).long()
        tlp = torch.cat([b["soft"][1] for _, b in soft]).to(dev).float()
        for c in range(0, hs.shape[0], chunk_sz):
            kl = kl + checkpoint(_kl_chunk, head, hs[c:c + chunk_sz], tix[c:c + chunk_sz], tlp[c:c + chunk_sz], distill_temp, use_reentrant=False)
        n_kl = hs.shape[0]
    loss = (ce / max(1, n_ce) if n_ce else 0.0) + (weight * kl / max(1, n_kl) if n_kl else 0.0)
    anc = [(i, b) for i, b in enumerate(batch) if b.get("anchor")]
    if anchor > 0 and anc:
        with torch.no_grad(), model.disable_adapter():
            h0 = inner(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        hs = torch.cat([h[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in anc])
        h0s = torch.cat([h0[i, b["p0"] - 1:b["p0"] - 1 + b["m"]] for i, b in anc])
        ak = 0.0
        for c in range(0, hs.shape[0], anchor_chunk_sz):
            ak = ak + checkpoint(_anchor_chunk, head, hs[c:c + anchor_chunk_sz], h0s[c:c + anchor_chunk_sz], use_reentrant=False)
        loss = loss + anchor * ak / hs.shape[0]
    return loss, n_ce, n_kl


def run(task, run_dir, out_dir, mode="mix", think=True, epochs=1, lr=3e-4, seed=0, weight=0.5, rank=16,
        batch_size=12, token_budget=7000, soft_path=None, data_file=None, probe=0, limit=0, anchor=0.0,
        anchor_sources=None, targets_file=None, checkpoint_every=0, resume=False,
        vocab_prune=0, unfreeze_embeddings=False, distill_temp=1.0):
    from peft import LoraConfig, get_peft_model
    spec = task.spec
    t0 = time.time()
    data_file = data_file or os.path.join(spec.path("data"), spec["train_file"])
    student_id = spec["student"]
    if vocab_prune and vocab_prune > 0:
        from .distill import prune_vocab
        pruned_dir = os.path.join(spec.path("cache"), f"pruned_v{vocab_prune}")
        pruned_soft = os.path.join(pruned_dir, "teacher_soft_pruned.pt") if (soft_path and os.path.exists(soft_path)) else None
        if not os.path.isfile(os.path.join(pruned_dir, "vocab_map.json")):
            prune_vocab(student_id, [data_file], pruned_dir, target_vocab=vocab_prune, soft_in=soft_path, soft_out=pruned_soft)
        student_id = pruned_dir
        if pruned_soft and os.path.isfile(pruned_soft):
            soft_path = pruned_soft
        unfreeze_embeddings = True
    rows = read_jsonl(data_file)
    if limit:
        rows = rows[:limit]
    tok = load_tok(student_id)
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
    model = load_student(student_id)
    model.config.use_cache = False
    # Disable gradient checkpointing automatically on >=14 GB GPUs (L4/T4/A100) for ~30-40% faster steps unless forced.
    use_gc = os.environ.get("PANTO_GRAD_CKPT", "auto").lower()
    if use_gc == "1" or (use_gc == "auto" and vram_gb() < 14.0):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=LORA_TARGETS, bias="none",
                     task_type="CAUSAL_LM", modules_to_save=(["embed_tokens", "lm_head"] if unfreeze_embeddings else None))
    pm = get_peft_model(model, cfg)
    pm.train()
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = len(batches) * epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    amp_dtype = cuda_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    rng = random.Random(seed)
    log, step, tokens, skip_steps = [], 0, 0, 0
    if resume and os.path.isfile(ckpt_path):
        from peft import PeftModel
        ck = torch.load(ckpt_path, map_location=dev)
        pm = PeftModel.from_pretrained(model, out_dir, is_trainable=True)
        pm.train()
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        skip_steps = int(ck.get("step", 0))
        tokens = int(ck.get("tokens", 0))
        log = list(ck.get("log", []))
        print(f"Resumed from {ckpt_path} at step {skip_steps}/{total}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    print(f"{len(ex)} examples ({aligned} with teacher labels, {replaced} with replaced targets, "
          f"{sum(e['anchor'] for e in ex)} anchored at {anchor}), {len(batches)} batches, {total} steps, mode {mode}, "
          f"think {think}, dtype {amp_dtype}", flush=True)
    with Timer() as t:
        for ep in range(epochs):
            bo = list(range(len(batches)))
            rng.shuffle(bo)
            for b in bo:
                if step < skip_steps:
                    step += 1
                    continue
                batch = [ex[i] for i in batches[b]]
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss, n_ce, n_kl = batch_loss(pm, batch, dev, weight if mode != "gold" else 0.0, anchor, distill_temp=distill_temp)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                tokens += sum(len(e["ids"]) for e in batch)
                if step % 20 == 0 or step == total - 1:
                    log.append((step, round(float(loss), 4)))
                    print(f"step {step}/{total} loss {float(loss):.4f} {time.time() - t0:.0f} s", flush=True)
                step += 1
                if checkpoint_every and not probe and step % checkpoint_every == 0 and step < total:
                    os.makedirs(out_dir, exist_ok=True)
                    pm.save_pretrained(out_dir)
                    tmp = ckpt_path + ".tmp"
                    torch.save({"step": step, "tokens": tokens, "log": log,
                                "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp)
                    os.replace(tmp, ckpt_path)
                    print(f"checkpoint saved at step {step}/{total} -> {out_dir}", flush=True)
                if probe and step >= probe:
                    break
            if probe and step >= probe:
                break
    meta = dict(stage="train", time=now(), mode=mode, think=think, base=spec["student"], teacher=spec.get("teacher"),
                data_file=os.path.basename(data_file), data_hash=file_hash(data_file), examples=len(ex),
                with_teacher_labels=aligned, batches=len(batches), steps=step, epochs=epochs, lr=lr, seed=seed,
                kl_weight=weight if mode != "gold" else 0.0, rank=rank, alpha=2 * rank, train_seconds=round(t.s, 1),
                tokens=tokens, tokens_per_s=round(tokens / max(t.s, 1e-9)),
                trainable_params=sum(p.numel() for p in params), first_loss=log[0][1] if log else None,
                final_loss=log[-1][1] if log else None, loss_log=log, peak_mib=peak_mib(), anchor=anchor,
                anchor_sources=sorted(srcs), anchored=sum(e["anchor"] for e in ex),
                targets_file=os.path.basename(targets_file) if targets_file else None, replaced_targets=replaced)
    if probe:
        meta["probe"] = True
        meta["est_epoch_s"] = round(sum(len(e["ids"]) for e in ex) / max(1, meta["tokens_per_s"]))
        print({k: v for k, v in meta.items() if k != "loss_log"})
        return meta
    pm.save_pretrained(out_dir)
    if os.path.isfile(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass
    write_json(os.path.join(run_dir, "train.json"), meta)
    log_job(run_dir, "train", time.time() - t0, steps=step)
    return meta
