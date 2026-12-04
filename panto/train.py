"""Stage 4: LoRA on the student.

Modes: gold  cross entropy on the target text
       soft  KL divergence to the teacher's top-k log probabilities at every target token
       mix   gold + weight * soft (default weight 0.5); rows without soft labels count with gold alone
anchor A (any mode): + A * KL(base || student) at the target tokens, the base being the same model with the adapter
       switched off (one extra forward pass without gradients, no second model in memory). It keeps the student near
       the untrained model where the target does not force a change. r9-q3 lost 8 to 33 points against untrained
       Qwen3-0.6B on official BFCL (28.11.2026). anchor_sources limits the anchor to rows of these sources.
targets: a jsonl of {"id", "target"} that replaces task.target for those rows (panto selfgen writes it).
layers: LoRA only on these decoder layers (0 = bottom), the others stay frozen.
unfreeze K: LoRA on every layer, but only the top K layers learn at first; K more layers below join after every
       1/ceil(n_layers / K) of the steps (gradual unfreezing, Howard and Ruder 2018). A frozen LoRA B stays at zero,
       so a frozen layer equals the base.
decision_weight W: cross entropy of the tokens on the "- tool:" line counts W times (the call or none decision).
ckpt_dir: save LoRA, optimizer, scheduler and step to ckpt_dir/ckpt.pt every ckpt_every_s seconds and on a pause
       signal (panto.pause), then exit with code 75. A later run with the same rows and settings continues there.
rows: a list of rows in place of a data file (panto sleep). A row may carry "_target" (its own target text), "_ce"
       (false: no cross entropy, the row trains through the anchor alone, a dream) and "_anchor" (true or false).
The output layer runs in chunks of 192 positions, so the memory stays bounded on a 6 GB card.
guard_project DIR (or PANTO_GUARD_PROJECT, with PANTO_GUARD_K / PANTO_GUARD_STRENGTH): every step keeps the LoRA change
       out of the top guard_k output directions of the adapter in DIR (panto.guardproj), so a sleep cycle does not
       overwrite what the released champion learned. With --map-guard DIR as well, the weight map reuses the same bases.
"""
import math
import os
import random
import time

import torch
from torch.utils.checkpoint import checkpoint

from . import pause
from .gpu import Timer, log_job, peak_mib, vram_gb
from .io import file_hash, now, read_jsonl, write_json
from .models import cuda_dtype, end_text, inner_and_head, load_student, load_tok

CHUNK = 192
ANCHOR_CHUNK = int(os.environ.get("PANTO_ANCHOR_CHUNK", "48"))  # 48 x 151936 x 4 B = 29 MB each; lower via PANTO_ANCHOR_CHUNK=24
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


class PinnedOffloadAdamW:
    """Paper 92: keeps AdamW optimizer states in pinned CPU RAM for LoRA parameters (~0.22% step overhead on PCIe 3.0 x8)."""

    def __init__(self, gpu_params, lr=3e-4, weight_decay=0.0):
        gp = list(gpu_params)
        groups = gp if gp and isinstance(gp[0], dict) else [{"params": gp}]   # param groups (stability_lr) or tensors
        pin = torch.cuda.is_available()
        self.gpu_params, self.cpu_params, cpu_groups = [], [], []
        for g in groups:
            cps = []
            for p in g["params"]:
                cp = p.detach().to("cpu", dtype=torch.float32)
                if pin:
                    cp = cp.pin_memory()
                cp.requires_grad_(True)
                self.gpu_params.append(p)
                self.cpu_params.append(cp)
                cps.append(cp)
            cpu_groups.append({**g, "params": cps})
        self.opt = torch.optim.AdamW(cpu_groups, lr=lr, weight_decay=weight_decay)
        self.param_groups = self.opt.param_groups

    def zero_grad(self, set_to_none=True):
        for p in self.gpu_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        for gp, cp in zip(self.gpu_params, self.cpu_params):
            if gp.grad is not None:
                cp.grad = gp.grad.detach().to("cpu", dtype=torch.float32)
            else:
                cp.grad = None
        self.opt.step()
        for gp, cp in zip(self.gpu_params, self.cpu_params):
            if gp.requires_grad:
                gp.copy_(cp.to(dtype=gp.dtype), non_blocking=True)

    def state_dict(self):
        return self.opt.state_dict()

    def load_state_dict(self, sd):
        self.opt.load_state_dict(sd)


def _ce_chunk(head, h, t, w=None):
    if w is None:
        return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")
    return (torch.nn.functional.cross_entropy(head(h).float(), t, reduction="none") * w).sum()


def decision_weights(tok, target, n, weight):
    """Per target token weights: weight on tokens that overlap the "- tool:" line, 1 elsewhere. n = token count."""
    w = [1.0] * n
    i = target.find("- tool:")
    if weight == 1.0 or i < 0:
        return w
    j = target.find("\n", i)
    j = len(target) if j < 0 else j
    offs = tok(target, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for k, (a, b) in enumerate(offs[:n]):
        if b > i and a < j:
            w[k] = weight
    return w


def layer_of(name):
    """Decoder layer index of a parameter name such as ...layers.17.self_attn..., None outside the layers."""
    parts = name.split(".")
    for a, b in zip(parts, parts[1:]):
        if a == "layers" and b.isdigit():
            return int(b)
    return None


def set_trainable_layers(pm, active):
    """LoRA parameters learn only in the layers of active; returns the count of trainable LoRA tensors."""
    n = 0
    for name, p in pm.named_parameters():
        if "lora_" in name:
            p.requires_grad = layer_of(name) in active
            n += p.requires_grad
    return n


def unfreeze_stage(step, total, n_layers, k):
    """Active layers at a step: the top k at first, k more after every 1/stages of the steps."""
    stages = -(-n_layers // k)
    s = min(stages - 1, step * stages // max(1, total))
    return set(range(max(0, n_layers - k * (s + 1)), n_layers))


def _chunks_for_vram():
    """Scale CE/KL and anchor chunk sizes for larger GPUs (Colab T4 16 GB, L4 24 GB, A100 40+ GB) while keeping 6 GB safe."""
    gb = vram_gb()
    if gb >= 22.0:
        return 512, 128
    if gb >= 14.0:
        return 384, 96
    return CHUNK, ANCHOR_CHUNK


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
    hs, ts, ws = [], [], []
    weighted = any("w" in b for b in batch if b.get("ce", True))
    for i, b in enumerate(batch):
        if b.get("ce", True):
            p0, m = b["p0"], b["m"]
            hs.append(h[i, p0 - 1:p0 - 1 + m])
            ts.append(torch.tensor(b["ids"][p0:p0 + m], device=dev))
            if weighted:
                ws.append(torch.tensor(b.get("w", [1.0] * m), device=dev))
    chunk_sz, anchor_chunk_sz = _chunks_for_vram()
    if hs:
        hs, ts = torch.cat(hs), torch.cat(ts)
        ws = torch.cat(ws) if weighted else None
        for c in range(0, hs.shape[0], chunk_sz):
            wc = ws[c:c + chunk_sz] if weighted else None
            ce = ce + checkpoint(_ce_chunk, head, hs[c:c + chunk_sz], ts[c:c + chunk_sz], wc, use_reentrant=False)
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


def _save_ckpt(path, pm, opt, sched, step, tokens, log, seconds, sig):
    from peft import get_peft_model_state_dict
    tmp = path + ".tmp"
    torch.save(dict(lora=get_peft_model_state_dict(pm), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                    tokens=tokens, log=log, seconds=seconds, sig=sig, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), tmp)
    os.replace(tmp, path)


def run(task, run_dir, out_dir, mode="mix", think=True, epochs=1, lr=3e-4, seed=0, weight=0.5, rank=16,
        batch_size=12, token_budget=7000, soft_path=None, data_file=None, probe=0, limit=0, anchor=0.0,
        anchor_sources=None, targets_file=None, rows=None, layers=None, unfreeze=0, decision_weight=1.0,
        ckpt_dir=None, ckpt_every_s=900, modules=None, exclude_ids=None, auto=None,
        offload_opt=None, map_every=None, map_guard=None, early_stop=False,
        stability_lr=False, guard_project=None, guard_k=None, guard_strength=None, guard_side=None,
        guard_act=None, loop_band=None, loop_steps=2, loop_lora_rank=0,
        checkpoint_every=0, resume=False, vocab_prune=0, unfreeze_embeddings=False, distill_temp=1.0):
    """layers: decoder layer indices that get LoRA (all if None). modules: {layer: [module names]} for LoRA on
    exactly those modules (edit plans laser and spectrum); layers and modules exclude each other."""
    if layers and modules:
        raise ValueError("pass layers or modules, not both")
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
    rows_given = None if rows is None else f"{len(rows)} rows passed in"
    rows = read_jsonl(data_file) if rows is None else rows
    n_excluded = 0
    if exclude_ids:
        n0 = len(rows)
        rows = [r for r in rows if r["id"] not in exclude_ids]
        n_excluded = n0 - len(rows)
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
        tgt = (r.get("_target") or over.get(r["id"])) if think else None
        replaced += tgt is not None
        a = tok((tgt or task.target(r, think)) + eot, add_special_tokens=False).input_ids
        anc = r["_anchor"] if "_anchor" in r else (not srcs or r.get("source") in srcs)
        e = {"ids": p + a, "p0": len(p), "m": len(a), "ce": mode != "soft" and r.get("_ce", True),
             "anchor": anchor > 0 and bool(anc),
             "source": "dream" if r.get("_ce") is False else (r.get("source") or "real")}
        if mode != "soft" and not e["ce"] and not e["anchor"]:
            continue                                      # a dream without anchor carries no loss
        if decision_weight != 1.0 and e["ce"]:
            e["w"] = decision_weights(tok, (tgt or task.target(r, think)) + eot, len(a), decision_weight)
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
    n_layers = model.config.num_hidden_layers
    save_mods = ["embed_tokens", "lm_head"] if unfreeze_embeddings else None
    if modules:
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=lora_targets(modules),
                         bias="none", task_type="CAUSAL_LM", modules_to_save=save_mods)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=LORA_TARGETS, bias="none",
                         task_type="CAUSAL_LM", layers_to_transform=sorted(layers) if layers else None,
                         layers_pattern="layers" if layers else None, modules_to_save=save_mods)
    pm = get_peft_model(model, cfg)
    pm.train()
    loop_band_mod = None
    if loop_band:
        from .looped import wrap_model_band
        a_l, b_l = (int(x) for x in str(loop_band).split("-"))
        loop_band_mod = wrap_model_band(pm, a_l, b_l, max_loops=int(loop_steps), loop_lora_rank=int(loop_lora_rank)).to(dev)
        print(f"looped band: layers {a_l}-{b_l}, max_loops={loop_steps}, loop_lora_rank={loop_lora_rank}", flush=True)
    params = [p for p in pm.parameters() if p.requires_grad]   # every LoRA tensor + loop gates/LoRAs
    if offload_opt is None:
        offload_opt = os.environ.get("PANTO_OFFLOAD_OPT", "0") == "1"
    if offload_opt and "PANTO_ANCHOR_CHUNK" not in os.environ:
        global ANCHOR_CHUNK
        ANCHOR_CHUNK = min(ANCHOR_CHUNK, 24)
    early_stop = bool(early_stop) or os.environ.get("PANTO_EARLY_STOP", "0") == "1"
    stability_lr = bool(stability_lr) or os.environ.get("PANTO_STABILITY_LR", "0") == "1"
    if map_every is None:
        map_every = int(os.environ.get("PANTO_MAP_EVERY", "0") or 0)
    if (early_stop or stability_lr) and not (map_every and map_every > 0):
        map_every = 25
        print("early stop / stability LR need the weight map: map_every set to 25", flush=True)
    map_guard = map_guard or os.environ.get("PANTO_MAP_GUARD") or None
    mapper = stopper = stab = None
    if map_every and map_every > 0:
        from .weightmap import WeightMapper
        mapper = WeightMapper(pm, run_dir, every=map_every, guard_dir=map_guard)
        print(f"weight map: {len(mapper.mods)} LoRA modules every {map_every} steps -> {mapper.path}", flush=True)
    opt_params = params
    if early_stop or stability_lr:
        from .adaptive import PlateauStopper, StabilityLR
        if early_stop:
            stopper = PlateauStopper()
        if stability_lr:
            stab = StabilityLR()
            opt_params = StabilityLR.param_groups(mapper.mods, params)   # one group per module: true per-module LR
    opt = (PinnedOffloadAdamW(opt_params, lr=lr, weight_decay=0.0) if offload_opt
           else torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.0))
    total = len(batches) * epochs
    if total == 0:
        raise ValueError(f"no trainable batches (mode={mode}, rows={len(rows)}, aligned={aligned}, ex={len(ex)})")
    stage = None
    if unfreeze:
        stage = unfreeze_stage(0, total, n_layers, unfreeze)
        set_trainable_layers(pm, stage)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    amp_dtype = cuda_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    rng = random.Random(seed)
    log, step, tokens, prior_s = [], 0, 0, 0.0
    ck = os.path.join(ckpt_dir, "ckpt.pt") if ckpt_dir else None
    sig = [len(ex), len(batches), total, lr, seed, rank, anchor, decision_weight, unfreeze]
    if stability_lr:
        sig.append("stability_lr")                        # other optimizer layout (param group per module)
    if ck and os.path.exists(ck):
        from peft import set_peft_model_state_dict
        c = torch.load(ck, weights_only=False)
        if c["sig"] != sig:
            raise SystemExit(f"{ck} belongs to other rows or settings ({c['sig']} against {sig}); delete it to restart")
        set_peft_model_state_dict(pm, c["lora"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        step, tokens, log, prior_s = c["step"], c["tokens"], c["log"], c["seconds"]
        torch.set_rng_state(c["torch_rng"])
        if c["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(c["cuda_rng"])
        print(f"resumed at step {step}/{total} from {ck}", flush=True)
    elif resume and os.path.isfile(ckpt_path):
        from peft import PeftModel
        c = torch.load(ckpt_path, map_location=dev)
        pm = PeftModel.from_pretrained(model, out_dir, is_trainable=True)
        pm.train()
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        step = int(c.get("step", 0))
        tokens = int(c.get("tokens", 0))
        log = list(c.get("log", []))
        print(f"Resumed from {ckpt_path} at step {step}/{total}", flush=True)
    early_stopped_at = None
    guard_project = guard_project or os.environ.get("PANTO_GUARD_PROJECT") or None
    guard_act = guard_act or os.environ.get("PANTO_GUARD_ACT") or None
    guard_k = int(guard_k if guard_k is not None else os.environ.get("PANTO_GUARD_K", "4") or 4)
    guard_strength = float(guard_strength if guard_strength is not None
                           else os.environ.get("PANTO_GUARD_STRENGTH", "1.0") or 1.0)
    guard_side = guard_side or os.environ.get("PANTO_GUARD_SIDE") or ("right" if guard_act and not guard_project else "left")
    gproj = None
    if (guard_project or guard_act) and guard_strength > 0:
        from .guardproj import GuardProjector, load_activation_bases, same_dir
        act_bases = load_activation_bases(guard_act, device="cpu") if guard_act else None
        gproj = GuardProjector(pm, guard_dir=guard_project, right_bases=act_bases, k=guard_k,
                               strength=guard_strength, project_weights=True, opt=opt, side=guard_side)
        if mapper and guard_project and same_dir(map_guard, guard_project):
            mapper.guard = gproj.bases
        src_lbl = guard_act or guard_project
        print(f"guard projection ({guard_side}): {len(gproj.mods)} LoRA modules, k={guard_k}, strength={guard_strength} "
              f"from {src_lbl} ({len(gproj.skipped)} skipped)", flush=True)
    done, k, last_save = step, 0, time.time()
    seg_start = last_save
    from .liveedit import LiveEdits
    live = LiveEdits(run_dir, pm)                         # weight edits from runs/RUN/live_edits.jsonl between steps
    from .autoedit import AutoEdit
    auto = AutoEdit(task, tok, rows, think, live, **auto) if auto else None    # --auto-edit N: closed loop
    torch.cuda.reset_peak_memory_stats()
    print(f"{len(ex)} examples ({aligned} with teacher labels, {replaced} with replaced targets, "
          f"{sum(e['anchor'] for e in ex)} anchored at {anchor}), {len(batches)} batches, {total} steps, mode {mode}, "
          f"think {think}, dtype {amp_dtype}", flush=True)
    with Timer() as t:
        for ep in range(epochs):
            bo = list(range(len(batches)))
            rng.shuffle(bo)
            for b in bo:
                if k < done:                              # batches finished before a pause
                    k += 1
                    continue
                k += 1
                if unfreeze:
                    st = unfreeze_stage(step, total, n_layers, unfreeze)
                    if st != stage:
                        stage = st
                        print(f"step {step}: LoRA learns in layers {min(st)} to {max(st)}", flush=True)
                        set_trainable_layers(pm, st)
                batch = [ex[i] for i in batches[b]]
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss, n_ce, n_kl = batch_loss(pm, batch, dev, weight if mode != "gold" else 0.0, anchor, distill_temp=distill_temp)
                scaler.scale(loss).backward()
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                if mapper:
                    sc = {}
                    for e in batch:
                        s = e.get("source", "real")
                        sc[s] = sc.get(s, 0) + 1
                    n_b = max(1, len(batch))
                    mapper.after_backward({k: v / n_b for k, v in sc.items()})
                if gproj:
                    gproj.apply()                         # gradients live on the (GPU) LoRA params in both paths
                torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0)
                if stab:
                    with stab.scaled_lr(opt):
                        scaler.step(opt) if scaler.is_enabled() else opt.step()
                else:
                    scaler.step(opt) if scaler.is_enabled() else opt.step()
                if scaler.is_enabled():
                    scaler.update()
                if gproj:
                    gproj.after_step(opt)                 # Adam rescales per entry; also fixes the CPU master copies
                sched.step()
                opt.zero_grad(set_to_none=True)
                live.poll(step)
                auto and auto.maybe(step)
                tokens += sum(len(e["ids"]) for e in batch)
                if step % 20 == 0 or step == total - 1:
                    lv = float(loss.detach())
                    log.append((step, round(lv, 4)))
                    print(f"step {step}/{total} loss {lv:.4f} {time.time() - t0:.0f} s", flush=True)
                step += 1
                if mapper and mapper.due(step):
                    snap = mapper.snapshot(step, loss)
                    if stab:
                        stab.update(snap)
                    if stopper and step < total and stopper.update(snap, total):
                        early_stopped_at = step
                        print(f"early stop at step {step}/{total}: {stopper.reason}", flush=True)
                        break
                if ck and step < total and (pause.requested() or time.time() - last_save > ckpt_every_s):
                    _save_ckpt(ck, pm, opt, sched, step, tokens, log, prior_s + time.time() - seg_start, sig)
                    last_save = time.time()
                    if pause.requested():
                        pause.exit_paused(f"train at step {step}/{total}, saved to {ck}")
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
            if (probe and step >= probe) or early_stopped_at is not None:
                break
    if mapper and mapper.last_step != step:
        mapper.snapshot(step, log[-1][1] if log else None)
    meta = dict(stage="train", time=now(), mode=mode, think=think, base=spec["student"], teacher=spec.get("teacher"),
                data_file=os.path.basename(data_file) if rows_given is None else rows_given,
                data_hash=file_hash(data_file) if rows_given is None else None, examples=len(ex),
                dreams=sum(1 for e in ex if not e["ce"]),
                with_teacher_labels=aligned, batches=len(batches), steps=step, epochs=epochs, lr=lr, seed=seed,
                excluded_ids=n_excluded, exclude_dev=bool(exclude_ids),
                lora_modules=len(lora_targets(modules)) if modules else None,
                kl_weight=weight if mode != "gold" else 0.0, rank=rank, alpha=2 * rank, train_seconds=round(prior_s + t.s, 1),
                tokens=tokens, tokens_per_s=round(tokens / max(prior_s + t.s, 1e-9)),
                trainable_params=sum(p.numel() for p in params), first_loss=log[0][1] if log else None,
                final_loss=log[-1][1] if log else None, loss_log=log, peak_mib=peak_mib(), anchor=anchor,
                anchor_sources=sorted(srcs), anchored=sum(e["anchor"] for e in ex),
                targets_file=os.path.basename(targets_file) if targets_file else None, replaced_targets=replaced,
                layers=sorted(layers) if layers else None, unfreeze=unfreeze, decision_weight=decision_weight,
                planned_steps=total, early_stop=early_stop, early_stopped_at=early_stopped_at,
                early_stop_reason=stopper.reason if stopper else None, stability_lr=stability_lr,
                stability_lr_last=stab.summary() if stab else None, map_every=map_every or 0)
    meta["live_edits"] = live.summary()
    meta["auto_edits"] = auto.summary() if auto else None
    if gproj:
        src_p = guard_act or guard_project
        meta["guard_project"] = dict(gproj.describe(), guard_dir=os.path.basename(os.path.normpath(src_p)) if src_p else None,
                                     overlap_max=round(max(gproj.overlap().values(), default=0.0), 6))
    if probe:
        meta["probe"] = True
        meta["est_epoch_s"] = round(sum(len(e["ids"]) for e in ex) / max(1, meta["tokens_per_s"]))
        print({k: v for k, v in meta.items() if k != "loss_log"})
        return meta
    pm.save_pretrained(out_dir)
    live.save(out_dir)
    if os.path.isfile(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass
    write_json(os.path.join(run_dir, "train.json"), meta)
    if ck and os.path.exists(ck):
        os.remove(ck)
    log_job(run_dir, "train", time.time() - t0, steps=step)
    return meta
