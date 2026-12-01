"""Rank pruning: shrinks every LoRA module of a saved adapter to the directions it really uses.

The weight map (panto.weightmap) shows that many modules of an r=16 adapter carry 90 % of their change in a few
directions (k90). prune_adapter reads a saved PEFT adapter folder and, per module:
  1. computes the exact SVD of delta = scale * B @ A from two thin QR factorizations (weightmap.lowrank_svd)
  2. keeps the smallest k whose singular values carry `energy` of sum(sv^2) (at least min_rank, choose_rank)
  3. writes A' = diag(sqrt(S_k / scale')) V_k^T  [k, in]  and  B' = U_k diag(sqrt(S_k / scale'))  [out, k]
     so that scale' * B' @ A' is the rank-k truncation of delta (Eckart-Young: the best rank-k approximation;
     relative Frobenius error = sqrt(dropped sv^2 / total sv^2))
The scale of every module stays what it was (alpha' = scale * k, or scale * sqrt(k) with use_rslora), so training can
continue on the pruned adapter with the same step sizes. Per-module ranks and alphas go to rank_pattern and
alpha_pattern of adapter_config.json under the full module path, which peft reads when it loads the folder.

With a weight map summary (weightmap_summary.json of the run) the hotspot modules and the modules that overlap the
guard adapter are pruned only down to protect_energy (default 0.99): they carry most of the change or what must
not be lost. Smaller adapters load faster (swap.py: 6.43 GB/s over PCIe) and take less memory per resident adapter.

Not handled (copied unchanged, with their original rank): embedding LoRA (lora_embedding_A/B), DoRA magnitude
vectors (a DoRA adapter is refused, its magnitude depends on the direction of the full delta), and any non-LoRA
tensor such as modules_to_save.
"""
import json
import math
import os
import shutil

PREFIX = "base_model.model."


# ---------------- pure helpers (no torch) ----------------
def choose_rank(sv, energy=0.9, min_rank=1, max_rank=None):
    """Smallest k whose largest singular values carry `energy` of sum(sv^2), clamped to [min_rank, max_rank].
    sv in any order. energy >= 1 keeps every direction with nonzero energy. Returns k (0 only for an empty sv)."""
    s2 = sorted((float(x) ** 2 for x in sv), reverse=True)
    n = len(s2)
    if n == 0:
        return 0
    hi = n if max_rank is None else max(1, min(n, int(max_rank)))
    lo = max(1, min(int(min_rank), hi))
    tot = sum(s2)
    if tot <= 0:
        return lo
    if energy >= 1.0:
        k = n - next((i for i, x in enumerate(reversed(s2)) if x > 0), n)   # all nonzero directions
    else:
        k, cum = n, 0.0
        for i, x in enumerate(s2):
            cum += x
            if cum >= energy * tot * (1 - 1e-12):
                k = i + 1
                break
    return max(lo, min(hi, k))


def dropped_fraction(sv, k):
    """Share of sum(sv^2) outside the top k singular values; sqrt of it is the relative Frobenius error."""
    s2 = sorted((float(x) ** 2 for x in sv), reverse=True)
    tot = sum(s2)
    return sum(s2[k:]) / tot if tot > 0 else 0.0


def module_scale(alpha, r, rslora=False):
    return alpha / math.sqrt(r) if rslora else alpha / r


def pattern_value(pattern, name, default):
    """Value of the first key (in dict order, as peft does) of a rank_pattern / alpha_pattern that matches module
    path `name` (exact path, or a suffix after a dot); default when none matches."""
    import re
    for key in pattern or {}:
        if name == key or re.match(rf"(.*\.)?({key})$", name):
            return pattern[key]
    return default


def weightmap_key(path):
    """'model.layers.12.mlp.down_proj' -> 'L12.down_proj' (the key of weightmap.jsonl)."""
    parts = path.split(".")
    for a, b in zip(parts, parts[1:]):
        if a == "layers" and b.isdigit():
            return f"L{b}.{parts[-1]}"
    return path


def protected_keys(summary):
    """Weight map keys of hotspot and guard-overlap modules of a weightmap_summary dict."""
    if not summary:
        return set()
    return {h["module"] for h in summary.get("hotspots", [])} | set(summary.get("guard_overlap", {}))


# ---------------- adapter pruning (torch) ----------------
def _pairs(sd):
    """{module path in the model: {"A": key, "B": key}} for the linear LoRA tensors of a PEFT state dict."""
    out = {}
    for key in sd:
        for tag in ("A", "B"):
            mark = f".lora_{tag}."
            if mark in key:
                base = key.split(mark)[0]
                path = base[len(PREFIX):] if base.startswith(PREFIX) else base
                out.setdefault(path, {})[tag] = key
    return {p: ab for p, ab in out.items() if "A" in ab and "B" in ab}


def prune_adapter(adapter_dir, out_dir, energy=0.9, min_rank=1, weightmap_summary=None, protect_energy=0.99,
                  max_rank=None):
    """Writes a pruned copy of the PEFT adapter in adapter_dir to out_dir and returns a summary dict.
    weightmap_summary: dict or path of weightmap_summary.json; its hotspot and guard-overlap modules keep
    max(energy, protect_energy) of their energy."""
    import torch
    from safetensors.torch import load_file, save_file
    from .weightmap import lowrank_svd

    if isinstance(weightmap_summary, str):
        with open(weightmap_summary, encoding="utf-8") as f:
            weightmap_summary = json.load(f)
    protect = protected_keys(weightmap_summary)
    src = os.path.join(adapter_dir, "adapter_model.safetensors")
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not pruned: the magnitude vector depends on the full delta")
    sd = load_file(src)
    rslora = bool(cfg.get("use_rslora", False))
    r0, a0 = cfg.get("r", 8), cfg.get("lora_alpha", 8)
    rank_pat, alpha_pat = dict(cfg.get("rank_pattern") or {}), dict(cfg.get("alpha_pattern") or {})

    new_sd = dict(sd)
    mods, new_rank, new_alpha = {}, {}, {}
    bytes_before = bytes_after = 0
    for path, ab in sorted(_pairs(sd).items()):
        A, B = sd[ab["A"]], sd[ab["B"]]
        r = A.shape[0]
        alpha = pattern_value(alpha_pat, path, a0)
        scale = module_scale(alpha, r, rslora)
        U, S, V = lowrank_svd(B, A, scale)
        wk = weightmap_key(path)
        e = max(energy, protect_energy) if wk in protect else energy
        k = choose_rank(S.tolist(), e, min_rank, max_rank)
        alpha_k = scale * (math.sqrt(k) if rslora else k)          # same scale as before
        root = (S[:k] / scale).clamp(min=0).sqrt()
        A2 = (root.unsqueeze(1) * V[:, :k].T).to(A.dtype).contiguous()
        B2 = (U[:, :k] * root.unsqueeze(0)).to(B.dtype).contiguous()
        new_sd[ab["A"]], new_sd[ab["B"]] = A2, B2
        # measured error of what is stored (includes the dtype cast), against the original delta
        d0 = scale * (B.float() @ A.float())
        d1 = scale * (B2.float() @ A2.float())
        n0 = float(d0.norm())
        err = float((d0 - d1).norm()) / n0 if n0 > 0 else 0.0
        b0 = A.numel() * A.element_size() + B.numel() * B.element_size()
        b1 = A2.numel() * A2.element_size() + B2.numel() * B2.element_size()
        bytes_before += b0
        bytes_after += b1
        new_rank[path], new_alpha[path] = k, alpha_k
        mods[path] = dict(key=wk, old_rank=r, new_rank=k, energy=e, protected=wk in protect,
                          rel_error=round(err, 6), bound=round(math.sqrt(dropped_fraction(S.tolist(), k)), 6),
                          bytes_before=b0, bytes_after=b1)
    if not mods:
        raise ValueError(f"no LoRA A/B pairs in {src}")

    os.makedirs(out_dir, exist_ok=True)
    save_file(new_sd, os.path.join(out_dir, "adapter_model.safetensors"), metadata={"format": "pt"})
    # peft takes the first matching key: the full paths of the pruned modules go before older (suffix) patterns,
    # which stay for modules that were not pruned (embeddings)
    cfg["rank_pattern"] = {**new_rank, **{k: v for k, v in rank_pat.items() if k not in new_rank}}
    cfg["alpha_pattern"] = {**new_alpha, **{k: v for k, v in alpha_pat.items() if k not in new_alpha}}
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    if os.path.abspath(adapter_dir) != os.path.abspath(out_dir):
        for name in os.listdir(adapter_dir):        # tokenizer files, README and the like
            p = os.path.join(adapter_dir, name)
            if os.path.isfile(p) and name not in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copy2(p, os.path.join(out_dir, name))

    ranks = [m["new_rank"] for m in mods.values()]
    errs = [m["rel_error"] for m in mods.values()]
    file_before = os.path.getsize(src)
    file_after = os.path.getsize(os.path.join(out_dir, "adapter_model.safetensors"))
    return dict(adapter=adapter_dir, out=out_dir, energy=energy, min_rank=min_rank, protect_energy=protect_energy,
                protected=len([m for m in mods.values() if m["protected"]]), modules=len(mods),
                old_rank=max(m["old_rank"] for m in mods.values()),
                mean_rank=round(sum(ranks) / len(ranks), 3), max_error=max(errs),
                mean_error=round(sum(errs) / len(errs), 6),
                lora_bytes_before=bytes_before, lora_bytes_after=bytes_after,
                file_bytes_before=file_before, file_bytes_after=file_after,
                saved_share=round(1 - file_after / file_before, 4) if file_before else 0.0,
                per_module=mods)
