"""Weight map: measures every LoRA matrix during a run, so later analysis can name the exact layer, module, direction
and step where the student changed.

During training (panto train --map-every N, or PANTO_MAP_EVERY=N; sleep and goal runs read the same variable):
  after every backward pass   the squared gradient norm of each LoRA module is added up on the GPU (no sync)
  every N steps (and at the end) one line goes to <run>/weightmap.jsonl with, per module (key "L<layer>.<module>"):
    norm      ||scale * B A||_F, the size of the change the adapter makes to the base weight
    sv        the top singular values of scale * B A (exact, from two thin QR factorizations and an r x r SVD)
    erank     effective rank exp(entropy of sv^2 / sum sv^2), 1 = one direction, r = all directions equal
    top1      share of sv^2 in the first direction
    k90       directions needed for 90 % of sv^2
    grad      root of the summed squared gradient norm of A and B since the last snapshot
    cos       |cos| between the first left singular vector now and at the last snapshot (direction stability)
    guard     share of ||delta||^2 inside the top-k left singular subspace of a guard adapter (optional,
              --map-guard DIR): high values mean the run overwrites what the guard learned
The cost per snapshot is one r x r SVD per module; nothing is kept on the GPU between snapshots except the gradient
sums and one vector per module.

panto weightmap TASK --run ID reads the file and writes weightmap_report.md and weightmap_summary.json: hotspots,
share of change per layer and per module type, the step where each layer learned half of its change, the plateau
step, modules that collapsed to one direction, modules whose direction kept turning, guard overlaps, and the
settings this suggests (--layers, spectral_surgery keep_energy, orthogonal_project candidates).
"""
import json
import math
import os

GUARD_K = 4
TOP_SV = 8


# ---------------- pure statistics (no torch, unit tested on the CPU) ----------------
def spectrum_stats(sv):
    """sv: singular values, any order. Returns erank, top1, k90."""
    s2 = sorted((float(x) ** 2 for x in sv), reverse=True)
    tot = sum(s2)
    if tot <= 0:
        return dict(erank=0.0, top1=0.0, k90=0)
    p = [x / tot for x in s2 if x > 0]
    ent = -sum(x * math.log(x) for x in p)
    cum, k90 = 0.0, len(s2)
    for i, x in enumerate(s2):
        cum += x / tot
        if cum >= 0.9 - 1e-12:
            k90 = i + 1
            break
    return dict(erank=round(math.exp(ent), 3), top1=round(s2[0] / tot, 4), k90=k90)


def split_key(key):
    """'L12.down_proj' -> (12, 'down_proj'); keys outside the layers -> (None, key)."""
    if key.startswith("L") and "." in key:
        a, b = key[1:].split(".", 1)
        if a.isdigit():
            return int(a), b
    return None, key


def read_map(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze(snaps, hot=10, layer_cover=0.8, collapse_top1=0.8, unstable_cos=0.5, guard_hot=0.3):
    """snaps: rows of weightmap.jsonl in step order. Returns a summary dict (see module docstring)."""
    if not snaps:
        raise ValueError("weightmap is empty")
    snaps = sorted(snaps, key=lambda s: s["step"])
    last = snaps[-1]["modules"]
    norms = {k: v["norm"] for k, v in last.items()}
    e_tot = sum(n * n for n in norms.values()) or 1e-12
    share = {k: n * n / e_tot for k, n in norms.items()}

    by_layer, by_type = {}, {}
    for k, s in share.items():
        layer, typ = split_key(k)
        by_layer[layer] = by_layer.get(layer, 0.0) + s
        by_type[typ] = by_type.get(typ, 0.0) + s

    # smallest set of layers that carries layer_cover of the change -> --layers suggestion
    cover, acc = [], 0.0
    for layer, s in sorted(((l, s) for l, s in by_layer.items() if l is not None), key=lambda x: -x[1]):
        cover.append(layer)
        acc += s
        if acc >= layer_cover:
            break

    # step where each layer reached half of its final squared change
    final_layer_e = {l: s * e_tot for l, s in by_layer.items()}
    half_step = {}
    for snap in snaps:
        le = {}
        for k, v in snap["modules"].items():
            layer, _ = split_key(k)
            le[layer] = le.get(layer, 0.0) + v["norm"] ** 2
        for layer, e in le.items():
            if layer not in half_step and final_layer_e.get(layer, 0) > 0 and e >= 0.5 * final_layer_e[layer]:
                half_step[layer] = snap["step"]

    # plateau: first step after which the total norm grows less than 2 % until the end
    tot_norm = [(s["step"], math.sqrt(sum(v["norm"] ** 2 for v in s["modules"].values()))) for s in snaps]
    end = tot_norm[-1][1]
    plateau = None
    for step, n in tot_norm:
        if end > 0 and n >= 0.98 * end:
            plateau = step
            break

    late = snaps[len(snaps) // 2:]
    unstable = {}
    for k in last:
        cs = [s["modules"][k]["cos"] for s in late if k in s["modules"] and s["modules"][k].get("cos") is not None]
        if cs and sum(cs) / len(cs) < unstable_cos:
            unstable[k] = round(sum(cs) / len(cs), 3)

    collapsed = {k: v["top1"] for k, v in last.items() if v.get("top1", 0) >= collapse_top1}
    guard = {k: v["guard"] for k, v in last.items() if v.get("guard") is not None and v["guard"] >= guard_hot}
    k90 = sorted(v["k90"] for v in last.values() if v.get("k90"))
    rank = max((len(v.get("sv", [])) for v in last.values()), default=0)
    grads = {k: v.get("grad", 0.0) for k, v in last.items()}

    hotspots = [dict(module=k, share=round(share[k], 4), norm=round(norms[k], 4), erank=last[k].get("erank"),
                     top1=last[k].get("top1"), grad=round(grads[k], 5))
                for k in sorted(share, key=lambda k: -share[k])[:hot]]
    med_k90 = k90[len(k90) // 2] if k90 else None
    return dict(
        snapshots=len(snaps), first_step=snaps[0]["step"], last_step=snaps[-1]["step"], modules=len(last),
        total_norm=round(end, 4), hotspots=hotspots,
        layer_share={str(l): round(s, 4) for l, s in sorted(by_layer.items(), key=lambda x: (x[0] is None, x[0]))},
        type_share={t: round(s, 4) for t, s in sorted(by_type.items(), key=lambda x: -x[1])},
        half_step={str(l): s for l, s in sorted(half_step.items(), key=lambda x: (x[0] is None, x[0]))},
        plateau_step=plateau, collapsed=collapsed, unstable=unstable, guard_overlap=guard,
        median_k90=med_k90,
        suggest=dict(
            layers=",".join(str(l) for l in sorted(cover)),
            layers_cover=round(acc, 4),
            keep_energy=0.9,
            keep_rank=med_k90,
            rank=rank,
            orthogonal_project=sorted(guard),
            stop_at_step=plateau,
        ),
    )


def report_md(summary):
    s = summary
    out = [f"# Weight map: {s['modules']} LoRA modules, steps {s['first_step']} to {s['last_step']}",
           "", f"Snapshots: {s['snapshots']}. Total change ||delta||_F: {s['total_norm']}.", "",
           "## Hotspots (share of the squared change)", "",
           "| Module | Share | Norm | Eff. rank | Top-1 | Grad |", "|---|---|---|---|---|---|"]
    for h in s["hotspots"]:
        out.append(f"| {h['module']} | {100 * h['share']:.1f} % | {h['norm']} | {h['erank']} | {h['top1']} | {h['grad']} |")
    out += ["", "## Share per layer", "", "| Layer | Share | Half of change at step |", "|---|---|---|"]
    for l, v in s["layer_share"].items():
        out.append(f"| {l} | {100 * v:.1f} % | {s['half_step'].get(l, '-')} |")
    out += ["", "## Share per module type", "", "| Type | Share |", "|---|---|"]
    out += [f"| {t} | {100 * v:.1f} % |" for t, v in s["type_share"].items()]
    out += ["", "## Findings", "",
            f"- Plateau: the total change reaches 98 % of its end value at step {s['plateau_step']}.",
            f"- Collapsed to one direction (top-1 share >= 0.8): {len(s['collapsed'])} modules"
            + (f" ({', '.join(sorted(s['collapsed'])[:8])})" if s["collapsed"] else "") + ".",
            f"- Direction kept turning in the second half (mean |cos| < 0.5): {len(s['unstable'])} modules"
            + (f" ({', '.join(sorted(s['unstable'])[:8])})" if s["unstable"] else "") + ".",
            f"- Overlap with the guard adapter >= 0.3: {len(s['guard_overlap'])} modules.",
            f"- Median directions for 90 % of the energy: {s['median_k90']}.",
            "", "## Suggested settings", "",
            f"- `--layers {s['suggest']['layers']}` carries {100 * s['suggest']['layers_cover']:.1f} % of the change.",
            f"- `spectral_surgery(keep_energy={s['suggest']['keep_energy']})`, about {s['suggest']['keep_rank']} directions per module.",
            f"- `orthogonal_project` on: {', '.join(s['suggest']['orthogonal_project']) or 'none'}.",
            f"- Training past step {s['suggest']['stop_at_step']} adds less than 2 % to the change.", ""]
    return "\n".join(out)


def run_analysis(run_dir):
    path = os.path.join(run_dir, "weightmap.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: train with --map-every N (or PANTO_MAP_EVERY=N) first")
    s = analyze(read_map(path))
    with open(os.path.join(run_dir, "weightmap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(run_dir, "weightmap_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md(s))
    return s


# ---------------- live mapping during training (torch) ----------------
def _layer_of(name):
    parts = name.split(".")
    for a, b in zip(parts, parts[1:]):
        if a == "layers" and b.isdigit():
            return int(b)
    return None


def lora_modules(model, adapter="default"):
    """{key: (A weight [r, in], B weight [out, r], scale)} for every PEFT LoRA layer of the model."""
    out = {}
    for name, m in model.named_modules():
        la, lb = getattr(m, "lora_A", None), getattr(m, "lora_B", None)
        if la is None or lb is None or adapter not in la:
            continue
        layer = _layer_of(name)
        key = f"L{layer}.{name.split('.')[-1]}" if layer is not None else name
        sc = getattr(m, "scaling", {})
        out[key] = (la[adapter].weight, lb[adapter].weight, float(sc.get(adapter, 1.0)) if isinstance(sc, dict) else 1.0)
    return out


def lowrank_svd(B, A, scale=1.0):
    """Exact SVD of scale * B @ A: U [out, r], S [r], V [in, r]."""
    import torch
    qb, rb = torch.linalg.qr(B.detach().float(), mode="reduced")
    qa, ra = torch.linalg.qr(A.detach().float().T, mode="reduced")
    u, s, vh = torch.linalg.svd(scale * (rb @ ra.T), full_matrices=False)
    return qb @ u, s, qa @ vh.T


def guard_bases(guard_dir, k=GUARD_K, device="cpu"):
    """Top-k left singular vectors of every module of a saved PEFT adapter folder, keyed like lora_modules."""
    import torch
    from safetensors.torch import load_file
    sd = load_file(os.path.join(guard_dir, "adapter_model.safetensors"), device=str(device))
    with open(os.path.join(guard_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    scale = cfg.get("lora_alpha", 1) / max(1, cfg.get("r", 1))
    pairs = {}
    for name, t in sd.items():
        if ".lora_A." in name or ".lora_B." in name:
            base = name.split(".lora_")[0]
            pairs.setdefault(base, {})["A" if ".lora_A." in name else "B"] = t
    out = {}
    for base, ab in pairs.items():
        if "A" in ab and "B" in ab:
            layer = _layer_of(base)
            key = f"L{layer}.{base.split('.')[-1]}" if layer is not None else base
            U, _, _ = lowrank_svd(ab["B"], ab["A"], scale)
            out[key] = U[:, :k].contiguous()
    return out


class WeightMapper:
    def __init__(self, model, run_dir, every=50, guard_dir=None, adapter="default", top_sv=TOP_SV, guard=None):
        """guard: {key: Ug} bases to use in place of loading guard_dir (shared with a GuardProjector)."""
        import torch
        self.mods = lora_modules(model, adapter)
        if not self.mods:
            raise ValueError("no LoRA modules found: weight map needs a PEFT model")
        self.model = model
        self.every, self.top_sv = max(1, int(every)), top_sv
        self.path = os.path.join(run_dir, "weightmap.jsonl")
        os.makedirs(run_dir, exist_ok=True)
        dev = next(iter(self.mods.values()))[0].device
        self.gsum = {k: torch.zeros((), device=dev) for k in self.mods}
        self.src_gsum = {}
        self.prev_u = {}
        if guard is not None:
            self.guard = {k: v.to(dev) for k, v in guard.items()}
        else:
            self.guard = guard_bases(guard_dir, device=dev) if guard_dir else {}
        self.last_step = None

    def after_backward(self, sources=None):
        """Adds the squared gradient norm of A and B per module. Call after backward, before zero_grad.
        sources: optional {source_name: share_in_batch} to attribute gradient energy by data source."""
        import torch
        for k, (A, B, _) in self.mods.items():
            g2 = None
            for p in (A, B):
                if p.grad is not None:
                    v = p.grad.detach().float().pow(2).sum()
                    g2 = v if g2 is None else (g2 + v)
            if g2 is not None:
                self.gsum[k] += g2
                if sources:
                    for src, w in sources.items():
                        if w > 0:
                            d = self.src_gsum.setdefault(src, {})
                            if k not in d:
                                d[k] = torch.zeros((), device=g2.device)
                            d[k] += g2 * float(w)

    def due(self, step):
        return step % self.every == 0

    def snapshot(self, step, loss=None):
        import torch
        rows = {}
        with torch.no_grad():
            for k, (A, B, sc) in self.mods.items():
                U, S, _ = lowrank_svd(B, A, sc)
                sv = [round(float(x), 6) for x in S[: self.top_sv]]
                st = spectrum_stats(S.tolist())
                u1 = U[:, 0]
                cos = None
                if k in self.prev_u and float(S[0]) > 0:
                    cos = round(abs(float(u1 @ self.prev_u[k])), 4)
                self.prev_u[k] = u1.clone()
                row = dict(norm=round(float(S.pow(2).sum().sqrt()), 6), sv=sv, grad=round(float(self.gsum[k].sqrt()), 6),
                           cos=cos, **st)
                g = self.guard.get(k)
                if g is not None and g.shape[0] == U.shape[0]:
                    tot = float(S.pow(2).sum())
                    proj = (g.T.to(U.dtype) @ U) * S.unsqueeze(0)          # ||Ug^T U S||^2 = energy inside the guard
                    row["guard"] = round(float(proj.pow(2).sum()) / tot, 4) if tot > 0 else 0.0
                rows[k] = row
                self.gsum[k].zero_()
        src_totals = {}
        for src, d in self.src_gsum.items():
            src_totals[src] = round(float(sum(v.item() for v in d.values())) ** 0.5, 6)
            for v in d.values():
                v.zero_()
        if hasattr(loss, "detach"):
            loss = loss.detach()
        line = dict(step=int(step), loss=None if loss is None else round(float(loss), 5), modules=rows)
        if src_totals:
            line["source_grad"] = src_totals
        from .looped import loop_gate_stats
        lg = loop_gate_stats(self.model)
        if lg:
            line["loop_gates"] = lg
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        self.last_step = step
        return line
