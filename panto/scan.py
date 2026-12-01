"""Stage 7: scan. Reads the weights of the student (adapter merged) and changes nothing.

Per linear matrix: SNR by the Marchenko-Pastur bound on the singular values and the effective rank.
One backward pass on N dev rows: gradient norm per block, and for every MLP matrix the gradient with respect to the
top singular values (u_i^T G v_i, exact for the weight gradient G). Super weight candidates: the largest scalar in
the column of a down_proj whose input channel is an outlier on the dev rows. Writes scan.json, scan_protect.json
and scan_report.md into the run folder.
"""
import math
import os
import time

import numpy as np
import torch

from .io import now, read_jsonl, write_json
from .models import end_text, load_student, load_tok

MLP = ("gate_proj", "up_proj", "down_proj")
TOPK = 16
OUTLIER_RATIO = 20.0


# ---------------- spectrum ----------------
def mp_median(beta):
    """Median of the Marchenko-Pastur law for the aspect ratio beta = m/n <= 1 and noise level 1."""
    a, b = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    x = np.linspace(max(a, 1e-9), b, 40001)
    f = np.sqrt(np.clip((b - x) * (x - a), 0, None)) / (2 * np.pi * beta * x)
    c = np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(x))
    return float(np.interp(0.5, c / c[-1], x[1:]))


def effective_rank(s):
    """exp of the entropy of the normalized singular values. k equal values give k, one value gives 1."""
    s = s.double()
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def spectrum_stats(s, shape):
    """s: singular values (descending) of a matrix of this shape. The noise level comes from the median singular
    value (Gavish and Donoho), the bound is tau = sigma (sqrt m + sqrt n). Singular values above tau are signal.
    snr is the energy above tau divided by the energy below it."""
    m, n = sorted(shape)
    s = s.double()
    sigma = float(s.median()) / math.sqrt(n * mp_median(m / n))
    tau = sigma * (math.sqrt(m) + math.sqrt(n))
    sig = s[s > tau]
    e_sig = float((sig ** 2).sum())
    e_noise = float((s[s <= tau] ** 2).sum())
    return dict(sigma=sigma, tau=tau, n_signal=int(sig.numel()), snr=e_sig / max(e_noise, 1e-30),
                eff_rank=effective_rank(s), eff_rank_ratio=effective_rank(s) / m, top_sv=float(s[0]))


def super_weight_candidates(W, act_max, ratio=OUTLIER_RATIO, per_layer=3):
    """W: down_proj weight (hidden x intermediate). act_max: largest |input| per intermediate channel on the dev rows.
    A channel is an outlier when act_max > ratio * median(act_max). In each outlier column the largest |weight|
    is the candidate. Returns up to per_layer dicts, largest activation first."""
    med = float(act_max.median())
    out = []
    if med <= 0:
        return out
    vals, idx = act_max.float().topk(min(per_layer, act_max.numel()))
    for v, c in zip(vals.tolist(), idx.tolist()):
        if v > ratio * med:
            r = int(W[:, c].abs().argmax())
            out.append(dict(row=r, col=c, weight=float(W[r, c]), act_max=v, act_ratio=v / med))
    return out


def _linears(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".layers." in n]


def _layer(name):
    return int(name.split(".layers.")[1].split(".")[0])


def _is_mlp(name):
    return name.split(".")[-1] in MLP


# ---------------- scan ----------------
def _examples(task, tok, rows, think):
    eot = end_text(tok)
    ex = []
    for r in rows:
        p = tok(task.prompt(tok, r, think), add_special_tokens=False).input_ids
        a = tok(task.target(r, think) + eot, add_special_tokens=False).input_ids
        ex.append({"ids": p + a, "p0": len(p), "m": len(a), "ce": True})
    ex.sort(key=lambda e: len(e["ids"]))
    return ex


def run(task, run_dir, adapter, samples=100, think=True, batch_size=4, dev=None):
    from .dev import dev_path
    from .gpu import log_job, peak_mib
    from .train import batch_loss
    spec = task.spec
    t0 = time.time()
    path = dev_path(spec)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run panto data TASK --split dev first")
    rows = read_jsonl(path)[:samples]
    tok = load_tok(spec["student"])
    model = load_student(spec["student"], adapter, dev=dev)
    dev = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(True)
    lins = _linears(model)
    state = {"mask": None}
    act = {}

    def hook(name):
        def f(_, inp):
            x = inp[0].detach()
            sel = x[state["mask"]] if state["mask"] is not None else x.reshape(-1, x.shape[-1])
            a = sel.abs().amax(0).float()
            act[name] = a if name not in act else torch.maximum(act[name], a)
        return f
    hooks = [m.register_forward_pre_hook(hook(n)) for n, m in lins if n.endswith("down_proj")]
    ex = _examples(task, tok, rows, think)
    batches = [ex[i:i + batch_size] for i in range(0, len(ex), batch_size)]
    loss_sum = 0.0
    for b in batches:
        L = max(len(e["ids"]) for e in b)
        mask = torch.zeros((len(b), L), dtype=torch.bool)
        for i, e in enumerate(b):
            mask[i, :len(e["ids"])] = True
        state["mask"] = mask.to(dev)
        loss, _, _ = batch_loss(model, b, dev, 0.0)
        (loss / len(batches)).backward()
        loss_sum += float(loss.detach()) / len(batches)
    for h in hooks:
        h.remove()

    blocks = {}
    for n, m in lins:
        if m.weight.grad is not None:
            blocks[_layer(n)] = blocks.get(_layer(n), 0.0) + float(m.weight.grad.float().pow(2).sum())
    mats, sw = {}, []
    for n, m in lins:
        W = m.weight.detach().float()
        g = m.weight.grad
        if _is_mlp(n) and g is not None:
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            G = g.float()
            k = min(TOPK, S.numel())
            gs = ((U[:, :k].T @ G) * Vh[:k]).sum(1)
            extra = dict(grad_sv=[round(float(x), 8) for x in gs], grad_sv_score=float(gs.abs().sum()),
                         grad_fro=float(G.norm()))
        else:
            S = torch.linalg.svdvals(W)
            extra = dict(grad_fro=float(g.float().norm()) if g is not None else None)
        mats[n] = dict(shape=list(W.shape), **spectrum_stats(S, W.shape), **extra)
        if n.endswith("down_proj") and n in act:
            for c in super_weight_candidates(W, act[n]):
                sw.append(dict(matrix=n, layer=_layer(n), **c))
    grad_rank = sorted((n for n in mats if _is_mlp(n) and "grad_sv_score" in mats[n]),
                       key=lambda n: -mats[n]["grad_sv_score"])
    snr_rank = sorted(mats, key=lambda n: -mats[n]["snr"])
    scan = dict(stage="scan", time=now(), run=os.path.basename(run_dir), adapter=adapter, think=think,
                samples=len(rows), dev_file=os.path.basename(path), dev_loss=round(loss_sum, 4), device=str(dev),
                outlier_ratio=OUTLIER_RATIO, matrices=mats,
                blocks=[dict(layer=i, grad_norm=math.sqrt(v)) for i, v in sorted(blocks.items())],
                super_weights=sw, ranking=dict(gradient=grad_rank, snr=snr_rank), seconds=round(time.time() - t0, 1),
                peak_mib=peak_mib())
    protect = protect_list(sw)
    write_json(os.path.join(run_dir, "scan.json"), scan)
    write_json(os.path.join(run_dir, "scan_protect.json"), protect)
    with open(os.path.join(run_dir, "scan_report.md"), "w", encoding="utf-8") as f:
        f.write(report(scan, protect))
    log_job(run_dir, "scan", time.time() - t0, samples=len(rows))
    print(f"scan: {len(mats)} matrices, {len(sw)} super weight candidates, top gradient matrix {grad_rank[0] if grad_rank else '-'}")
    return scan


def protect_list(super_weights):
    """Embedding and output layer as whole matrices, super weights as coordinates. A matrix holding one of the
    coordinates is not edited at all (a truncated SVD would change that scalar)."""
    return dict(matrices=["model.embed_tokens", "lm_head"],
                coordinates=[dict(matrix=s["matrix"], row=s["row"], col=s["col"], weight=s["weight"]) for s in super_weights],
                note="coordinates are never edited; a matrix with a coordinate is skipped by panto edit")


def protected_matrices(protect):
    return set(protect.get("matrices", [])) | {c["matrix"] for c in protect.get("coordinates", [])}


def report(scan, protect, top=12):
    m = scan["matrices"]
    g = scan["ranking"]["gradient"][:top]
    snr = scan["ranking"]["snr"]
    q = max(1, len(snr) // 4)
    L = [f"# Scan of run {scan['run']}", "",
         f"{scan['samples']} dev rows, {len(m)} linear matrices, dev loss {scan['dev_loss']}, {scan['seconds']} s.", "",
         f"## Top {top} MLP matrices by gradient score", "",
         "| Matrix | gradient score | grad norm | SNR | signal values | effective rank |", "|---|---|---|---|---|---|"]
    for n in g:
        x = m[n]
        L.append(f"| {n} | {x['grad_sv_score']:.4g} | {x['grad_fro']:.4g} | {x['snr']:.3g} | {x['n_signal']} | {x['eff_rank']:.1f} |")
    L += ["", f"## SNR ranking (top {q} of {len(snr)} matrices, the targets of the spectrum plan)", "",
          "| Matrix | SNR | signal values | tau | effective rank |", "|---|---|---|---|---|"]
    for n in snr[:q]:
        x = m[n]
        L.append(f"| {n} | {x['snr']:.3g} | {x['n_signal']} | {x['tau']:.4g} | {x['eff_rank']:.1f} |")
    L += ["", "Lowest SNR:", ""] + [f"- {n}: {m[n]['snr']:.3g}" for n in snr[-5:]]
    L += ["", "## Gradient norm per block", "", "| Layer | norm |", "|---|---|"]
    L += [f"| {b['layer']} | {b['grad_norm']:.4g} |" for b in scan["blocks"]]
    L += ["", "## Protect list", "", f"Whole matrices: {', '.join(protect['matrices'])}.", ""]
    if protect["coordinates"]:
        L += ["| Matrix | row | col | weight |", "|---|---|---|---|"]
        L += [f"| {c['matrix']} | {c['row']} | {c['col']} | {c['weight']:.4g} |" for c in protect["coordinates"]]
    else:
        L.append("No super weight candidate: no down_proj input channel exceeds "
                 f"{scan['outlier_ratio']:g} times the median on the dev rows.")
    return "\n".join(L) + "\n"
