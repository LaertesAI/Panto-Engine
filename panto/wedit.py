"""Direct weight edits for stage 8 (panto edit --plan rome|memit|steer|arith). Each plan builds a few weight changes,
scores them at several scales on dev and keeps the best scale when it gains MIN_GAIN points of call_ok over the parent.

rome   rank 1 in one down_proj (Meng et al. 2022). Key k: the mean down_proj input at the decision point "- tool:" over
       the wrong_none fit rows. Value d: the change of the down_proj output there that makes the gold token win, found
       by Adam on d with its norm clamped. Delta = d (C^-1 k)^T / (k^T C^-1 k), C the second moment of down_proj
       inputs over every position of the fit rows (plus a ridge).
memit  the same over several down_proj layers and many keys (Meng et al. 2023): one value per wrong_none row,
       right_none and right_call rows enter as keys with value 0 (they keep their answer). Per layer, in order:
       Delta = R K^T (lam n C + K K^T)^-1 with R the value split evenly over the layers; keys are read again after
       each layer.
steer  mean residual at the decision point of the right_call rows minus the wrong_none rows, entering one layer,
       baked into the o_proj bias of that layer (config attention_bias true, q/k/v biases zero). The layer comes from
       --layers, else the best net flips on fit rows.
arith  task arithmetic: base weights plus a weighted sum of LoRA deltas of several runs, candidates given as
       "runA:1,runB:0.5;runA:0.5". No fit rows.
Fit rows come from attribute.fit_rows (training file without dev and test ids). dev only gates.
"""
import json
import os
import time

import torch

from . import attribute as at
from .models import inner_and_head

MIN_GAIN = 1.0
SCALES = {"rome": (0.25, 0.5, 1.0, 2.0), "memit": (0.25, 0.5, 1.0, 2.0), "steer": (0.5, 1.0, 2.0, 4.0)}


# ---------------- math ----------------
def ridge(C, lam):
    return C + lam * C.diagonal().mean().clamp(min=1e-12) * torch.eye(C.shape[0], dtype=C.dtype, device=C.device)


def rome_delta(k, d, C, lam=1e-2):
    """Rank-1 change of a matrix W [H, I] that maps key k [I] to W k + d and moves other keys little (C [I, I])."""
    k, d, C = k.double(), d.double(), C.double()
    u = torch.linalg.solve(ridge(C, lam), k)
    return (torch.outer(d, u) / (u @ k)).float()


def memit_delta(K, R, C, lam=1.0):
    """Least squares change of W [H, I]: K [n, I] keys, R [n, H] wanted output changes, C [I, I] second moment of
    keys that should not move. Delta = R^T K (lam n C + K^T K)^-1."""
    K, R, C = K.double(), R.double(), C.double()
    A = ridge(lam * K.shape[0] * C + K.T @ K, 1e-6)
    return torch.linalg.solve(A, K.T @ R).T.float()


# ---------------- applying deltas ----------------
def _lin(model, name):
    m = model.get_submodule(name)
    return getattr(m, "base_layer", m)


class Deltas:
    """Weight deltas {matrix name: [out, in]} and bias deltas {linear name: [out]} on a model, applied at a scale
    from float32 copies of the originals, so repeated scales do not pile up bf16 rounding."""

    def __init__(self, model, weights=None, biases=None):
        self.model = model
        self.weights, self.biases = dict(weights or {}), dict(biases or {})
        self.orig_w = {n: _lin(model, n).weight.data.clone() for n in self.weights}
        self.orig_b = {n: _lin(model, n).bias for n in self.biases}

    def apply(self, scale):
        real = {}
        for n, D in self.weights.items():
            lin = _lin(self.model, n)
            W0 = self.orig_w[n]
            lin.weight.data = (W0.float() + scale * D.to(W0.device)).to(W0.dtype)
            want = float((scale * D).norm())
            real[n] = round(float((lin.weight.data.float() - W0.float()).norm()) / want, 4) if want else 1.0
        for n, v in self.biases.items():
            lin = _lin(self.model, n)
            w = lin.weight
            old = self.orig_b[n]
            base = old.data.float() if old is not None else torch.zeros(w.shape[0], device=w.device)
            lin.bias = torch.nn.Parameter((base + scale * v.to(w.device).float()).to(w.dtype), requires_grad=False)
        return real

    def revert(self):
        for n in self.weights:
            _lin(self.model, n).weight.data = self.orig_w[n].clone()
        for n in self.biases:
            _lin(self.model, n).bias = self.orig_b[n]

    def save(self, path, **meta):
        torch.save(dict(weights={n: d.cpu() for n, d in self.weights.items()},
                        biases={n: v.cpu() for n, v in self.biases.items()}, **meta), path)


def ensure_o_bias(model):
    """Makes o_proj biases part of the saved model: config attention_bias true and zero biases on q, k, v and o_proj
    where none exists (Qwen3, Llama and Mistral build all four from attention_bias)."""
    inner, _ = inner_and_head(model)
    cfg = getattr(model, "config", None)
    if cfg is None or not hasattr(cfg, "attention_bias"):
        raise SystemExit("this model type has no attention_bias switch: a steering bias would be lost on saving")
    cfg.attention_bias = True
    for layer in inner.layers:
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(layer.self_attn, nm)
            lin = getattr(lin, "base_layer", lin)
            if lin.bias is None:
                lin.bias = torch.nn.Parameter(torch.zeros(lin.weight.shape[0], dtype=lin.weight.dtype,
                                                          device=lin.weight.device), requires_grad=False)


def gate(deltas, scales, score_fn, parent, fit_check=None, min_gain=MIN_GAIN):
    """Scores each scale on dev (score_fn(model) in points) and keeps the best when it beats parent by min_gain.
    Returns (tried, applied or None). The model holds the applied scale, or the parent weights."""
    tried, best = [], None
    for s in scales:
        real = deltas.apply(s)
        dv = score_fn(deltas.model)
        fc = fit_check(deltas.model) if fit_check else None
        deltas.revert()
        tried.append(dict(scale=s, call_ok_dev=dv, delta=round(dv - parent, 3), realized=real,
                          fit={k: fc[k] for k in ("flipped", "broken_call", "broken_none", "net")} if fc else None))
        print(f"  scale {s}: dev {dv:.2f} ({dv - parent:+.2f})" + (f", fit net {fc['net']}" if fc else ""), flush=True)
        if best is None or dv > best["call_ok_dev"]:
            best = tried[-1]
    if best is not None and best["call_ok_dev"] - parent >= min_gain - 1e-9:
        deltas.apply(best["scale"])
        return tried, best
    return tried, None


# ---------------- values ----------------
def _decision_logits_with(model, exs, dev, layer, d, batch_size, token_budget):
    """Yields (batch, logits) with d added to the down_proj output of layer at the decision point. d: [H] shared or
    [n, H] one per row of exs."""
    with at.probe(model, capture=False) as pr:
        for idx in at.batches(exs, batch_size, token_budget):
            pr.add_out = {layer: d[idx] if d.dim() == 2 else d}
            yield [exs[i] for i in idx], pr.forward([exs[i] for i in idx], dev), pr


def value(model, exs, dev, layer, per_row=False, steps=25, lr=0.1, clamp=1.0, wd=1e-3, batch_size=4,
          token_budget=6000):
    """The change d of the down_proj output of layer at the decision point that makes the gold token win (ROME's
    v* - W k*). Adam on d, loss = mean cross entropy of the gold token + wd |d|^2. |d| stays below clamp times the
    mean norm of the residual there (the vector d is added to); Adam steps are lr times that norm."""
    H = inner_and_head(model)[0].layers[layer].mlp.down_proj.weight.shape[0]
    d = torch.zeros((len(exs), H) if per_row else (H,), device=dev, requires_grad=True)
    opt, ref, out_ref, hist = None, [], [], []
    for step in range(steps):
        tot, n = 0.0, 0
        d.grad = None
        for b, lg, pr in _decision_logits_with(model, exs, dev, layer, d, batch_size, token_budget):
            gold = torch.tensor([e["gold"] for e in b], device=lg.device)
            loss = torch.nn.functional.cross_entropy(lg, gold, reduction="sum") / len(exs)
            g, = torch.autograd.grad(loss, [d])            # no .grad on other parameters (LoRA during training)
            d.grad = g if d.grad is None else d.grad + g
            tot += float(loss.detach()) * len(exs)
            n += len(b)
            if step == 0:
                ref.append(pr.res_norm[layer])
                out_ref.append(pr.out_norm[layer])
        if step == 0:
            ref, out_ref = sum(ref) / len(ref), sum(out_ref) / len(out_ref)
            opt = torch.optim.Adam([d], lr=lr * ref)
        d.grad = d.grad + torch.autograd.grad(wd * d.pow(2).sum(-1).mean() / ref ** 2, [d])[0]
        opt.step()
        with torch.no_grad():
            lim = clamp * ref
            nr = d.norm(dim=-1, keepdim=True) if per_row else d.norm()
            d.mul_(torch.clamp(lim / nr.clamp(min=1e-12), max=1.0))
        hist.append(round(tot / max(1, n), 4))
    return d.detach(), dict(ce=hist, res_norm=round(ref, 4), out_norm=round(out_ref, 4),
                            d_norm=round(float(d.detach().norm(dim=-1).mean()), 4))


# ---------------- plans ----------------
def default_layers(n_layers, k=1, attribution=None):
    """The layers with the largest positive attribution sum, else around 70 % of the depth."""
    if attribution and attribution.get("layers"):
        ls = sorted(attribution["layers"], key=lambda x: -x["ap_sum"])
        return sorted(x["layer"] for x in ls[:k])
    mid = int(round(0.7 * (n_layers - 1)))
    return list(range(max(0, mid - k + 1), mid + 1))


def _dp(layer):
    return f"model.layers.{layer}.mlp.down_proj"


def plan_rome(model, groups, dev, layer, cov, max_rows=64, lam=1e-2, batch_size=4, token_budget=6000, keys=None):
    wn = groups["wrong_none"][:max_rows]
    K = torch.stack([keys[e["id"]] for e in wn]).to(dev)
    d, vinfo = value(model, wn, dev, layer, per_row=False, batch_size=batch_size, token_budget=token_budget)
    D = rome_delta(K.mean(0), d, cov.to(dev), lam)
    return {_dp(layer): D}, dict(layer=layer, rows=len(wn), value=vinfo, delta_norm=round(float(D.norm()), 4))


def _keys_at(model, exs, dev, layer, batch_size, token_budget):
    c = at.collect(model, exs, dev, batch_size, token_budget, keys_layers=(layer,))
    return torch.stack(c["keys"][layer])


def plan_memit(model, groups, dev, layers, covs, max_rows=128, keep_rows=128, lam=1.0, batch_size=4,
               token_budget=6000):
    layers = sorted(layers)
    wn = groups["wrong_none"][:max_rows]
    keep = (groups["right_none"][:keep_rows // 2] + groups["right_call"][:keep_rows - keep_rows // 2])
    d, vinfo = value(model, wn, dev, layers[-1], per_row=True, steps=15, batch_size=batch_size,
                     token_budget=token_budget)
    out, applied = {}, []
    try:
        for j, l in enumerate(layers):
            Kw = _keys_at(model, wn, dev, l, batch_size, token_budget).to(dev)
            Kk = _keys_at(model, keep, dev, l, batch_size, token_budget).to(dev) if keep else Kw[:0]
            R = torch.cat([d / len(layers), torch.zeros(len(keep), d.shape[1], device=dev)])
            D = memit_delta(torch.cat([Kw, Kk]), R, covs[l].to(dev), lam)
            out[_dp(l)] = D
            ds = Deltas(model, {_dp(l): D})
            ds.apply(1.0)                                  # the next layer reads its keys with this change in place
            applied.append(ds)
    finally:
        for ds in reversed(applied):
            ds.revert()
    return out, dict(layers=layers, rows=len(wn), keep_rows=len(keep), value=vinfo,
                     delta_norms={n: round(float(D.norm()), 4) for n, D in out.items()})


def plan_steer(model, c, groups, dev, layers=None, batch_size=8, token_budget=12000):
    vecs = at.steer_vectors(c)
    cand = [l for l in (layers or sorted(vecs)) if l in vecs]
    if not cand:
        raise SystemExit("no steering vector: the fit rows need right_call and wrong_none rows")
    tried = []
    for l in cand:
        r = at.steer_net(model, groups, l, vecs[l], dev, batch_size, token_budget)
        tried.append(dict(layer=l, norm=round(float(vecs[l].norm()), 3),
                          **{k: r[k] for k in ("flipped", "broken_call", "broken_none", "net")}))
    best = max(tried, key=lambda x: x["net"])["layer"]
    name = f"model.layers.{best}.self_attn.o_proj"
    return {name: vecs[best]}, dict(layer=best, layers_tried=tried)


# ---------------- arith ----------------
def lora_deltas(adapter_dir):
    """{module name in the causal LM: (A, B, scaling)} of a peft LoRA folder."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8"))
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit(f"{adapter_dir}: rank_pattern or alpha_pattern is not supported")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scaling = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    out = {}
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0]
        name = name[len("base_model.model."):] if name.startswith("base_model.model.") else name
        out[name] = (A, sd[k.replace(".lora_A.", ".lora_B.")], scaling)
    if not out:
        raise SystemExit(f"{adapter_dir} holds no LoRA weights")
    return out


def parse_mix(text):
    """'a:1,b:0.5;a:0.5' -> [[('a', 1.0), ('b', 0.5)], [('a', 0.5)]]"""
    out = []
    for cand in text.split(";"):
        cand = cand.strip()
        if not cand:
            continue
        terms = []
        for t in cand.split(","):
            rid, _, c = t.strip().rpartition(":")
            if not rid:
                raise SystemExit(f"bad mix term {t!r}: use RUN:COEF")
            terms.append((rid, float(c)))
        out.append(terms)
    if not out:
        raise SystemExit("--mix is empty")
    return out


class Mixer:
    """Base model weights plus sum of coef * LoRA delta, from float32 sums over bf16 copies of the base."""

    def __init__(self, model, resolve):
        self.model, self.resolve = model, resolve
        self.cache, self.orig = {}, {}

    def _deltas(self, rid):
        if rid not in self.cache:
            self.cache[rid] = lora_deltas(self.resolve(rid))
        return self.cache[rid]

    def apply(self, terms):
        names = set()
        for rid, _ in terms:
            names |= set(self._deltas(rid))
        for n in names | set(self.orig):
            lin = _lin(self.model, n)
            if n not in self.orig:
                self.orig[n] = lin.weight.data.clone()
            W = self.orig[n].float()
            for rid, coef in terms:
                if n in self._deltas(rid):
                    A, B, s = self._deltas(rid)[n]
                    W = W + coef * s * (B.to(W.device).float() @ A.to(W.device).float())
            lin.weight.data = W.to(self.orig[n].dtype)

    def revert(self):
        for n, W0 in self.orig.items():
            _lin(self.model, n).weight.data = W0.clone()


def label(terms):
    return ",".join(f"{r}:{c:g}" for r, c in terms)


def run_arith(model, mix, resolve, score_fn, parent_terms, min_gain=MIN_GAIN):
    mx = Mixer(model, resolve)
    mx.apply(parent_terms)
    parent = score_fn(model)
    print(f"  parent {label(parent_terms)}: dev {parent:.2f}", flush=True)
    tried, best = [], None
    for terms in mix:
        mx.apply(terms)
        s = score_fn(model)
        tried.append(dict(mix=label(terms), call_ok_dev=s, delta=round(s - parent, 3)))
        print(f"  {label(terms)}: dev {s:.2f} ({s - parent:+.2f})", flush=True)
        if best is None or s > best[1]:
            best = (terms, s)
    applied = None
    if best and best[1] - parent >= min_gain - 1e-9:
        mx.apply(best[0])
        applied = dict(mix=label(best[0]), call_ok_dev=best[1], gain=round(best[1] - parent, 3))
    else:
        mx.revert()
    return dict(parent_dev=parent, final_dev=applied["call_ok_dev"] if applied else parent, tried=tried,
                applied=applied, parent_mix=label(parent_terms))


# ---------------- stage ----------------
def run_plan(plan, task, model, tok, score_fn, think, dev, layers=None, scales=None, fit_file=None, fit_samples=2000,
             max_rows=0, lam=None, batch_size=4, token_budget=6000, attribution=None, min_gain=MIN_GAIN,
             clock=time.time):
    """rome, memit or steer on model (adapter merged), in place. Returns (info, Deltas or None)."""
    t0 = clock()
    rows = at.fit_rows(task, fit_file, fit_samples)
    exs = [e for e in (at.decision_example(tok, task, r, think) for r in rows) if e is not None]
    nl = len(inner_and_head(model)[0].layers)
    if plan == "rome":
        layers = layers or default_layers(nl, 1, attribution)
    elif plan == "memit":
        layers = layers or default_layers(nl, 3, attribution)
    need_cov = layers if plan in ("rome", "memit") else ()
    cov_exs = exs[:64]                                     # second moments from every position of 64 fit rows
    c = at.collect(model, exs, dev, batch_size, token_budget, keys_layers=layers[:1] if plan == "rome" else ())
    covs = at.collect(model, cov_exs, dev, batch_size, token_budget, cov_layers=need_cov)["cov"] if need_cov else {}
    groups = at.by_group(exs, c)
    info = dict(plan=plan, fit_rows=len(exs), fit_file=fit_file or task.spec["train_file"], fit_counts=c["counts"])
    if not groups["wrong_none"]:
        info["result"] = "no wrong_none row among the fit rows: nothing to edit"
        return info, None
    check = at.by_group(exs, c, 128)
    if plan == "rome":
        keys = {e["id"]: k for e, k in zip(exs, c["keys"][layers[0]])}
        W, extra = plan_rome(model, groups, dev, layers[0], covs[layers[0]], max_rows or 64,
                             1e-2 if lam is None else lam, batch_size, token_budget, keys=keys)
        ds = Deltas(model, weights=W)
    elif plan == "memit":
        W, extra = plan_memit(model, groups, dev, layers, covs, max_rows or 128, 128, 1.0 if lam is None else lam,
                              batch_size, token_budget)
        ds = Deltas(model, weights=W)
    elif plan == "steer":
        B, extra = plan_steer(model, c, check, dev, layers, batch_size, token_budget)
        ds = Deltas(model, biases=B)
    else:
        raise ValueError(plan)
    info.update(extra)
    fit = lambda m: at.net_flips(m, check, dev, batch_size, token_budget)
    base_fit = fit(model)
    parent = score_fn(model)
    print(f"{plan}: parent dev {parent:.2f}, fit rows {c['counts']}", flush=True)
    tried, best = gate(ds, scales or SCALES[plan], score_fn, parent, fit, min_gain)
    info.update(parent_dev=parent, final_dev=best["call_ok_dev"] if best else parent, tried=tried, applied=best,
                parent_fit={k: base_fit[k] for k in ("flipped", "broken_call", "broken_none", "net")},
                seconds=round(clock() - t0, 1))
    return info, (ds if best else None)
