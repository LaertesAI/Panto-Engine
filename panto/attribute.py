"""Stage 9: attribute. Reads the student at the decision point of the thought and changes nothing.

Decision point: the position right after "- tool:" (teacher forced: prompt plus the gold target up to there).
m = logit(first token of the gold tool) - logit(" none"). The argmax there sorts each row into a group:
  right_call  the gold has a call and the argmax is its first token
  wrong_none  the gold has a call and the argmax is " none"
  right_none  the gold has no call and the argmax is " none"
  other       every other case (wrong tool, a call where none fits)
Per MLP neuron (input channel c of down_proj in layer l; its weights are gate_proj row c, up_proj row c and
down_proj column c), over the wrong_none rows:
  gxa  mean of a * dm/da: the part of m the neuron carries, measured against a = 0
  ap   mean of (right_call mean of a - a) * dm/da: the first-order change of m when the neuron takes its right_call
       mean (attribution patching, Nanda 2023). A large positive ap marks a neuron that pushes toward " none".
Exact checks: the top K neurons by ap set to their right_call means at the decision point, and per layer the
difference of mean residuals (right_call - wrong_none) added as o_proj bias. Both count flipped wrong_none rows and
broken right_none rows. Writes attribution.json, attribution.pt and attribution_report.md into the run folder.
"""
import contextlib
import os
import random
import time

import torch

from .io import now, read_jsonl, write_json
from .models import inner_and_head

DECISION = "- tool:"
GROUPS = ("right_call", "wrong_none", "right_none", "other")
PATCH_K = (10, 40, 160)


# ---------------- rows and decision examples ----------------
def decision_example(tok, task, row, think=True):
    """Token ids of prompt + gold target up to "- tool:", the gold token after it and the token of " none".
    None when the target has no decision line or the prefix does not tokenize as a prefix of the full text."""
    prompt = task.prompt(tok, row, think)
    tgt = task.target(row, think)
    j = tgt.find(DECISION)
    if j < 0:
        return None
    head = prompt + tgt[:j + len(DECISION)]
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    pre, full, nonev = enc(head), enc(prompt + tgt), enc(head + " none")
    n = len(pre)
    if len(full) <= n or len(nonev) <= n or full[:n] != pre or nonev[:n] != pre:
        return None
    return dict(id=row["id"], ids=pre, gold=full[n], none=nonev[n], call=full[n] != nonev[n], source=row.get("source"))


def banned_files(spec):
    from .dev import dev_path
    data = spec.path("data")
    return {os.path.realpath(os.path.join(data, f)) for f in spec["test_sets"].values()} | {os.path.realpath(dev_path(spec))}


def safe_rows(task, rows):
    """rows without the dev ids and without the ids and requests of every frozen test set."""
    from .dev import dev_ids
    spec = task.spec
    data = spec.path("data")
    skip, reqs = set(dev_ids(spec)), set()
    for f in spec["test_sets"].values():
        p = os.path.join(data, f)
        if os.path.exists(p):
            for r in read_jsonl(p):
                skip.add(r["id"])
                if r.get("request"):
                    reqs.add(r["request"])
    return [r for r in rows if r["id"] not in skip and r.get("request") not in reqs]


def fit_rows(task, file=None, samples=2000, seed=0):
    """Rows an edit may fit on: the training file (or file, in data/) after safe_rows. A test set file or the dev
    file is refused."""
    spec = task.spec
    name = file or spec["train_file"]
    path = os.path.join(spec.path("data"), name)
    if os.path.realpath(path) in banned_files(spec):
        raise SystemExit(f"{name} is a frozen test set or the dev split: edits never fit on it")
    rows = sorted(safe_rows(task, read_jsonl(path)), key=lambda r: r["id"])
    if samples and len(rows) > samples:
        rows = random.Random(seed).sample(rows, samples)
    return rows


def group_of(e, pred):
    if e["call"]:
        return "right_call" if pred == e["gold"] else "wrong_none" if pred == e["none"] else "other"
    return "right_none" if pred == e["none"] else "other"


def batches(exs, batch_size, token_budget):
    """Index lists, rows sorted by length, at most batch_size rows and token_budget padded tokens per batch."""
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]["ids"]))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) >= batch_size or len(exs[i]["ids"]) * (len(cur) + 1) > token_budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------- hooks ----------------
class Probe:
    """Hooks on every layer of a causal LM (adapter merged). At the last position of each row it keeps the down_proj
    input (the MLP neurons) and the layer output (the residual). It can replace neurons at that position (patch_mlp),
    add a vector to the down_proj output there (add_out), and sum the second moment of down_proj inputs over all
    positions for the layers in cov_layers. grad=True keeps the full down_proj inputs for autograd."""

    def __init__(self, model, grad=False, cov_layers=(), capture=True):
        self.inner, self.head = inner_and_head(model)
        self.layers = self.inner.layers
        self.grad, self.capture = grad, capture
        self.last = self.mask = None
        self.mlp, self.res = {}, {}
        self.patch_mlp = {}                      # layer -> (index LongTensor, values Tensor)
        self.add_out = {}                        # layer -> Tensor [H] or [B, H], added to the down_proj output
        self.cov = {int(l): None for l in cov_layers}
        self.cov_n = 0
        self.out_norm, self.res_norm = {}, {}
        self.hooks = []
        for l, layer in enumerate(self.layers):
            dp = layer.mlp.down_proj
            self.hooks.append(dp.register_forward_pre_hook(self._mlp_hook(l)))
            self.hooks.append(dp.register_forward_hook(self._out_hook(l)))
            self.hooks.append(layer.register_forward_hook(self._res_hook(l)))

    def rows(self, x):
        return x[torch.arange(x.shape[0], device=x.device), self.last]

    def _mlp_hook(self, l):
        def f(_, inp):
            x = inp[0]
            if l in self.cov:
                v = x[self.mask].detach().float()
                c = v.T @ v
                self.cov[l] = c if self.cov[l] is None else self.cov[l] + c
                if l == min(self.cov):
                    self.cov_n += v.shape[0]
            if l in self.patch_mlp:
                idx, val = self.patch_mlp[l]
                x = x.clone()
                r = torch.arange(x.shape[0], device=x.device)
                x[r[:, None], self.last[:, None], idx[None, :].to(x.device)] = \
                    val.to(x.device, x.dtype)[None, :].expand(x.shape[0], -1)
            if self.capture:
                self.mlp[l] = x if self.grad else self.rows(x).detach().float()
            return (x,) + tuple(inp[1:])
        return f

    def _out_hook(self, l):
        def f(_, inp, out):
            if l not in self.add_out:
                return None
            d = self.add_out[l]
            r = torch.arange(out.shape[0], device=out.device)
            self.out_norm[l] = float(self.rows(out).detach().float().norm(dim=-1).mean())
            add = torch.zeros_like(out)
            add[r, self.last] = (d if d.dim() == 2 else d[None, :].expand(out.shape[0], -1)).to(out.dtype)
            return out + add
        return f

    def _res_hook(self, l):
        def f(_, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.capture:
                self.res[l] = self.rows(h).detach().float()
            if l in self.add_out:
                self.res_norm[l] = float(self.rows(h).detach().float().norm(dim=-1).mean())
        return f

    def forward(self, batch, dev):
        """Logits [B, V] at the last position of each row (float32)."""
        L = max(len(e["ids"]) for e in batch)
        ids = torch.zeros((len(batch), L), dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, e in enumerate(batch):                      # right padding: positions start at 0 for every row
            ids[i, :len(e["ids"])] = torch.tensor(e["ids"])
            att[i, :len(e["ids"])] = 1
        ids, att = ids.to(dev), att.to(dev)
        self.last = torch.tensor([len(e["ids"]) - 1 for e in batch], device=dev)
        self.mask = att.bool()
        self.mlp, self.res = {}, {}
        if self.grad:
            emb = self.inner.embed_tokens(ids).detach().requires_grad_(True)
            h = self.inner(inputs_embeds=emb, attention_mask=att).last_hidden_state
        else:
            h = self.inner(input_ids=ids, attention_mask=att).last_hidden_state
        return self.head(self.rows(h)).float()

    def remove(self):
        for h in self.hooks:
            h.remove()


@contextlib.contextmanager
def probe(model, **kw):
    p = Probe(model, **kw)
    try:
        yield p
    finally:
        p.remove()


def _o_proj(model, layer):
    return inner_and_head(model)[0].layers[layer].self_attn.o_proj


@contextlib.contextmanager
def o_bias(model, layer, vec):
    """vec added to the o_proj bias of one layer (a new bias when there is none), removed on exit."""
    lin = _o_proj(model, layer)
    old = lin.bias
    w = lin.weight
    new = (old.data.float() if old is not None else torch.zeros(w.shape[0], device=w.device)) + vec.to(w.device).float()
    lin.bias = torch.nn.Parameter(new.to(w.dtype), requires_grad=False)
    try:
        yield
    finally:
        lin.bias = old


# ---------------- passes ----------------
def collect(model, exs, dev, batch_size=8, token_budget=12000, cov_layers=(), keys_layers=()):
    """One pass without gradients. Per row: m, argmax and group. Per group: summed down_proj inputs ("mlp", [layers, I])
    and residuals ("res", [layers, H]) at the decision point. cov: second moment of down_proj inputs over every
    position for cov_layers. keys: down_proj input at the decision point per row for keys_layers."""
    out = dict(m=[None] * len(exs), pred=[None] * len(exs), group=[None] * len(exs), counts={g: 0 for g in GROUPS},
               sums={g: {} for g in GROUPS}, keys={int(l): [None] * len(exs) for l in keys_layers})
    with torch.no_grad(), probe(model, cov_layers=cov_layers) as pr:
        nl = len(pr.layers)
        for idx in batches(exs, batch_size, token_budget):
            lg = pr.forward([exs[i] for i in idx], dev)
            mlp = torch.stack([pr.mlp[l] for l in range(nl)], 1).cpu()    # B, layers, I
            res = torch.stack([pr.res[l] for l in range(nl)], 1).cpu()    # B, layers, H
            for j, i in enumerate(idx):
                e = exs[i]
                pred = int(lg[j].argmax())
                g = group_of(e, pred)
                out["m"][i], out["pred"][i], out["group"][i] = float(lg[j, e["gold"]] - lg[j, e["none"]]), pred, g
                out["counts"][g] += 1
                s = out["sums"][g]
                s["mlp"] = s["mlp"] + mlp[j] if "mlp" in s else mlp[j].clone()
                s["res"] = s["res"] + res[j] if "res" in s else res[j].clone()
                for l in out["keys"]:
                    out["keys"][l][i] = mlp[j, l].clone()
        out["cov"] = {l: (c / max(1, pr.cov_n)).cpu() for l, c in pr.cov.items() if c is not None}
    return out


def mean_of(c, group, kind):
    n = c["counts"][group]
    return c["sums"][group][kind] / n if n else None


def decisions(model, exs, dev, batch_size=8, token_budget=12000, patch_mlp=None, add_out=None):
    """(argmax, m) per row at the decision point, with optional neuron patches or added down_proj outputs."""
    res = [None] * len(exs)
    with torch.no_grad(), probe(model, capture=False) as pr:
        pr.patch_mlp = patch_mlp or {}
        pr.add_out = add_out or {}
        for idx in batches(exs, batch_size, token_budget):
            lg = pr.forward([exs[i] for i in idx], dev)
            for j, i in enumerate(idx):
                e = exs[i]
                res[i] = (int(lg[j].argmax()), float(lg[j, e["gold"]] - lg[j, e["none"]]))
    return res


def net_flips(model, groups, dev, batch_size=8, token_budget=12000, **kw):
    """On fit rows by group: wrong_none rows that now give the gold token, right_call and right_none rows that lost
    it. net = flipped - broken_call - broken_none."""
    out = {}
    for g in ("wrong_none", "right_call", "right_none"):
        exs = groups.get(g) or []
        d = decisions(model, exs, dev, batch_size, token_budget, **kw) if exs else []
        ok = sum(p == (e["gold"] if e["call"] else e["none"]) for e, (p, _) in zip(exs, d))
        out[g] = dict(n=len(exs), now_right=ok, mean_m=round(sum(m for _, m in d) / max(1, len(d)), 4))
    out["flipped"] = out["wrong_none"]["now_right"]
    out["broken_call"] = out["right_call"]["n"] - out["right_call"]["now_right"]
    out["broken_none"] = out["right_none"]["n"] - out["right_none"]["now_right"]
    out["net"] = out["flipped"] - out["broken_call"] - out["broken_none"]
    return out


def grad_pass(model, exs, dev, batch_size=2, token_budget=4000):
    """Sums over rows of g = dm/da and a * g at the decision point for every MLP neuron ([layers, I] each)."""
    sg = sag = None
    with probe(model, grad=True) as pr:
        nl = len(pr.layers)
        for idx in batches(exs, batch_size, token_budget):
            b = [exs[i] for i in idx]
            lg = pr.forward(b, dev)
            r = torch.arange(len(b), device=lg.device)
            gold = torch.tensor([e["gold"] for e in b], device=lg.device)
            none = torch.tensor([e["none"] for e in b], device=lg.device)
            m = (lg[r, gold] - lg[r, none]).sum()          # rows do not interact: d(sum)/da_i = dm_i/da_i
            xs = [pr.mlp[l] for l in range(nl)]
            gs = torch.autograd.grad(m, xs)
            a = torch.stack([pr.rows(x).detach().float() for x in xs], 1)
            g = torch.stack([pr.rows(x).float() for x in gs], 1)
            sg = g.sum(0).cpu() if sg is None else sg + g.sum(0).cpu()
            ag = (a * g).sum(0).cpu()
            sag = ag if sag is None else sag + ag
            del xs, gs, lg
    return sg, sag


def weight_names(layer, neuron):
    p = f"model.layers.{layer}.mlp"
    return dict(gate_proj=f"{p}.gate_proj row {neuron}", up_proj=f"{p}.up_proj row {neuron}",
                down_proj=f"{p}.down_proj column {neuron}")


def steer_vectors(c):
    """Per layer l >= 1: right_call mean minus wrong_none mean of the residual entering layer l (output of l-1)."""
    rc, wn = mean_of(c, "right_call", "res"), mean_of(c, "wrong_none", "res")
    if rc is None or wn is None:
        return {}
    return {l: rc[l - 1] - wn[l - 1] for l in range(1, rc.shape[0])}


def steer_net(model, groups, layer, vec, dev, batch_size=8, token_budget=12000):
    with o_bias(model, layer, vec):
        return net_flips(model, groups, dev, batch_size, token_budget)


def by_group(exs, c, limit=0, seed=0):
    g = {k: [e for e, x in zip(exs, c["group"]) if x == k] for k in GROUPS}
    if limit:
        rng = random.Random(seed)
        g = {k: (rng.sample(v, limit) if len(v) > limit else v) for k, v in g.items()}
    return g


# ---------------- stage ----------------
def run(task, run_dir, adapter, think=True, samples=2000, file=None, set_name=None, batch_size=8, token_budget=12000,
        grad_batch=2, top=200, patch_rows=128, grad_rows=512, steer=True, dev=None):
    from .gpu import log_job, peak_mib
    from .models import load_student, load_tok
    if not think:
        raise SystemExit("attribute needs the thought: the decision line \"- tool:\" exists only with --think")
    spec = task.spec
    t0 = time.time()
    if set_name:
        rows = read_jsonl(os.path.join(spec.path("data"), spec["test_sets"][set_name]))
        rows = random.Random(0).sample(rows, samples) if samples and len(rows) > samples else rows
    else:
        rows = fit_rows(task, file, samples)
    tok = load_tok(spec["student"])
    model = load_student(spec["student"], adapter, dev=dev)
    dev = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    exs = [e for e in (decision_example(tok, task, r, think) for r in rows) if e is not None]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    c = collect(model, exs, dev, batch_size, token_budget)
    info = dict(stage="attribute", time=now(), run=os.path.basename(run_dir), adapter=adapter, think=think,
                rows=len(rows), decision_rows=len(exs), source=set_name or (file or spec["train_file"]),
                fit_safe=set_name is None, counts=c["counts"],
                note=("read only: rows of a frozen test set, never use this file to fit an edit" if set_name else
                      "fit rows: training file without dev and test ids"))
    groups = by_group(exs, c)
    wn = groups["wrong_none"]
    nl = len(inner_and_head(model)[0].layers)
    if not wn or not groups["right_call"]:
        info["result"] = "no wrong_none or no right_call row: nothing to attribute"
        write_json(os.path.join(run_dir, "attribution.json"), info)
        print(info["result"], c["counts"])
        return info
    rc_mlp = mean_of(c, "right_call", "mlp")
    gw = random.Random(0).sample(wn, grad_rows) if len(wn) > grad_rows else wn
    sg, sag = grad_pass(model, gw, dev, grad_batch, max(token_budget // 3, 2000))
    n = len(gw)
    gxa, ap = sag / n, (rc_mlp * sg - sag) / n
    flat = ap.flatten()
    vals, idx = flat.topk(min(top, flat.numel()))
    I = ap.shape[1]
    neurons = []
    wn_mlp = mean_of(c, "wrong_none", "mlp")
    for v, k in zip(vals.tolist(), idx.tolist()):
        l, u = divmod(k, I)
        neurons.append(dict(layer=l, neuron=u, ap=round(v, 6), gxa=round(float(gxa[l, u]), 6),
                            mean_wrong_none=round(float(wn_mlp[l, u]), 5), mean_right_call=round(float(rc_mlp[l, u]), 5),
                            **weight_names(l, u)))
    info["layers"] = [dict(layer=l, ap_sum=round(float(ap[l].clamp(min=0).sum()), 4), gxa_sum=round(float(gxa[l].sum()), 4))
                      for l in range(nl)]
    info["top_share"] = {str(k): round(float(vals[:k].sum() / ap.clamp(min=0).sum().clamp(min=1e-12)), 4)
                         for k in (10, 50, 200) if k <= vals.numel()}
    info["neurons"] = neurons
    sub = by_group(exs, c, patch_rows)
    patches = []
    for K in PATCH_K:
        if K > len(neurons):
            break
        pm = {}
        for x in neurons[:K]:
            pm.setdefault(x["layer"], []).append(x["neuron"])
        pm = {l: (torch.tensor(us), rc_mlp[l, us]) for l, us in pm.items()}
        r = net_flips(model, sub, dev, batch_size, token_budget, patch_mlp=pm)
        patches.append(dict(k=K, **{k: r[k] for k in ("flipped", "broken_call", "broken_none", "net")},
                            wrong_none=r["wrong_none"]["n"], right_none=r["right_none"]["n"]))
        print(f"patch top {K}: flipped {r['flipped']}/{r['wrong_none']['n']}, broken none {r['broken_none']}", flush=True)
    info["patch"] = patches
    vecs = steer_vectors(c)
    if steer:
        rows_s = []
        for l, v in vecs.items():
            r = steer_net(model, sub, l, v, dev, batch_size, token_budget)
            rows_s.append(dict(layer=l, norm=round(float(v.norm()), 3),
                               **{k: r[k] for k in ("flipped", "broken_call", "broken_none", "net")}))
        info["steer"] = rows_s
        info["best_steer_layer"] = max(rows_s, key=lambda x: x["net"])["layer"] if rows_s else None
    info["seconds"] = round(time.time() - t0, 1)
    info["peak_mib"] = peak_mib()
    torch.save(dict(ap=ap, gxa=gxa, mean_mlp={g: mean_of(c, g, "mlp") for g in GROUPS},
                    mean_res={g: mean_of(c, g, "res") for g in GROUPS}, steer=vecs,
                    ids={g: [e["id"] for e in v] for g, v in groups.items()}, fit_safe=info["fit_safe"]),
               os.path.join(run_dir, "attribution.pt"))
    write_json(os.path.join(run_dir, "attribution.json"), info)
    with open(os.path.join(run_dir, "attribution_report.md"), "w", encoding="utf-8") as f:
        f.write(report(info))
    log_job(run_dir, "attribute", time.time() - t0, rows=len(exs))
    print(f"attribute: {c['counts']}, top neuron L{neurons[0]['layer']}/{neurons[0]['neuron']}", flush=True)
    return info


def report(info, top=30):
    c = info["counts"]
    L = [f"# Attribution of run {info['run']} at \"- tool:\"", "",
         f"{info['decision_rows']} rows from {info['source']} ({info['note']}).", "",
         "| right_call | wrong_none | right_none | other |", "|---|---|---|---|",
         f"| {c['right_call']} | {c['wrong_none']} | {c['right_none']} | {c['other']} |", ""]
    if "neurons" not in info:
        return "\n".join(L + [info.get("result", "")]) + "\n"
    L += [f"Share of the positive ap sum in the top neurons: {info['top_share']}.", "",
          f"## Top {top} neurons by attribution patching (toward the right_call mean)", "",
          "| Layer | neuron | ap | gxa | mean wrong_none | mean right_call | weights |", "|---|---|---|---|---|---|---|"]
    for x in info["neurons"][:top]:
        L.append(f"| {x['layer']} | {x['neuron']} | {x['ap']:.4g} | {x['gxa']:.4g} | {x['mean_wrong_none']:.3g} | "
                 f"{x['mean_right_call']:.3g} | gate/up row {x['neuron']}, down_proj column {x['neuron']} |")
    L += ["", "## Exact patching of the top K neurons", "", "| K | flipped | broken call | broken none | net |",
          "|---|---|---|---|---|"]
    L += [f"| {p['k']} | {p['flipped']}/{p['wrong_none']} | {p['broken_call']} | {p['broken_none']}/{p['right_none']} | "
          f"{p['net']} |" for p in info["patch"]]
    L += ["", "## Per layer", "", "| Layer | ap sum (positive) | gxa sum |", "|---|---|---|"]
    L += [f"| {x['layer']} | {x['ap_sum']:.4g} | {x['gxa_sum']:.4g} |" for x in info["layers"]]
    if info.get("steer"):
        L += ["", f"## Steering vector as o_proj bias, scale 1 (best layer {info['best_steer_layer']})", "",
              "| Layer | norm | flipped | broken call | broken none | net |", "|---|---|---|---|---|---|"]
        L += [f"| {x['layer']} | {x['norm']} | {x['flipped']} | {x['broken_call']} | {x['broken_none']} | {x['net']} |"
              for x in info["steer"]]
    return "\n".join(L) + "\n"
