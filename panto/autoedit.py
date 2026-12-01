"""Auto edit: a closed loop inside panto train (--auto-edit N). No second model, no new run. Every N steps:

1. Check rows (64) and control rows (64), drawn from the training rows without dev and test ids, are scored at
   the decision point "- tool:" (teacher forced). A check row whose argmax there is not the gold token is an error.
2. Attribution on the errors: m = logit(gold) - logit(wrong argmax), attribution patching per MLP neuron toward
   the mean of the right check rows (attribute.grad_pass). The top k neurons and their layers are the target.
3. A plan changes base weights through the live edit hook (LiveEdits.add):
     rows   one gradient step of the gold cross entropy on the down_proj columns of the top k neurons only
     rome   rank 1 in the down_proj of the layer with the largest attribution (wedit.rome_delta)
     steer  right mean minus error mean of the residual entering that layer, as o_proj bias
   The size comes from a line search on the check rows (fewest errors, the smaller size on a tie).
4. Check and control rows run again. The edit stays when the check errors fall and the control accuracy falls by
   at most 1 point. Else LiveEdits.restore puts back the exact bits.
5. Every try is a line in runs/RUN/auto_edits.jsonl. A kept edit has the id auto-STEP, so a live rollback line can
   undo it later, and it is saved in base_edits.pt with the other live edits.
The model runs in eval mode during a round (no dropout, no gradient checkpointing) and goes back to train mode.
Gradients come from torch.autograd.grad, so the LoRA parameters get no .grad and the optimizer sees nothing.
"""
import json
import os
import random
import time

import torch

from . import attribute as at
from . import wedit

PLANS = ("rows", "rome", "steer")
SIZES = {"rows": (0.03, 0.1, 0.3), "rome": (0.5, 1.0, 2.0), "steer": (0.5, 1.0, 2.0)}
RIGHT = ("right_call", "right_none")


def _dp(l):
    return f"model.layers.{l}.mlp.down_proj"


def _op(l):
    return f"model.layers.{l}.self_attn.o_proj"


def column_grads(model, lm, errs, dev, layers, batch_size, token_budget):
    """Gradient of the mean gold cross entropy at the decision point over errs with respect to the down_proj
    weights of layers. Only these weights get requires_grad, and only for this pass."""
    lins = {l: wedit._lin(lm, _dp(l)) for l in layers}
    G = {l: torch.zeros_like(lin.weight, dtype=torch.float32) for l, lin in lins.items()}
    for lin in lins.values():
        lin.weight.requires_grad_(True)
    try:
        with at.probe(model, capture=False) as pr:
            for idx in at.batches(errs, batch_size, token_budget):
                b = [errs[i] for i in idx]
                lg = pr.forward(b, dev)
                gold = torch.tensor([e["gold"] for e in b], device=lg.device)
                loss = torch.nn.functional.cross_entropy(lg, gold, reduction="sum") / len(errs)
                gs = torch.autograd.grad(loss, [lins[l].weight for l in layers])
                for l, g in zip(layers, gs):
                    G[l] += g.float()
    finally:
        for lin in lins.values():
            lin.weight.requires_grad_(False)
    return G


class AutoEdit:
    def __init__(self, task, tok, rows, think, live, every=500, plan="rows", k=32, n_rows=64, seed=0, batch_size=4,
                 token_budget=6000, max_drop=1.0, sizes=None):
        if plan not in PLANS:
            raise ValueError(f"unknown auto edit plan {plan}, known: {', '.join(PLANS)}")
        if not think:
            raise SystemExit("--auto-edit needs the thought: the decision line \"- tool:\" exists only with --think")
        self.task, self.tok, self.think, self.live = task, tok, think, live
        self.rows = at.safe_rows(task, rows)
        self.every, self.plan, self.k, self.n = int(every), plan, int(k), int(n_rows)
        self.seed, self.bs, self.tb, self.max_drop = seed, batch_size, token_budget, max_drop
        self.sizes = tuple(sizes or SIZES[plan])
        self.path = os.path.join(live.run_dir, "auto_edits.jsonl")
        self.tries = self.kept = self.errors = 0
        self._ex = {}

    def _example(self, i):
        if i not in self._ex:
            self._ex[i] = at.decision_example(self.tok, self.task, self.rows[i], self.think)
        return self._ex[i]

    def _draw(self, step):
        rng = random.Random(1000003 * self.seed + step)
        pick = rng.sample(range(len(self.rows)), min(2 * self.n, len(self.rows)))
        ex = lambda ids: [e for e in (self._example(i) for i in ids) if e is not None]
        return ex(pick[:self.n]), ex(pick[self.n:2 * self.n])

    def _wrong(self, model, exs):
        d = at.decisions(model, exs, self._dev(model), self.bs, self.tb)
        return sum(p != e["gold"] for e, (p, _) in zip(exs, d))

    def _acc(self, model, exs):
        return 100.0 * (len(exs) - self._wrong(model, exs)) / max(1, len(exs))

    @staticmethod
    def _dev(model):
        return next(model.parameters()).device

    # ---------------- one round ----------------
    def maybe(self, step):
        """Runs a round when step is a positive multiple of every. Returns the log record or None."""
        if self.every <= 0 or step <= 0 or step % self.every:
            return None
        model = self.live.model
        was = model.training
        model.eval()
        t0 = time.time()
        self._snap = None
        try:
            rec = self._round(step)
        except Exception as ex:                   # a failed round never stops the training
            if self._snap is not None:
                self.live.restore(self._snap)
            rec = dict(step=step, plan=self.plan, status="error", error=f"{type(ex).__name__}: {ex}", kept=False)
            self.errors += 1
        finally:
            model.train(was)
        rec["seconds"] = round(time.time() - t0, 1)
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"auto edit at step {step}: {rec.get('status')}, errors {rec.get('errors_before')} -> "
              f"{rec.get('errors_after')}, control {rec.get('control_before')} -> {rec.get('control_after')}, "
              f"kept {rec.get('kept')} ({rec['seconds']} s)", flush=True)
        return rec

    def _round(self, step):
        model, live = self.live.model, self.live
        dev = self._dev(model)
        check, control = self._draw(step)
        rec = dict(step=step, plan=self.plan, check_rows=len(check), control_rows=len(control))
        c = at.collect(model, check, dev, self.bs, self.tb)
        errs = [dict(e, none=p) for e, g, p in zip(check, c["group"], c["pred"]) if g not in RIGHT]
        rec["errors_before"] = len(errs)
        rec["error_groups"] = {g: c["counts"][g] for g in ("wrong_none", "other")}
        n_right = sum(c["counts"][g] for g in RIGHT)
        if not errs or not n_right:
            rec.update(status="skipped", reason="no error among the check rows" if not errs else "no right check row",
                       kept=False)
            return rec
        ref = sum(c["sums"][g]["mlp"] for g in RIGHT if c["counts"][g]) / n_right
        sg, sag = at.grad_pass(model, errs, dev, 2, self.tb)
        ap = (ref * sg - sag) / len(errs)
        vals, idx = ap.flatten().topk(min(self.k, ap.numel()))
        I = ap.shape[1]
        neurons = [(*divmod(int(k), I), round(float(v), 6)) for v, k in zip(vals, idx)]
        by_layer = {}
        for l, u, v in neurons:
            by_layer.setdefault(l, []).append(u)
        top_layer = max(by_layer, key=lambda l: sum(v for ll, _, v in neurons if ll == l))
        rec["neurons"] = [dict(layer=l, neuron=u, ap=v) for l, u, v in neurons[:10]]
        rec["layers"] = {str(l): len(us) for l, us in sorted(by_layer.items())}
        weights, biases = self._delta(model, c, check, errs, by_layer, top_layer, dev)
        snap = self._snap = live.snapshot(list(weights), list(biases))
        rec["control_before"] = round(self._acc(model, control), 2)
        tried = []
        for s in self.sizes:
            live.add({n: s * D for n, D in weights.items()}, {n: s * v for n, v in biases.items()})
            tried.append((s, self._wrong(model, check)))
            live.restore(snap)
        best = min(tried, key=lambda x: (x[1], x[0]))[0]
        W = {n: best * D for n, D in weights.items()}
        B = {n: best * v for n, v in biases.items()}
        live.add(W, B)
        rec["errors_after"] = self._wrong(model, check)
        rec["control_after"] = round(self._acc(model, control), 2)
        keep = rec["errors_after"] < rec["errors_before"] and \
            rec["control_before"] - rec["control_after"] <= self.max_drop + 1e-9
        if keep:
            live.done[f"auto-{step}"] = dict(kind="base", weights=W, biases=B)
            self.kept += 1
        else:
            live.restore(snap)
        self.tries += 1
        rec.update(status="ok", kept=keep, size=best, sizes_tried=tried, weights=sorted(W), biases=sorted(B),
                   delta_norm=round(sum(float(D.norm()) ** 2 for D in W.values()) ** 0.5
                                    + sum(float(v.norm()) for v in B.values()), 6))
        self._snap = None
        return rec

    def _delta(self, model, c, check, errs, by_layer, top_layer, dev):
        """Float32 deltas of the plan at size 1: ({matrix: delta}, {linear: bias delta})."""
        lm = self.live.lm
        if self.plan == "rows":
            layers = sorted(by_layer)
            G = column_grads(model, lm, errs, dev, layers, 2, self.tb)
            D = {}
            for l in layers:
                mask = torch.zeros_like(G[l])
                mask[:, by_layer[l]] = 1.0
                D[l] = -(G[l] * mask).cpu()
            gnorm = sum(float(x.norm()) ** 2 for x in D.values()) ** 0.5
            wnorm = sum(float(wedit._lin(lm, _dp(l)).weight.float()[:, by_layer[l]].norm()) ** 2 for l in layers) ** 0.5
            f = wnorm / max(gnorm, 1e-12)           # size 1 = a step as long as the column norm
            return {_dp(l): f * d for l, d in D.items()}, {}
        if self.plan == "rome":
            l = top_layer
            k = at.collect(model, errs, dev, self.bs, self.tb, keys_layers=(l,))
            cov = at.collect(model, check, dev, self.bs, self.tb, cov_layers=(l,))["cov"][l]
            d, _ = wedit.value(model, errs, dev, l, per_row=False, steps=15, batch_size=2, token_budget=self.tb)
            return {_dp(l): wedit.rome_delta(torch.stack(k["keys"][l]).mean(0).to(dev), d, cov.to(dev)).cpu()}, {}
        l = max(1, top_layer)
        rn = sum(c["counts"][g] for g in RIGHT)
        wrong = [g for g in ("wrong_none", "other") if c["counts"][g]]
        right = sum(c["sums"][g]["res"] for g in RIGHT if c["counts"][g]) / rn
        bad = sum(c["sums"][g]["res"] for g in wrong) / sum(c["counts"][g] for g in wrong)
        return {}, {_op(l): (right[l - 1] - bad[l - 1]).float().cpu()}

    def summary(self):
        return dict(every=self.every, plan=self.plan, k=self.k, rows=self.n, tries=self.tries, kept=self.kept,
                    errors=self.errors, log=os.path.basename(self.path))
