"""Adaptive training driven by the weight map (panto/weightmap.py).

Training is most of the lab's compute, so two cheap controls read the WeightMapper snapshots that are written anyway:

PlateauStopper  stops a run when the adapter has stopped changing: over the last `window` snapshots the total change
                ||delta||_F (root of the summed squared module norms) grew by less than `rel_growth` relative, AND the
                gradient norm per step fell below `grad_drop` x its peak. It never stops before `min_frac` of the
                planned steps. Pure python on the snapshot dicts, no torch.

StabilityLR     lowers the learning rate of modules whose main direction keeps turning. Each module's |cos| (first left
                singular vector now vs the previous snapshot) maps to a multiplier: 1.0 at cos >= cos_hi, linearly down
                to `floor` at cos <= cos_lo, 1.0 while cos is unknown (first snapshot). Two ways to apply it:
                  scaled_lr(opt)  true per-module learning rate: needs one optimizer param group per module tagged with
                                  "panto_key" (param_groups() builds them); it multiplies group["lr"] for one step and
                                  restores it, so it composes with any LR scheduler. panto.train uses this.
                  scale_grads()   multiplies the LoRA A/B gradients. For SGD this equals a per-module LR. For Adam/AdamW
                                  it is NOT: Adam divides by sqrt(v), so a constant gradient scale cancels (up to eps)
                                  and only changes of the multiplier have a short transient effect. Use it only with
                                  SGD-like optimizers.
"""
import contextlib
import math


def _total_norm(snap):
    return math.sqrt(sum(float(v.get("norm", 0.0)) ** 2 for v in snap["modules"].values()))


def _total_grad(snap):
    return math.sqrt(sum(float(v.get("grad", 0.0) or 0.0) ** 2 for v in snap["modules"].values()))


class PlateauStopper:
    def __init__(self, window=3, rel_growth=0.02, grad_drop=0.3, min_frac=0.3):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window, self.rel_growth, self.grad_drop, self.min_frac = int(window), rel_growth, grad_drop, min_frac
        self.hist = []          # (step, total norm, gradient norm per step)
        self.peak_grad = 0.0
        self.stopped_at = None
        self.reason = None

    def update(self, snap, total_steps):
        """Feed one WeightMapper snapshot; returns True when training should stop now.

        snap["modules"][k]["grad"] is the root of the squared gradient norms summed since the previous snapshot, so it
        grows with the interval length; it is divided by sqrt(interval) to compare intervals of different length.
        """
        step = int(snap["step"])
        prev = self.hist[-1][0] if self.hist else 0
        interval = max(1, step - prev)
        g = _total_grad(snap) / math.sqrt(interval)
        n = _total_norm(snap)
        self.hist.append((step, n, g))
        self.peak_grad = max(self.peak_grad, g)
        if self.stopped_at is not None:
            return True
        if step < self.min_frac * total_steps or len(self.hist) <= self.window:
            return False
        n_then = self.hist[-1 - self.window][1]
        growth = (n - n_then) / n_then if n_then > 0 else math.inf
        if growth < self.rel_growth and self.peak_grad > 0 and g < self.grad_drop * self.peak_grad:
            self.stopped_at = step
            self.reason = (f"||delta|| grew {100 * growth:.2f} % over the last {self.window} snapshots, gradient "
                           f"{g:.4g} < {self.grad_drop} x peak {self.peak_grad:.4g}")
            return True
        return False


class StabilityLR:
    def __init__(self, floor=0.3, cos_lo=0.5, cos_hi=0.9):
        if not (0.0 <= floor <= 1.0) or cos_hi <= cos_lo:
            raise ValueError("need 0 <= floor <= 1 and cos_lo < cos_hi")
        self.floor, self.cos_lo, self.cos_hi = floor, cos_lo, cos_hi
        self.mult = {}

    def multiplier(self, cos):
        if cos is None:
            return 1.0
        c = float(cos)
        if c >= self.cos_hi:
            return 1.0
        if c <= self.cos_lo:
            return self.floor
        return self.floor + (1.0 - self.floor) * (c - self.cos_lo) / (self.cos_hi - self.cos_lo)

    def update(self, snap):
        """Recompute the multipliers from one WeightMapper snapshot; returns {module key: multiplier}."""
        self.mult = {k: self.multiplier(v.get("cos")) for k, v in snap["modules"].items()}
        return self.mult

    def summary(self):
        m = list(self.mult.values())
        return dict(modules=len(m), damped=sum(x < 1.0 for x in m), mean=round(sum(m) / len(m), 4) if m else 1.0)

    @staticmethod
    def param_groups(mods, params):
        """One optimizer group per LoRA module ({"params": [A, B], "panto_key": key}); params not in mods go into one
        extra group without a key. mods: {key: (A, B, scale)} as from weightmap.lora_modules."""
        want = {id(p) for p in params}
        groups, used = [], set()
        for k, (A, B, _) in mods.items():
            ps = [p for p in (A, B) if id(p) in want and id(p) not in used]
            if ps:
                used.update(id(p) for p in ps)
                groups.append({"params": ps, "panto_key": k})
        rest = [p for p in params if id(p) not in used]
        if rest:
            groups.append({"params": rest})
        return groups

    @contextlib.contextmanager
    def scaled_lr(self, opt):
        """Multiply the lr of every group tagged with "panto_key" for the duration of one opt.step()."""
        saved = []
        for g in opt.param_groups:
            saved.append(g["lr"])
            g["lr"] = g["lr"] * self.mult.get(g.get("panto_key"), 1.0)
        try:
            yield
        finally:
            for g, lr in zip(opt.param_groups, saved):
                g["lr"] = lr

    def scale_grads(self, mods):
        """Multiply the A/B gradients of each module (per-module LR for SGD only, see the module docstring)."""
        for k, (A, B, _) in mods.items():
            m = self.mult.get(k, 1.0)
            if m != 1.0:
                for p in (A, B):
                    if p.grad is not None:
                        p.grad.mul_(m)
