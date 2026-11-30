"""Live edits: weight changes applied between two training steps, read from runs/RUN/live_edits.jsonl.

The training loop calls LiveEdits.poll(step) after each optimizer step. poll reads the lines added since the last
call (one os.stat per step while the file is unchanged), applies each due line to the model in memory and appends
the outcome to runs/RUN/live_edits.log.jsonl. Lines written before the training starts count too, so a file
of lines with "at_step" is a plan for the whole run. No second model is loaded. A bad line is logged and skipped; the
training goes on.

Line format, one JSON object per line ("id" optional, default the line number; "at_step" optional, default now):
  {"op": "delta", "file": "deltas.pt", "alpha": 1.0}            weights and biases of a panto edit deltas.pt
  {"op": "rank1", "matrix": NAME, "u": [...], "v": [...], "alpha": 1.0}     W += alpha u v^T (u, v lists or .pt files)
  {"op": "zero", "matrix": NAME, "rows": [..]} or "cols": [..]  set rows or columns to 0 (knock out neurons)
  {"op": "scale", "matrix": NAME, "factor": 0.9, "rows": [..]}  multiply the matrix (or some rows) by factor
  {"op": "lora_scale", "factor": 0.5}                           multiply every LoRA B matrix (the adapter) by factor
  {"op": "rollback", "target": ID}                              undo an earlier line
NAME is a matrix of the causal LM, e.g. model.layers.12.mlp.down_proj; relative files are read from the run folder.
Base weights stay frozen for the optimizer. Every change to them is kept as a float32 delta from the original
weights and saved as base_edits.pt next to the adapter; models.load_student applies it before the adapter, so the
saved run is the model that trained. The KL anchor (adapter switched off) sees the edited base.
"""
import json
import os
import time

import torch

OPS = ("delta", "rank1", "zero", "scale", "lora_scale", "rollback")
BASE_EDITS = "base_edits.pt"


def _causal_lm(model):
    """The causal LM inside a peft wrapper (names model.layers...), or the model itself."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _lin(lm, name):
    m = lm.get_submodule(name)
    return getattr(m, "base_layer", m)


def validate(e):
    """Raises ValueError for a line that cannot be applied."""
    op = e.get("op")
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}, known: {', '.join(OPS)}")
    need = {"delta": ("file",), "rank1": ("matrix", "u", "v"), "zero": ("matrix",), "scale": ("matrix", "factor"),
            "lora_scale": ("factor",), "rollback": ("target",)}[op]
    miss = [k for k in need if k not in e]
    if miss:
        raise ValueError(f"op {op} needs {', '.join(miss)}")
    if op == "zero" and not (e.get("rows") or e.get("cols")):
        raise ValueError("op zero needs rows or cols")
    if op == "lora_scale" and float(e["factor"]) == 0.0:
        raise ValueError("lora_scale 0 cannot be rolled back; use a small factor")


def append(run_dir, edit):
    """Validates edit and appends it to runs/RUN/live_edits.jsonl. Returns the line."""
    validate(edit)
    with open(os.path.join(run_dir, "live_edits.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(edit, ensure_ascii=False) + "\n")
    return edit


class LiveEdits:
    def __init__(self, run_dir, model, path=None):
        self.run_dir = run_dir
        self.lm = _causal_lm(model)
        self.model = model
        self.path = path or os.path.join(run_dir, "live_edits.jsonl")
        self.log_path = os.path.join(run_dir, "live_edits.log.jsonl")
        self.pos, self.n_lines, self.size = 0, 0, 0     # lines written before the run count too (a plan with at_step)
        self.pending = []
        self.orig, self.acc = {}, {}           # matrix name -> float32 original / summed delta (CPU)
        self.borig, self.bacc = {}, {}         # linear name -> original bias or None / summed bias delta
        self.done = {}                         # id -> undo record
        self.applied = 0
        self.failed = 0

    # ---------------- reading ----------------
    def poll(self, step):
        """Applies every due line. Cost while the file is unchanged: one os.stat."""
        try:
            size = os.path.getsize(self.path)
        except OSError:
            size = 0
        if size != self.size:
            self._read(size)
        if not self.pending:
            return 0
        due = [e for e in self.pending if int(e.get("at_step", step)) <= step]
        self.pending = [e for e in self.pending if int(e.get("at_step", step)) > step]
        for e in due:
            self._apply_logged(e, step)
        return len(due)

    def _read(self, size):
        if size < self.pos:                    # file replaced: read from the start
            self.pos, self.n_lines = 0, 0
        with open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            chunk = f.read()
        cut = chunk.rfind("\n") + 1            # a line still being written waits for its newline
        self.pos += len(chunk[:cut].encode("utf-8"))
        self.size = size
        for line in chunk[:cut].splitlines():
            self.n_lines += 1
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                e.setdefault("id", str(self.n_lines))
                self.pending.append(e)
            except json.JSONDecodeError as ex:
                self._log(dict(id=str(self.n_lines), status="error", error=f"bad JSON: {ex}"), None)

    # ---------------- applying ----------------
    def _apply_logged(self, e, step):
        t0 = time.time()
        rec = dict(id=str(e.get("id")), op=e.get("op"), step=step)
        try:
            validate(e)
            if rec["id"] in self.done:
                raise ValueError(f"id {rec['id']} was applied already")
            rec.update(self._apply(e))
            rec["status"] = "ok"
            self.applied += 1
        except Exception as ex:               # a bad edit never stops the training
            rec.update(status="error", error=f"{type(ex).__name__}: {ex}")
            self.failed += 1
        rec["ms"] = round(1000 * (time.time() - t0), 1)
        self._log(rec, e)

    def _file(self, f):
        return f if os.path.isabs(f) else os.path.join(self.run_dir, f)

    def _vec(self, x):
        return torch.load(self._file(x)).float() if isinstance(x, str) else torch.tensor(x, dtype=torch.float32)

    def _touch(self, name):
        if name not in self.orig:
            W = _lin(self.lm, name).weight
            self.orig[name] = W.data.detach().float().cpu().clone()     # a copy also for float32 on the CPU
            self.acc[name] = torch.zeros_like(self.orig[name])
        return _lin(self.lm, name).weight

    def _add_weight(self, name, D):
        W = self._touch(name)
        if tuple(D.shape) != tuple(W.shape):
            raise ValueError(f"{name}: delta shape {tuple(D.shape)} against weight {tuple(W.shape)}")
        self.acc[name] += D
        new = (self.orig[name] + self.acc[name]).to(W.device, W.dtype)
        real = float((new.float().cpu() - W.data.float().cpu()).norm())
        W.data.copy_(new)
        return real

    def _add_bias(self, name, v):
        lin = _lin(self.lm, name)
        w = lin.weight
        if name not in self.borig:
            self.borig[name] = None if lin.bias is None else lin.bias.data.detach().float().cpu().clone()
            self.bacc[name] = torch.zeros(w.shape[0])
        if v.shape[0] != w.shape[0]:
            raise ValueError(f"{name}: bias of {v.shape[0]} against {w.shape[0]} outputs")
        self.bacc[name] += v
        base = self.borig[name] if self.borig[name] is not None else torch.zeros(w.shape[0])
        lin.bias = torch.nn.Parameter((base + self.bacc[name]).to(w.device, w.dtype), requires_grad=False)

    def _apply(self, e):
        op = e["op"]
        if op == "rollback":
            t = str(e["target"])
            if t not in self.done:
                raise ValueError(f"nothing to roll back for id {t}")
            undo = self.done.pop(t)
            if undo["kind"] == "lora":
                self._lora(1.0 / undo["factor"])
            else:
                for n, D in undo["weights"].items():
                    self._add_weight(n, -D)
                for n, v in undo["biases"].items():
                    self._add_bias(n, -v)
            return dict(rolled_back=t)
        if op == "lora_scale":
            f = float(e["factor"])
            n = self._lora(f)
            self.done[str(e["id"])] = dict(kind="lora", factor=f)
            return dict(lora_modules=n, factor=f)
        weights, biases = {}, {}
        alpha = float(e.get("alpha", 1.0))
        if op == "delta":
            d = torch.load(self._file(e["file"]))
            weights = {n: alpha * D.float() for n, D in d.get("weights", {}).items()}
            biases = {n: alpha * v.float() for n, v in d.get("biases", {}).items()}
        elif op == "rank1":
            weights = {e["matrix"]: alpha * torch.outer(self._vec(e["u"]), self._vec(e["v"]))}
        elif op in ("zero", "scale"):
            name = e["matrix"]
            self._touch(name)
            cur = self.orig[name] + self.acc[name]
            keep = torch.zeros_like(cur)
            if e.get("rows"):
                keep[e["rows"]] = 1.0
            if e.get("cols"):
                keep[:, e["cols"]] = 1.0
            if op == "scale" and not (e.get("rows") or e.get("cols")):
                keep[:] = 1.0
            factor = 0.0 if op == "zero" else float(e["factor"])
            weights = {name: (factor - 1.0) * cur * keep}
        real = {n: round(self._add_weight(n, D), 6) for n, D in weights.items()}
        for n, v in biases.items():
            self._add_bias(n, v)
        self.done[str(e["id"])] = dict(kind="base", weights=weights, biases=biases)
        return dict(matrices=sorted(weights), biases=sorted(biases),
                    delta_norm={n: round(float(D.norm()), 6) for n, D in weights.items()}, realized_norm=real)

    # ---------------- exact reset (auto edit) ----------------
    def snapshot(self, weights=(), biases=()):
        """State of these matrices and biases, for restore(). Restoring gives the same bits as before."""
        snap = dict(w={}, b={})
        for n in weights:
            self._touch(n)
            snap["w"][n] = self.acc[n].clone()
        for n in biases:
            snap["b"][n] = (self.bacc[n].clone() if n in self.bacc else None, _lin(self.lm, n).bias)
        return snap

    def restore(self, snap):
        for n, acc in snap["w"].items():
            self.acc[n] = acc.clone()
            W = _lin(self.lm, n).weight
            W.data.copy_((self.orig[n] + acc).to(W.device, W.dtype))
        for n, (acc, bias) in snap["b"].items():
            _lin(self.lm, n).bias = bias
            if acc is None:
                self.borig.pop(n, None)
                self.bacc.pop(n, None)
            else:
                self.bacc[n] = acc.clone()

    def add(self, weights=None, biases=None, record=None):
        """Adds float32 deltas to base weights and biases, as a line of the file would. record: an id that a
        rollback line can name later."""
        for n, D in (weights or {}).items():
            self._add_weight(n, D)
        for n, v in (biases or {}).items():
            self._add_bias(n, v)
        if record:
            self.done[str(record)] = dict(kind="base", weights=dict(weights or {}), biases=dict(biases or {}))

    def _lora(self, factor):
        n = 0
        for name, p in self.model.named_parameters():
            if "lora_B" in name:
                p.data.mul_(factor)
                n += 1
        return n

    def _log(self, rec, e):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if e is not None:
            rec["line"] = {k: v for k, v in e.items() if k not in ("u", "v") or isinstance(v, str)}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"live edit {rec['id']} ({rec.get('op')}) at step {rec.get('step')}: {rec['status']}"
              + (f", {rec['error']}" if rec.get("error") else ""), flush=True)

    # ---------------- saving ----------------
    def summary(self):
        return dict(applied=self.applied, failed=self.failed, pending=len(self.pending),
                    base_matrices=sorted(n for n, D in self.acc.items() if D.abs().sum() > 0),
                    base_biases=sorted(n for n, v in self.bacc.items() if v.abs().sum() > 0))

    def save(self, out_dir):
        """base_edits.pt next to the adapter when a base weight or bias differs from the original."""
        w = {n: D for n, D in self.acc.items() if D.abs().sum() > 0}
        b = {n: v for n, v in self.bacc.items() if v.abs().sum() > 0}
        p = os.path.join(out_dir, BASE_EDITS)
        if w or b:
            torch.save(dict(weights=w, biases=b), p)
        elif os.path.exists(p):
            os.remove(p)
        return p if (w or b) else None


def apply_base_edits(model, adapter_dir):
    """Adds base_edits.pt of an adapter folder to the base model, before the adapter goes on. Weight deltas are
    summed in float32 over the stored weights, as during training. A bias makes the o_proj biases part of the
    config (attention_bias), so a merged export keeps them."""
    p = os.path.join(adapter_dir, BASE_EDITS) if adapter_dir else None
    if not p or not os.path.exists(p):
        return False
    d = torch.load(p)
    for n, D in d.get("weights", {}).items():
        W = _lin(model, n).weight
        W.data.copy_((W.data.float() + D.to(W.device)).to(W.dtype))
    if d.get("biases"):
        from .wedit import ensure_o_bias
        if all(n.endswith("o_proj") for n in d["biases"]):
            ensure_o_bias(model)
        for n, v in d["biases"].items():
            lin = _lin(model, n)
            w = lin.weight
            base = lin.bias.data.float() if lin.bias is not None else torch.zeros(w.shape[0], device=w.device)
            lin.bias = torch.nn.Parameter((base + v.to(w.device)).to(w.dtype), requires_grad=False)
    return True
