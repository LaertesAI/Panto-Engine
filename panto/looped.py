"""Looped transformer band: run a shared middle band of layers r times with zero-initialized residual gates.

Retrofit design (Papers 87 & 88; Relaxed Recursive Transformer, Bae et al. 2024):
  - Loop 0 runs the base band normally, preserving the pretrained model at step 0.
  - Extra loops t = 1..r-1 reuse the same shared layers with an optional per-loop low-rank delta (LoopLoRA)
    and a learnable residual gate alpha_t initialized to 0.0:
        h = h + alpha_t * (band(h, loop=t) - h)
    At step 0 (alpha_t == 0), the wrapped model is mathematically identical to the base model.
  - Per-loop supervision (loop_loss) + accuracy-gated LoopCurriculum unlock deeper loops progressively.
  - loop_gate_stats(model) reports the current gate values of every LoopedBand for WeightMap / analysis logging.
"""
from collections import deque
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:          # pragma: no cover
    torch = nn = F = None


class LoopCurriculum:
    """Accuracy-gated curriculum that starts at 1 loop and unlocks loop t+1 once moving accuracy >= threshold."""

    def __init__(self, max_loops, threshold=0.9, window=20):
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.max_loops = int(max_loops)
        self.threshold = float(threshold)
        self.window = int(window)
        self.active_loops = 1
        self.history = deque(maxlen=self.window)

    @property
    def mean_acc(self):
        return sum(self.history) / len(self.history) if self.history else 0.0

    def record(self, acc):
        """Record accuracy of the last active loop and return the updated active_loops count."""
        self.history.append(float(acc))
        if self.active_loops < self.max_loops and len(self.history) >= self.window:
            if self.mean_acc >= self.threshold:
                self.active_loops += 1
                self.history.clear()
        return self.active_loops

    def reset(self):
        self.active_loops = 1
        self.history.clear()


_Module = nn.Module if nn is not None else object


class LoopLoRA(_Module):
    """Lightweight per-loop LoRA residual delta (B initialized to 0) without duplicating base weights."""

    def __init__(self, d_in, d_out, r=4, alpha=8.0):
        if nn is None:
            raise ImportError("torch is required for LoopLoRA")
        if r < 1:
            raise ValueError(f"r must be >= 1, got {r}")
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.r
        self.A = nn.Linear(self.d_in, self.r, bias=False)
        self.B = nn.Linear(self.r, self.d_out, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.scale * self.B(self.A(x))


class LoopedBand(_Module):
    """Wraps a sequence of layers so loop 0 runs normally and loops 1..n-1 refine via zero-init gated residuals."""

    def __init__(self, layers, max_loops=2, gate_init=0.0, loop_lora_rank=0, hidden_size=None, loop_lora_alpha=None):
        if nn is None:
            raise ImportError("torch is required for LoopedBand")
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}")
        super().__init__()
        self.layers = layers if isinstance(layers, nn.ModuleList) else nn.ModuleList(list(layers))
        self.max_loops = int(max_loops)
        self.gate_init = float(gate_init)
        self.loop_lora_rank = int(loop_lora_rank)
        self.hidden_size = hidden_size
        n_extra = max(0, self.max_loops - 1)
        self.gates = nn.Parameter(torch.full((n_extra,), self.gate_init, dtype=torch.float32))
        if self.loop_lora_rank > 0:
            if hidden_size is None:
                raise ValueError("hidden_size must be provided when loop_lora_rank > 0")
            alpha = float(2 * self.loop_lora_rank) if loop_lora_alpha is None else float(loop_lora_alpha)
            self.loop_loras = nn.ModuleList(
                [LoopLoRA(hidden_size, hidden_size, r=self.loop_lora_rank, alpha=alpha) for _ in range(n_extra)]
            )
        else:
            self.loop_loras = nn.ModuleList()

    def _run_band(self, x, *args, **kwargs):
        h = x
        for layer in self.layers:
            out = layer(h, *args, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return h

    def forward(self, x, *args, n_loops=None, return_all=False, **kwargs):
        n = self.max_loops if n_loops is None else int(n_loops)
        if n < 1:
            raise ValueError(f"n_loops must be >= 1, got {n}")
        h = self._run_band(x, *args, **kwargs)
        outs = [h] if return_all else None
        for t in range(1, n):
            out = self._run_band(h, *args, **kwargs)
            if len(self.loop_loras) > 0:
                lora = self.loop_loras[min(t - 1, len(self.loop_loras) - 1)]
                out = out + lora(h)
            gate = self.gates[min(t - 1, len(self.gates) - 1)] if len(self.gates) > 0 else self.gate_init
            h = h + gate * (out - h)
            if return_all:
                outs.append(h)
        return outs if return_all else h


def loop_loss(outputs_per_loop, targets_per_loop, loss_fn=None, weights=None):
    """Weighted average loss across loop outputs.

    targets_per_loop may be a single tensor (broadcast to all loops) or a sequence of per-loop targets
    (truncated to len(outputs_per_loop) so curriculum stages can pass the full target list).
    """
    if torch is None:
        raise ImportError("torch is required for loop_loss")
    if not outputs_per_loop:
        raise ValueError("outputs_per_loop must be non-empty")
    n = len(outputs_per_loop)
    if torch.is_tensor(targets_per_loop):
        targets = [targets_per_loop] * n
    else:
        targets = list(targets_per_loop)
        if len(targets) < n:
            raise ValueError(f"targets_per_loop has {len(targets)} entries, need at least {n}")
        targets = targets[:n]
    if weights is None:
        w_list = [1.0] * n
    else:
        w_list = [float(w) for w in weights[:n]]
        if len(w_list) < n:
            raise ValueError(f"weights has {len(w_list)} entries, need at least {n}")
    total_w = sum(w_list)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    total = None
    for out, tgt, w in zip(outputs_per_loop, targets, w_list):
        if w == 0.0:
            continue
        fn = loss_fn
        if fn is None:
            fn = F.mse_loss if tgt.is_floating_point() else F.cross_entropy
        term = w * fn(out, tgt)
        total = term if total is None else total + term
    return total / total_w


def loop_gate_stats(model):
    """Return {band_name: [alpha_1, ..., alpha_{r-1}]} for every LoopedBand submodule in model."""
    stats = {}
    for name, m in model.named_modules():
        if isinstance(m, LoopedBand):
            stats[name or "root"] = [round(float(a), 6) for a in m.gates.detach()]
    return stats


def wrap_model_band(model, start, end, max_loops=2, loop_lora_rank=0):
    """Replace decoder layers[start:end+1] with a single LoopedBand (bit-exact identity at init)."""
    base = getattr(model, "base_model", model)
    base = getattr(base, "model", base)
    inner = getattr(base, "model", base)
    layers = getattr(inner, "layers", None)
    if layers is None or not isinstance(layers, nn.ModuleList):
        raise ValueError("model has no nn.ModuleList at .model.layers")
    if start < 0 or end >= len(layers) or start > end:
        raise ValueError(f"invalid loop band {start}-{end} for {len(layers)} layers")
    hidden = getattr(getattr(model, "config", None), "hidden_size", None)
    sub = nn.ModuleList([layers[i] for i in range(start, end + 1)])
    band = LoopedBand(sub, max_loops=max_loops, gate_init=0.0, loop_lora_rank=loop_lora_rank, hidden_size=hidden)
    inner.layers = nn.ModuleList([layers[i] for i in range(0, start)] + [band] + [layers[i] for i in range(end + 1, len(layers))])
    return band
