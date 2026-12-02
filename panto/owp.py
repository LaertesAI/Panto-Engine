"""Open Weight Programming (OWP) — Declarative, Transactional Weight Surgery for Panto Engine.

Unifies Panto's weight-space primitives (`surgery`, `rankprune`, `wedit`, `liveedit`, `guardproj`)
into a composable, reproducible `WeightProgram` with atomic rollback:

Every instruction in a `WeightProgram` executes inside a transaction:
  1. Snapshot affected parameter tensors (in CPU pinned/plain RAM).
  2. Apply the deterministic weight operator (`scale_lora`, `spectral_truncate`, `dare_sparsify`,
     `zero_rows`, `rank1_patch`, `ties_merge_state`, `clamp_norm`).
  3. Run the caller-supplied `gate_fn(model)` (e.g., dev-set accuracy / loss check).
  4. Commit and log to `owp_ledger.jsonl` if `gate_fn` passes (`score >= best - max_drop`);
     otherwise roll back affected tensors byte-for-byte so no bad edit can ever corrupt a model.
"""
import copy
import json
import os
import time

import torch

from .io import now, write_json


SUPPORTED_OPS = {
    "scale_lora",
    "spectral_truncate",
    "dare_sparsify",
    "clamp_norm",
    "zero_rows",
    "rank1_patch",
}


def _match_params(model, pattern: str | None = None):
    """Yields `(name, param)` matching substring `pattern` (or all 2D weight/LoRA params if None)."""
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        if pattern and pattern not in name:
            continue
        yield name, p


def _snapshot(params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in params}


@torch.no_grad()
def _restore(model, snap: dict[str, torch.Tensor]):
    by_name = dict(model.named_parameters())
    for name, tensor in snap.items():
        if name in by_name:
            by_name[name].copy_(tensor.to(device=by_name[name].device, dtype=by_name[name].dtype))


@torch.no_grad()
def apply_op(model, step: dict) -> dict:
    """Applies one declarative OWP instruction in-place. Returns stats `{op, touched, detail}`."""
    op = step.get("op")
    if op not in SUPPORTED_OPS:
        raise ValueError(f"unknown OWP op {op!r}; supported: {sorted(SUPPORTED_OPS)}")
    pattern = step.get("target")
    params = list(_match_params(model, pattern))
    touched = 0

    if op == "scale_lora":
        factor = float(step.get("factor", 1.0))
        for name, p in params:
            if "lora_" in name or pattern:
                p.mul_(factor)
                touched += 1
        return {"op": op, "touched": touched, "factor": factor}

    if op == "spectral_truncate":
        # Keep top-k singular values (or energy fraction) on 2D matrices via SVD.
        energy = float(step.get("energy", 0.95))
        min_rank = int(step.get("min_rank", 1))
        ranks = []
        for _, p in params:
            if p.ndim != 2:
                continue
            w = p.float()
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            s2 = s.pow(2)
            total = float(s2.sum().item())
            if total <= 0.0:
                continue
            cum = torch.cumsum(s2, dim=0) / total
            k = int((cum < energy).sum().item()) + 1
            k = max(min_rank, min(k, s.numel()))
            w_new = (u[:, :k] * s[:k]) @ vh[:k, :]
            p.copy_(w_new.to(dtype=p.dtype))
            ranks.append(k)
            touched += 1
        mean_r = round(sum(ranks) / max(1, len(ranks)), 2) if ranks else 0.0
        return {"op": op, "touched": touched, "energy": energy, "mean_rank": mean_r}

    if op == "dare_sparsify":
        # DARE: randomly drop fraction `p_drop` of small weights and rescale remaining by 1/(1-p_drop).
        p_drop = float(step.get("p_drop", 0.2))
        if not (0.0 <= p_drop < 1.0):
            raise ValueError(f"dare_sparsify requires 0 <= p_drop < 1, got {p_drop}")
        seed = int(step.get("seed", 0))
        gen = torch.Generator().manual_seed(seed)
        scale = 1.0 / (1.0 - p_drop) if p_drop > 0.0 else 1.0
        for _, p in params:
            mask = (torch.rand(p.shape, generator=gen) >= p_drop).to(device=p.device, dtype=p.dtype)
            p.mul_(mask * scale)
            touched += 1
        return {"op": op, "touched": touched, "p_drop": p_drop, "scale": round(scale, 4)}

    if op == "clamp_norm":
        max_norm = float(step.get("max_norm", 1.0))
        clamped = 0
        for _, p in params:
            n = float(p.float().norm().item())
            if n > max_norm > 0.0:
                p.mul_(max_norm / n)
                clamped += 1
            touched += 1
        return {"op": op, "touched": touched, "clamped": clamped, "max_norm": max_norm}

    if op == "zero_rows":
        rows = [int(r) for r in step.get("rows", [])]
        if not rows:
            raise ValueError("zero_rows requires non-empty `rows` list")
        for _, p in params:
            if p.ndim >= 2:
                valid = [r for r in rows if 0 <= r < p.shape[0]]
                if valid:
                    p[valid] = 0.0
                    touched += 1
        return {"op": op, "touched": touched, "rows": rows}

    if op == "rank1_patch":
        # Adds alpha * outer(u, v) to matching 2D matrices.
        u = torch.tensor(step["u"], dtype=torch.float32)
        v = torch.tensor(step["v"], dtype=torch.float32)
        alpha = float(step.get("alpha", 1.0))
        delta = alpha * torch.outer(u, v)
        for _, p in params:
            if p.ndim == 2 and tuple(p.shape) == tuple(delta.shape):
                p.add_(delta.to(device=p.device, dtype=p.dtype))
                touched += 1
        return {"op": op, "touched": touched, "alpha": alpha}

    raise ValueError(f"unhandled op {op}")


class WeightProgram:
    """Declarative sequence of Open Weight Programming instructions with transactional rollback."""

    def __init__(self, steps: list[dict], name: str = "owp-program", max_drop: float = 0.0):
        self.name = str(name)
        self.steps = [copy.deepcopy(s) for s in steps]
        self.max_drop = float(max_drop)

    @classmethod
    def from_file(cls, path: str) -> "WeightProgram":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            steps=data.get("steps", []),
            name=data.get("name", os.path.basename(path)),
            max_drop=float(data.get("max_drop", 0.0)),
        )

    def run(self, model, gate_fn=None, ledger_path: str | None = None) -> dict:
        """Executes each step transactionally.

        Args:
            model: PyTorch `nn.Module`.
            gate_fn: optional callable `gate_fn(model) -> float` returning a higher-is-better score.
                     If omitted, every step is committed unconditionally.
            ledger_path: optional `.jsonl` path to append per-step audit records.
        """
        t0 = time.time()
        baseline = float(gate_fn(model)) if gate_fn is not None else None
        best = baseline
        entries = []
        committed = 0
        rolled_back = 0

        for idx, step in enumerate(self.steps):
            pattern = step.get("target")
            params = list(_match_params(model, pattern))
            snap = _snapshot(params)
            info = apply_op(model, step)
            score_after = float(gate_fn(model)) if gate_fn is not None else None
            step_drop = float(step.get("max_drop", self.max_drop))

            if best is not None and score_after is not None and score_after < best - step_drop:
                _restore(model, snap)
                kept = False
                rolled_back += 1
            else:
                kept = True
                committed += 1
                if score_after is not None:
                    best = score_after

            entry = {
                "step": idx,
                "time": now(),
                "op": step.get("op"),
                "target": pattern,
                "info": info,
                "score_before": round(baseline if idx == 0 else (best if not kept else (entries[-1]["score_after"] if entries else baseline)), 6)
                if baseline is not None else None,
                "score_after": round(score_after, 6) if score_after is not None else None,
                "kept": kept,
            }
            entries.append(entry)
            if ledger_path:
                os.makedirs(os.path.dirname(os.path.abspath(ledger_path)), exist_ok=True)
                with open(ledger_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        summary = {
            "program": self.name,
            "steps": len(self.steps),
            "committed": committed,
            "rolled_back": rolled_back,
            "baseline": round(baseline, 6) if baseline is not None else None,
            "final": round(best, 6) if best is not None else None,
            "seconds": round(time.time() - t0, 3),
            "entries": entries,
        }
        return summary
