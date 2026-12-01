"""Panto-Training-Next & Looped-Nostos (Papers 107 & 109):

1. Entropy-based Curriculum Bifurcation (`bifurcate_by_entropy`):
   Splits training rows into an Anchor set (low-entropy, already mastered — keep via KL anchor)
   and a Boundary set (high-entropy decision boundary — focus LoRA capacity & contrastive loss).

2. Reference-Free Tool-Abstention Margin Loss (`abstention_margin_loss`, SimPO/ORPO-style):
   Directly widens the length-normalized log-probability margin between the preferred response
   (e.g., `none: missing required argument` or the correct `<tool_call>`) and a dispreferred
   response (e.g., hallucinated `<tool_call>` on an irrelevant request), without needing a
   separate reference model in VRAM.

3. Adaptive Loop Halting (`AdaptiveLoopHalting`, Paper 107):
   Evaluates per-loop normalized Shannon entropy and top-1/top-2 logit margin so a LoopedBand
   exits after loop 1 on routine calls and spends full loop depth only on ambiguous tool chains.
"""
import math

import torch
import torch.nn.functional as F


def sequence_entropy(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean token-level normalized Shannon entropy in [0, 1] per batch row.

    Args:
        logits: [B, T, V] raw logits.
        mask: optional [B, T] float/bool mask selecting target tokens (all tokens if None).
    Returns:
        [B] tensor of normalized entropies in [0, 1].
    """
    if logits.ndim != 3:
        raise ValueError(f"expected [B, T, V] logits, got {tuple(logits.shape)}")
    vocab = logits.shape[-1]
    if vocab <= 1:
        return torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    log_p = F.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum(dim=-1) / math.log(vocab)  # [B, T] in [0, 1]
    if mask is None:
        return ent.mean(dim=-1).clamp(0.0, 1.0)
    m = mask.to(dtype=torch.float32, device=logits.device)
    denom = m.sum(dim=-1).clamp(min=1.0)
    return ((ent * m).sum(dim=-1) / denom).clamp(0.0, 1.0)


def bifurcate_by_entropy(rows: list[dict], entropies: list[float], boundary_frac: float = 0.35,
                         min_boundary_entropy: float = 0.0) -> dict:
    """Splits rows into `anchor` (mastered, low-entropy) and `boundary` (uncertain, high-entropy).

    Marks each returned row copy with `_curriculum` (`"anchor"` or `"boundary"`) and `_entropy`.
    Boundary rows receive full CE + optional contrastive updates; anchor rows can be trained with
    KL anchor weight to prevent catastrophic forgetting.
    """
    if len(rows) != len(entropies):
        raise ValueError(f"rows ({len(rows)}) and entropies ({len(entropies)}) must have equal length")
    if not rows:
        return {"anchor": [], "boundary": [], "threshold": 0.0}
    frac = max(0.0, min(1.0, float(boundary_frac)))
    indexed = sorted(enumerate(entropies), key=lambda x: x[1], reverse=True)
    n_bound = max(1, round(len(rows) * frac)) if frac > 0.0 else 0
    bound_indices = {
        idx for idx, ent in indexed[:n_bound]
        if float(ent) >= min_boundary_entropy
    }
    threshold = float(indexed[min(n_bound - 1, len(indexed) - 1)][1]) if n_bound > 0 else float("inf")
    anchor, boundary = [], []
    for i, (r, e) in enumerate(zip(rows, entropies)):
        item = dict(r, _entropy=round(float(e), 6))
        if i in bound_indices:
            item["_curriculum"] = "boundary"
            boundary.append(item)
        else:
            item["_curriculum"] = "anchor"
            anchor.append(item)
    return {"anchor": anchor, "boundary": boundary, "threshold": round(threshold, 6)}


def avg_logprob(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Length-normalized average log-probability of target tokens per row.

    Args:
        logits: [B, T, V]
        labels: [B, T] integer token ids (ignored where mask == 0 or labels < 0)
        mask: optional [B, T] bool/float mask
    Returns:
        [B] tensor of mean log-probabilities (<= 0).
    """
    log_p = F.log_softmax(logits.float(), dim=-1)
    valid = (labels >= 0) if mask is None else (mask.bool() & (labels >= 0))
    safe_labels = labels.clamp(min=0)
    tok_lp = log_p.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp * valid.to(tok_lp.dtype)
    denom = valid.to(tok_lp.dtype).sum(dim=-1).clamp(min=1.0)
    return tok_lp.sum(dim=-1) / denom


def abstention_margin_loss(pos_logits: torch.Tensor, pos_labels: torch.Tensor,
                           neg_logits: torch.Tensor, neg_labels: torch.Tensor,
                           pos_mask: torch.Tensor | None = None, neg_mask: torch.Tensor | None = None,
                           beta: float = 2.0, gamma: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Reference-free SimPO-style margin loss for strict tool-calling vs abstention (Paper 109).

    L = -log sigmoid( beta * (avg_logp(y_pos) - avg_logp(y_neg)) - gamma )

    Encourages the student to assign strictly higher length-normalized log-probability to the
    preferred answer (e.g. `none` when a required arg is missing, or the exact `<tool_call>` when
    valid) over the dispreferred answer, with target margin `gamma / beta` and zero reference-model VRAM.
    """
    lp_pos = avg_logprob(pos_logits, pos_labels, pos_mask)
    lp_neg = avg_logprob(neg_logits, neg_labels, neg_mask)
    margin = lp_pos - lp_neg
    loss = -F.logsigmoid(beta * margin - gamma).mean()
    metrics = {
        "loss": round(float(loss.detach()), 6),
        "mean_margin": round(float(margin.detach().mean()), 6),
        "pos_beats_neg_frac": round(float((margin > 0).float().mean().detach()), 4),
    }
    return loss, metrics


class AdaptiveLoopHalting:
    """Inference-time early-exit controller for LoopedBand (Paper 107).

    Stops looping as soon as normalized entropy <= `entropy_threshold` AND top-1/top-2 probability
    margin >= `min_margin` (after at least `min_loops` passes), up to `max_loops`.
    """

    def __init__(self, min_loops: int = 1, max_loops: int = 4,
                 entropy_threshold: float = 0.25, min_margin: float = 0.35):
        if min_loops < 1 or max_loops < min_loops:
            raise ValueError("require 1 <= min_loops <= max_loops")
        self.min_loops = int(min_loops)
        self.max_loops = int(max_loops)
        self.entropy_threshold = float(entropy_threshold)
        self.min_margin = float(min_margin)

    @torch.no_grad()
    def should_halt(self, logits: torch.Tensor, loop_idx: int) -> tuple[bool, dict]:
        """Evaluates halting on the decision-token logits `[V]` or `[1, V]` at 1-based `loop_idx`."""
        vec = logits.detach().float().reshape(-1)
        if vec.numel() <= 1:
            return True, {"loop": loop_idx, "entropy": 0.0, "margin": 1.0, "halted": True}
        probs = F.softmax(vec, dim=-1)
        log_p = F.log_softmax(vec, dim=-1)
        norm_ent = float((-(probs * log_p).sum() / math.log(vec.numel())).clamp(0.0, 1.0))
        top2 = torch.topk(probs, k=2).values
        margin = float((top2[0] - top2[1]).clamp(0.0, 1.0))
        confident = norm_ent <= self.entropy_threshold and margin >= self.min_margin
        halted = (loop_idx >= self.max_loops) or (loop_idx >= self.min_loops and confident)
        return halted, {
            "loop": loop_idx,
            "entropy": round(norm_ent, 6),
            "margin": round(margin, 6),
            "confident": confident,
            "halted": halted,
        }
