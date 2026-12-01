"""Nostos-Speculative-Drafting (Paper 111):

Lossless speculative decoding verification and entropy-adaptive draft horizon control so a tiny
0.6B Nostos model (optionally vocab-pruned via `panto.distill`) can draft tokens for a larger
7B-14B target model (e.g. Telemach-7B) while mathematically preserving the target model's exact
output distribution.

Primitives:
  - `verify_draft_tokens`: exact Leviathan/Chen rejection-sampling verifier. For each draft token
    `x_i` proposed with probability `q_i(x_i)` and verified by the target model with `p_i(x_i)`,
    accepts with probability `min(1, p_i(x_i) / q_i(x_i))`. On first rejection, resamples one
    correction token from `norm(max(0, p_i - q_i))`. When all `gamma` draft tokens are accepted,
    samples one bonus token from `p_{gamma+1}`, yielding up to `gamma + 1` tokens in one target
    forward pass.
  - `project_pruned_draft_probs`: maps a vocab-pruned drafter's probability distribution `[K, V_sub]`
    onto the full target vocabulary `[K, V_full]` using `vocab_map` from `panto.distill`.
  - `AdaptiveDraftController`: adjusts draft length `gamma in [min_gamma, max_gamma]` online from
    EMA acceptance rate and drafter entropy (long drafts on deterministic JSON schemas / boilerplate,
    short drafts on high-entropy logic).
"""
import math

import torch
import torch.nn.functional as F


def project_pruned_draft_probs(draft_probs: torch.Tensor, pruned_to_orig: list[int],
                               full_vocab_size: int) -> torch.Tensor:
    """Projects probabilities `[K, V_sub]` from a vocab-pruned drafter into `[K, V_full]`."""
    if draft_probs.ndim != 2:
        raise ValueError(f"expected [K, V_sub] draft_probs, got {tuple(draft_probs.shape)}")
    k, v_sub = draft_probs.shape
    if len(pruned_to_orig) != v_sub:
        raise ValueError(f"pruned_to_orig length ({len(pruned_to_orig)}) != V_sub ({v_sub})")
    out = torch.zeros((k, full_vocab_size), dtype=draft_probs.dtype, device=draft_probs.device)
    idx = torch.tensor(pruned_to_orig, dtype=torch.long, device=draft_probs.device).unsqueeze(0).expand(k, -1)
    out.scatter_(1, idx, draft_probs)
    return out


@torch.no_grad()
def verify_draft_tokens(draft_ids: list[int], draft_probs: torch.Tensor, target_probs: torch.Tensor,
                        generator: torch.Generator | None = None) -> tuple[list[int], int]:
    """Exact lossless speculative rejection-sampling verification.

    Args:
        draft_ids: list of `gamma` drafted token IDs.
        draft_probs: `[gamma, V]` probability distributions `q_1..q_gamma` from the drafter.
        target_probs: `[gamma + 1, V]` probability distributions `p_1..p_{gamma+1}` from the target
            model (where `p_{gamma+1}` is the bonus distribution when all `gamma` drafts pass).
        generator: optional `torch.Generator` for deterministic sampling.

    Returns:
        `(emitted_tokens, n_accepted)` where `1 <= len(emitted_tokens) <= gamma + 1` and
        `0 <= n_accepted <= gamma`.
    """
    gamma = len(draft_ids)
    if gamma == 0:
        bonus = int(torch.multinomial(target_probs[0].float().clamp(min=0), 1, generator=generator).item())
        return [bonus], 0
    if draft_probs.shape[0] != gamma or target_probs.shape[0] != gamma + 1:
        raise ValueError(
            f"shape mismatch: gamma={gamma}, draft_probs={tuple(draft_probs.shape)}, target_probs={tuple(target_probs.shape)}"
        )

    dev = target_probs.device
    emitted: list[int] = []
    accepted = 0
    for i, tok in enumerate(draft_ids):
        p_i = target_probs[i].float()
        q_i = draft_probs[i].float()
        p_tok = float(p_i[tok].item())
        q_tok = float(q_i[tok].item())
        accept_prob = 1.0 if q_tok <= 0.0 and p_tok > 0.0 else (0.0 if q_tok <= 0.0 else min(1.0, p_tok / q_tok))
        u = float(torch.rand((), device=dev, generator=generator).item())
        if u <= accept_prob:
            emitted.append(int(tok))
            accepted += 1
        else:
            residual = (p_i - q_i).clamp(min=0.0)
            r_sum = float(residual.sum().item())
            dist = (residual / r_sum) if r_sum > 1e-12 else p_i.clamp(min=0.0)
            corr = int(torch.multinomial(dist, 1, generator=generator).item())
            emitted.append(corr)
            return emitted, accepted

    # All gamma drafts accepted -> sample one bonus token from p_{gamma+1}
    bonus_dist = target_probs[gamma].float().clamp(min=0.0)
    bonus = int(torch.multinomial(bonus_dist, 1, generator=generator).item())
    emitted.append(bonus)
    return emitted, accepted


class AdaptiveDraftController:
    """Online controller for speculative draft length `gamma` (Paper 111).

    Raises `gamma` when empirical acceptance rate is high and drafter entropy is low (e.g. JSON keys,
    boilerplate imports), and shrinks `gamma` immediately when entropy or rejections spike.
    """

    def __init__(self, init_gamma: int = 4, min_gamma: int = 1, max_gamma: int = 12,
                 ema_alpha: float = 0.3, high_accept: float = 0.75, low_accept: float = 0.40,
                 low_entropy: float = 0.25, high_entropy: float = 0.65):
        if min_gamma < 1 or max_gamma < min_gamma:
            raise ValueError("require 1 <= min_gamma <= max_gamma")
        self.gamma = max(min_gamma, min(max_gamma, int(init_gamma)))
        self.min_gamma = int(min_gamma)
        self.max_gamma = int(max_gamma)
        self.ema_alpha = float(ema_alpha)
        self.high_accept = float(high_accept)
        self.low_accept = float(low_accept)
        self.low_entropy = float(low_entropy)
        self.high_entropy = float(high_entropy)
        self.ema_accept = 0.6
        self.total_drafted = 0
        self.total_accepted = 0
        self.rounds = 0

    def observe(self, drafted: int, accepted: int, mean_draft_entropy: float | None = None) -> int:
        if drafted <= 0:
            return self.gamma
        rate = max(0.0, min(1.0, accepted / drafted))
        self.ema_accept = (1.0 - self.ema_alpha) * self.ema_accept + self.ema_alpha * rate
        self.total_drafted += drafted
        self.total_accepted += accepted
        self.rounds += 1

        ent = 0.0 if mean_draft_entropy is None else max(0.0, min(1.0, float(mean_draft_entropy)))
        if ent >= self.high_entropy or self.ema_accept < self.low_accept:
            self.gamma = max(self.min_gamma, self.gamma - 1)
        elif self.ema_accept >= self.high_accept and ent <= self.low_entropy:
            self.gamma = min(self.max_gamma, self.gamma + 1)
        return self.gamma

    def summary(self) -> dict:
        mean_acc = self.total_accepted / max(1, self.total_drafted)
        return {
            "gamma": self.gamma,
            "rounds": self.rounds,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "mean_acceptance_rate": round(mean_acc, 4),
            "ema_acceptance_rate": round(self.ema_accept, 4),
            "expected_tokens_per_step": round(1.0 + mean_acc * self.gamma, 2),
        }
