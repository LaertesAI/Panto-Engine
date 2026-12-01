"""Open-Weight Programming helpers for Panto: Spectral Surgery, OPLoRA projection, TIES-Merging, and DARE (Paper 98).

Supports PyTorch tensors in Panto-Engine runs and pure-Python nested lists for CPU-only verification.
"""
import math
import random


def _is_tensor(x):
    return hasattr(x, "detach") and hasattr(x, "shape")


def lora_svd(B, A):
    """Exact thin SVD of a rank-r LoRA update delta = B @ A in O(d * r^2) via QR factorization.
    B: [d_out, r], A: [r, d_in]. Returns (U, S, Vh) such that U @ diag(S) @ Vh == B @ A.
    """
    import torch
    qb, rb = torch.linalg.qr(B.float(), mode="reduced")
    qa, ra = torch.linalg.qr(A.float().T, mode="reduced")
    u_r, s, vh_r = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u_r, s, vh_r @ qa.T


def spectral_surgery(B, A, keep_energy=0.90, tail_scale=0.0):
    """Spectral Surgery (Paper 98): keeps singular modes of B @ A up to keep_energy of squared singular energy
    at scale 1.0, and scales remaining tail modes by tail_scale (default 0.0 = prune noisy tail).
    """
    import torch
    U, S, Vh = lora_svd(B, A)
    e = S.pow(2)
    tot = e.sum().clamp(min=1e-12)
    cum = torch.cumsum(e, dim=0) / tot
    keep = cum <= keep_energy
    if not keep.any():
        keep[0] = True
    # Include the first mode that crosses keep_energy
    first_over = int((~keep).nonzero(as_tuple=False)[0].item()) if (~keep).any() else -1
    if first_over >= 0:
        keep[first_over] = True
    s_new = torch.where(keep, S, S * tail_scale)
    return (U * s_new.unsqueeze(0)) @ Vh


def orthogonal_project(delta_new, delta_guard, rank_guard=4):
    """OPLoRA-style projection (Paper 98): removes components of delta_new along the top rank_guard left
    singular vectors of delta_guard so new skills do not overwrite guarded behaviour.
    """
    import torch
    U, _, _ = torch.linalg.svd(delta_guard.float(), full_matrices=False)
    Ug = U[:, :rank_guard]
    dn = delta_new.float()
    return dn - Ug @ (Ug.T @ dn)


def ties_merge(deltas, keep_frac=0.3, scales=None):
    """TIES-Merging: trim bottom (1 - keep_frac) by magnitude, resolve sign conflicts, disjoint mean."""
    if not deltas:
        raise ValueError("deltas must be non-empty")
    scales = scales or [1.0] * len(deltas)
    if _is_tensor(deltas[0]):
        import torch
        trimmed = []
        for d, sc in zip(deltas, scales):
            t = d.float() * sc
            k = max(1, int(t.numel() * keep_frac))
            thresh = torch.topk(t.abs().reshape(-1), k).values[-1]
            trimmed.append(torch.where(t.abs() >= thresh, t, torch.zeros_like(t)))
        stack = torch.stack(trimmed, dim=0)
        consensus = torch.where(stack.sum(dim=0) >= 0, 1.0, -1.0)
        agree = (stack != 0) & (torch.sign(stack) == consensus)
        denom = agree.sum(dim=0).clamp(min=1)
        return torch.where(agree, stack, torch.zeros_like(stack)).sum(dim=0) / denom

    # Pure-Python list fallback
    d1, d2 = len(deltas[0]), len(deltas[0][0])
    trimmed = []
    for D, sc in zip(deltas, scales):
        scaled = [[sc * D[i][j] for j in range(d2)] for i in range(d1)]
        mags = sorted((abs(scaled[i][j]) for i in range(d1) for j in range(d2)), reverse=True)
        thresh = mags[max(0, int(len(mags) * keep_frac) - 1)]
        trimmed.append([[scaled[i][j] if abs(scaled[i][j]) >= thresh else 0.0 for j in range(d2)] for i in range(d1)])
    out = [[0.0] * d2 for _ in range(d1)]
    for i in range(d1):
        for j in range(d2):
            tot = sum(T[i][j] for T in trimmed)
            sgn = 1.0 if tot >= 0 else -1.0
            vals = [T[i][j] for T in trimmed if T[i][j] != 0.0 and T[i][j] * sgn > 0]
            out[i][j] = sum(vals) / len(vals) if vals else 0.0
    return out


def dare_merge(deltas, drop_p=0.5, scales=None, seed=0):
    """DARE: randomly drop entries with probability drop_p and rescale survivors by 1 / (1 - drop_p)."""
    if not deltas:
        raise ValueError("deltas must be non-empty")
    scales = scales or [1.0] * len(deltas)
    inv = 1.0 / (1.0 - drop_p)
    if _is_tensor(deltas[0]):
        import torch
        g = torch.Generator(device=deltas[0].device).manual_seed(seed)
        acc = torch.zeros_like(deltas[0], dtype=torch.float32)
        for d, sc in zip(deltas, scales):
            mask = (torch.rand(d.shape, generator=g, device=d.device) >= drop_p).float()
            acc = acc + (d.float() * sc) * mask * inv
        return acc / len(deltas)

    rng = random.Random(seed)
    d1, d2 = len(deltas[0]), len(deltas[0][0])
    acc = [[0.0] * d2 for _ in range(d1)]
    for D, sc in zip(deltas, scales):
        for i in range(d1):
            for j in range(d2):
                if rng.random() >= drop_p:
                    acc[i][j] += sc * D[i][j] * inv
    n = len(deltas)
    return [[acc[i][j] / n for j in range(d2)] for i in range(d1)]
