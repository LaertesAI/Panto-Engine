"""Online guard projection: train a LoRA while keeping its change out of the output subspace a guard adapter uses.

Why: in the lab, scaling a LoRA to 0.7 gained 5.4 points on BFCL but lost 19.3 points on the dev9 guard set. Sleep
cycles must not overwrite what the released champion adapter learned. panto.surgery.orthogonal_project does this after
training (post-hoc OPLoRA); GuardProjector does it during training, so the optimizer spends its steps on directions
that are allowed.

Usage (panto train --guard-project DIR [--guard-k 4] [--guard-strength 1.0], or PANTO_GUARD_PROJECT=DIR):

    gp = GuardProjector(model, guard_dir="cache/r9/adapter", k=4, strength=1.0)
    loss.backward()
    gp.apply()                 # project the gradients, before clipping and before opt.step()
    opt.step()
    gp.after_step(opt)         # exact correction of the parameters after the step (needed for Adam, see below)

Math. One LoRA module changes the base weight by delta = s * B @ A with B [out, r], A [r, in]. Ug [out, k] holds the
top-k left singular vectors of the guard adapter's delta for the same module (weightmap.guard_bases), orthonormal.

* Left / output side (protected). Every column of delta is a combination of the columns of B, so
  Ug^T delta = s * (Ug^T B) @ A. If Ug^T B = 0, the delta writes nothing into the guarded output directions, whatever A
  is. The update of B along its gradient G_B is projected, G_B <- G_B - strength * Ug (Ug^T G_B); with strength 1 an
  SGD step leaves Ug^T B unchanged, so a fresh adapter (PEFT starts with B = 0) or one cleaned once with
  project_weights() keeps Ug^T delta = 0 for the whole run. A's gradient needs no change in that case: anything A
  does is multiplied by a B that has no guard component. This is why projecting B's gradient is enough for the column
  space (the left singular subspace) of B @ A.
* Adam. AdamW divides every entry by its own sqrt(v); this elementwise rescaling does not commute with the projection,
  so a projected gradient can still give an update with a guard component (weight decay too). after_step() therefore
  removes the guard component that the step added: B <- B - strength * Ug (Ug^T B - P0), P0 = Ug^T B at the anchor
  (0 for a fresh or cleaned adapter). With strength 1 this is exact for any optimizer.
* Continuing from an adapter that already uses the guard directions (P0 != 0, e.g. continuing the champion itself):
  Ug^T delta = s * P0 @ A then changes whenever A changes. With protect_a=True, A's gradient (and step) is projected
  away from the row space of P0 (Q = orthonormal basis of that row space, [r, q]): A <- A - Q (Q^T A - Q^T A0), so
  P0 @ A, and with it the guarded part of delta, stays fixed. If q = r (k >= r and P0 full rank) A is frozen.

Not protected:
* The input / right side. Ug only constrains which output directions delta writes into. The new delta may still read
  from the same input directions as the guard (the guard's right singular vectors V) and send them into other output
  directions, so inputs the guard reacts to can get additional responses.
* Directions of the guard beyond its top k, and modules the guard adapter does not have (or whose shapes differ).
* Effects through the network: a change in layer l changes the hidden states that every later layer (and its guard
  directions) sees, so behaviour on guard data can still move even when every module has Ug^T delta = 0.
* With strength < 1 the projection is partial and the guard component can grow over the steps.

Measured (CPU toy, 3-block MLP, r=8, task A then task B from A's adapter, 5 seeds, 01.12.2026): the guarded part of
A's delta stayed fixed (relative drift 0.000 against 0.80 without projection), but task-A MSE after B was NOT lower
(8.97 +- 6.22 with k=4, strength 1 against 8.65 +- 6.32 without), and task B learned worse (0.278 against 0.174).
Keeping the guard subspace fixed is not the same as keeping the guard's behaviour; check the guard set, not only the
weight map's guard metric.
"""
import os

from .weightmap import GUARD_K, guard_bases, lora_modules, lowrank_svd

ENV = "PANTO_GUARD_PROJECT"


def guard_uv_bases(guard_dir, k=GUARD_K, device="cpu"):
    """Top-k left (Ug [out, k]) and right (Vg [in, k]) singular vectors per module of a saved PEFT adapter."""
    import json
    from safetensors.torch import load_file
    sd = load_file(os.path.join(guard_dir, "adapter_model.safetensors"), device=str(device))
    with open(os.path.join(guard_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    scale = cfg.get("lora_alpha", 1) / max(1, cfg.get("r", 1))
    pairs = {}
    for name, t in sd.items():
        if ".lora_A." in name or ".lora_B." in name:
            base = name.split(".lora_")[0]
            pairs.setdefault(base, {})["A" if ".lora_A." in name else "B"] = t
    out_u, out_v = {}, {}
    for base, ab in pairs.items():
        if "A" in ab and "B" in ab:
            parts = base.split(".")
            layer = next((int(b) for a, b in zip(parts, parts[1:]) if a == "layers" and b.isdigit()), None)
            key = f"L{layer}.{parts[-1]}" if layer is not None else base
            U, _, V = lowrank_svd(ab["B"], ab["A"], scale)
            out_u[key] = U[:, :k].contiguous()
            out_v[key] = V[:, :k].contiguous()
    return out_u, out_v


def collect_activation_bases(model, forward_fn, k=8, adapter="default", token_mask_fn=None):
    """Paper 100: collect top-k right singular vectors of actual module inputs during forward_fn(model).
    token_mask_fn: optional callable(x_tensor) -> 2D [N_selected, d] tensor to filter e.g. decision-token positions.
    """
    import torch
    acts = {}
    hooks = []
    for name, m in model.named_modules():
        la = getattr(m, "lora_A", None)
        if la is None or adapter not in la:
            continue
        parts = name.split(".")
        layer = next((int(b) for a, b in zip(parts, parts[1:]) if a == "layers" and b.isdigit()), None)
        key = f"L{layer}.{parts[-1]}" if layer is not None else name

        def _hook(mod, inp, out, key=key):
            x = inp[0].detach().float()
            x = token_mask_fn(x) if token_mask_fn is not None else x.reshape(-1, x.shape[-1])
            if x.numel() > 0:
                acts.setdefault(key, []).append(x.cpu())

        hooks.append(m.register_forward_hook(_hook))
    try:
        with torch.no_grad():
            forward_fn(model)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for key, chunks in acts.items():
        X = torch.cat(chunks, dim=0)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        out[key] = Vh[:k].T.contiguous()
    return out


def save_activation_bases(bases, path):
    """Save {key: Vg [in, k]} activation bases to a .pt file (typically 2-8 MB)."""
    import torch
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({k: v.detach().cpu().float() for k, v in bases.items()}, path)
    return path


def load_activation_bases(path, device="cpu"):
    import torch
    sd = torch.load(path, map_location=device, weights_only=True)
    return {k: v.float() for k, v in sd.items()}


def subspace_overlap(bases_a, bases_b):
    """Diagnostic: mean normalized overlap (1/min(ka,kb)) * ||Va^T Vb||_F^2 across shared modules.
    < 0.3 means tasks separate cleanly (low trade-off); > 0.8 means projection will restrict new learning.
    """
    import torch
    per_mod = {}
    for k in bases_a:
        if k not in bases_b:
            continue
        va, vb = _orthonormal(bases_a[k]), _orthonormal(bases_b[k])
        if va.shape[0] != vb.shape[0] or va.shape[1] == 0 or vb.shape[1] == 0:
            continue
        denom = float(min(va.shape[1], vb.shape[1]))
        per_mod[k] = round(float((va.T @ vb).pow(2).sum()) / denom, 4)
    mean = round(sum(per_mod.values()) / len(per_mod), 4) if per_mod else 0.0
    return dict(mean=mean, modules=len(per_mod), per_module=per_mod)


def _orthonormal(U, tol=1e-6):
    """Orthonormal basis of the column span of U (drops dependent columns)."""
    import torch
    U = U.detach().float()
    if U.numel() == 0 or U.shape[1] == 0:
        return U
    q, r = torch.linalg.qr(U, mode="reduced")
    d = r.diagonal().abs()
    keep = d > tol * max(1.0, float(d.max()))
    return q[:, keep].contiguous()


def _rowspace(P, tol=1e-6):
    """Orthonormal basis [r, q] of the row space of P [k, r]; None if P is (numerically) zero."""
    import torch
    if P.numel() == 0:
        return None
    _, S, Vh = torch.linalg.svd(P.float(), full_matrices=False)
    if float(S.max()) <= tol:
        return None
    keep = S > max(tol, 1e-6 * float(S.max()))
    return Vh[keep].T.contiguous()


def same_dir(a, b):
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class GuardProjector:
    """Keeps the LoRA change of model out of the top-k left singular subspace of a guard adapter (see module doc).

    model       PEFT model (or anything with lora_A / lora_B ModuleDicts, see weightmap.lora_modules)
    guard_dir   saved PEFT adapter folder (adapter_model.safetensors + adapter_config.json), or
    bases       {key: Ug [out, >=k]} keyed like weightmap.lora_modules ("L<layer>.<module>")
    k           guarded directions per module
    strength    1.0 removes the guard component completely, 0.5 half of it per step, 0 turns the projector off
    project_weights  remove the guard component of every B once at the start (B <- B - Ug Ug^T B)
    protect_a   also project A when B already has a guard component (continuing from a guard-like adapter)
    opt         optimizer, only needed with project_weights=True and PinnedOffloadAdamW (CPU master copies)
    """

    def __init__(self, model, guard_dir=None, bases=None, right_bases=None, k=GUARD_K, strength=1.0, adapter="default",
                 project_weights=False, protect_a=True, opt=None, side="left"):
        if side not in ("left", "right", "both"):
            raise ValueError(f"side must be left, right or both, got {side!r}")
        if bases is None and right_bases is None and not guard_dir:
            raise ValueError("GuardProjector needs guard_dir, bases, or right_bases")
        self.k, self.strength, self.protect_a, self.side = int(k), float(strength), bool(protect_a), side
        self.guard_dir = guard_dir
        mods = lora_modules(model, adapter)
        if not mods:
            raise ValueError("no LoRA modules found: guard projection needs a PEFT model")
        if guard_dir and (bases is None or (side in ("right", "both") and right_bases is None)):
            ub, vb = guard_uv_bases(guard_dir, k=self.k, device="cpu")
            if bases is None and side in ("left", "both"):
                bases = ub
            if right_bases is None and side in ("right", "both"):
                right_bases = vb
        bases = bases or {}
        right_bases = right_bases or {}
        self.bases, self.right_bases, self.mods, self.skipped = {}, {}, {}, []
        for key, (A, B, sc) in mods.items():
            Ug = Vg = None
            if side in ("left", "both"):
                U = bases.get(key)
                if U is not None and U.shape[0] == B.shape[0]:
                    Ug = _orthonormal(U[:, :self.k]).to(B.device)
                    if Ug.shape[1] == 0:
                        Ug = None
            if side in ("right", "both"):
                V = right_bases.get(key)
                if V is not None and V.shape[0] == A.shape[1]:
                    Vg = _orthonormal(V[:, :self.k]).to(A.device)
                    if Vg.shape[1] == 0:
                        Vg = None
            if Ug is None and Vg is None:
                self.skipped.append(key)
                continue
            if Ug is not None:
                self.bases[key] = Ug
            if Vg is not None:
                self.right_bases[key] = Vg
            self.mods[key] = dict(A=A, B=B, Ug=Ug, Vg=Vg)
        if not self.mods:
            raise ValueError("the guard adapter shares no LoRA module (same name and shape) with the model")
        if project_weights:
            self.project_weights(opt)
        else:
            self.reanchor()

    # ---------------- anchors ----------------
    def reanchor(self):
        """Stores P0 = Ug^T B (left), R0 = A Vg (right), and cross-factor protections Q / Qr."""
        import torch
        with torch.no_grad():
            for m in self.mods.values():
                Bf = m["B"].detach().float()
                Af = m["A"].detach().float()
                Ug, Vg = m["Ug"], m["Vg"]
                if Ug is not None:
                    P0 = Ug.T @ Bf
                    tol = 1e-5 * float(Bf.norm()) + 1e-12
                    if float(P0.abs().max()) <= tol:
                        P0 = torch.zeros_like(P0)
                    m["P0"] = P0
                    Q = _rowspace(P0, tol) if self.protect_a else None
                    m["Q"] = Q
                    m["QA0"] = None if Q is None else Q.T @ Af
                else:
                    m["P0"] = m["Q"] = m["QA0"] = None
                if Vg is not None:
                    R0 = Af @ Vg                                       # [r, k]
                    tol_a = 1e-5 * float(Af.norm()) + 1e-12
                    if float(R0.abs().max()) <= tol_a:
                        R0 = torch.zeros_like(R0)
                    m["R0"] = R0
                    Qr = _rowspace(R0.T, tol_a) if self.protect_a else None   # col space of R0 [r, q]
                    m["Qr"] = Qr
                    m["BQr0"] = None if Qr is None else Bf @ Qr
                else:
                    m["R0"] = m["Qr"] = m["BQr0"] = None

    @staticmethod
    def _mirrors(opt):
        """{id(gpu param): cpu master param} for PinnedOffloadAdamW, {} for normal optimizers."""
        if opt is None or not hasattr(opt, "gpu_params") or not hasattr(opt, "cpu_params"):
            return {}
        return {id(g): c for g, c in zip(opt.gpu_params, opt.cpu_params)}

    def _edit(self, p, fn, mirrors):
        """Applies fn(tensor) -> correction (same shape, float) in place to p and to its CPU master copy."""
        import torch
        c = mirrors.get(id(p))
        if c is not None:
            if p.is_cuda:
                torch.cuda.current_stream(p.device).synchronize()   # the offload step copies cpu -> gpu non_blocking
            c.data.sub_(fn(c.data.float()).to(c.dtype))
            p.data.copy_(c.data.to(device=p.device, dtype=p.dtype))
        else:
            p.data.sub_(fn(p.data.float()).to(p.dtype))

    def project_weights(self, opt=None):
        """Removes the existing guard component (left B <- B - Ug Ug^T B, right A <- A - (A Vg) Vg^T)."""
        import torch
        mirrors = self._mirrors(opt)
        with torch.no_grad():
            for m in self.mods.values():
                Ug, Vg = m["Ug"], m["Vg"]
                if Ug is not None:
                    self._edit(m["B"], lambda X, Ug=Ug: Ug.to(X.device) @ (Ug.to(X.device).T @ X), mirrors)
                if Vg is not None:
                    self._edit(m["A"], lambda X, Vg=Vg: (X @ Vg.to(X.device)) @ Vg.to(X.device).T, mirrors)
        self.reanchor()

    # ---------------- per step ----------------
    def apply(self):
        """Projects the gradients in place. Call after backward, before clipping and before opt.step()."""
        import torch
        s = self.strength
        if s == 0:
            return
        with torch.no_grad():
            for m in self.mods.values():
                B, A, Ug, Vg = m["B"], m["A"], m["Ug"], m["Vg"]
                if Ug is not None and B.grad is not None:
                    g = B.grad.float()
                    B.grad.sub_((s * (Ug @ (Ug.T @ g))).to(B.grad.dtype))
                Q = m.get("Q")
                if Q is not None and A.grad is not None:
                    g = A.grad.float()
                    A.grad.sub_((s * (Q @ (Q.T @ g))).to(A.grad.dtype))
                if Vg is not None and A.grad is not None:
                    g = A.grad.float()
                    A.grad.sub_((s * ((g @ Vg) @ Vg.T)).to(A.grad.dtype))
                Qr = m.get("Qr")
                if Qr is not None and B.grad is not None:
                    g = B.grad.float()
                    B.grad.sub_((s * ((g @ Qr) @ Qr.T)).to(B.grad.dtype))

    def after_step(self, opt=None):
        """Removes what the optimizer step added to the guard component (Adam, weight decay). Call after opt.step()."""
        import torch
        s = self.strength
        if s == 0:
            return
        mirrors = self._mirrors(opt)
        with torch.no_grad():
            for m in self.mods.values():
                Ug, Vg = m["Ug"], m["Vg"]
                if Ug is not None:
                    P0 = m["P0"]
                    self._edit(m["B"], lambda X, Ug=Ug, P0=P0: s * (Ug.to(X.device) @ (Ug.to(X.device).T @ X - P0.to(X.device))),
                               mirrors)
                Q = m.get("Q")
                if Q is not None:
                    QA0 = m["QA0"]
                    self._edit(m["A"], lambda X, Q=Q, QA0=QA0: s * (Q.to(X.device) @ (Q.to(X.device).T @ X - QA0.to(X.device))),
                               mirrors)
                if Vg is not None:
                    R0 = m["R0"]
                    self._edit(m["A"], lambda X, Vg=Vg, R0=R0: s * ((X @ Vg.to(X.device) - R0.to(X.device)) @ Vg.to(X.device).T),
                               mirrors)
                Qr = m.get("Qr")
                if Qr is not None:
                    BQr0 = m["BQr0"]
                    self._edit(m["B"], lambda X, Qr=Qr, BQr0=BQr0: s * ((X @ Qr.to(X.device) - BQr0.to(X.device)) @ Qr.to(X.device).T),
                               mirrors)

    # ---------------- diagnostics ----------------
    def overlap(self, delta_from=None):
        """{key: share of ||B A||^2 inside Ug (or Vg if right-only)}."""
        import torch
        out = {}
        with torch.no_grad():
            for key, m in self.mods.items():
                D = m["B"].detach().float() @ m["A"].detach().float()
                if delta_from and key in delta_from:
                    A0, B0 = delta_from[key]
                    D = D - B0.float() @ A0.float()
                tot = float(D.pow(2).sum())
                if tot <= 0:
                    out[key] = 0.0
                elif m["Ug"] is not None:
                    out[key] = float((m["Ug"].T @ D).pow(2).sum()) / tot
                else:
                    out[key] = float((D @ m["Vg"]).pow(2).sum()) / tot
        return out

    def describe(self):
        return dict(guard_dir=self.guard_dir, side=self.side, k=self.k, strength=self.strength, modules=len(self.mods),
                    skipped=len(self.skipped), protect_a=self.protect_a,
                    anchored=sum(1 for m in self.mods.values() if (m["P0"] is not None and float(m["P0"].abs().max()) > 0)
                                 or (m["R0"] is not None and float(m["R0"].abs().max()) > 0)),
                    a_protected=sum(1 for m in self.mods.values() if m.get("Q") is not None or m.get("Qr") is not None))
