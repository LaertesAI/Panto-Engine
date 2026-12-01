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

from .weightmap import GUARD_K, guard_bases, lora_modules

ENV = "PANTO_GUARD_PROJECT"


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

    def __init__(self, model, guard_dir=None, bases=None, k=GUARD_K, strength=1.0, adapter="default",
                 project_weights=False, protect_a=True, opt=None):
        if bases is None and not guard_dir:
            raise ValueError("GuardProjector needs guard_dir or bases")
        self.k, self.strength, self.protect_a = int(k), float(strength), bool(protect_a)
        self.guard_dir = guard_dir
        mods = lora_modules(model, adapter)
        if not mods:
            raise ValueError("no LoRA modules found: guard projection needs a PEFT model")
        if bases is None:
            bases = guard_bases(guard_dir, k=self.k, device="cpu")
        self.bases, self.mods, self.skipped = {}, {}, []
        for key, (A, B, sc) in mods.items():
            U = bases.get(key)
            if U is None or U.shape[0] != B.shape[0]:
                self.skipped.append(key)
                continue
            Ug = _orthonormal(U[:, :self.k]).to(B.device)
            if Ug.shape[1] == 0:
                self.skipped.append(key)
                continue
            self.bases[key] = Ug
            self.mods[key] = dict(A=A, B=B, Ug=Ug)
        if not self.mods:
            raise ValueError("the guard adapter shares no LoRA module (same name and shape) with the model")
        if project_weights:
            self.project_weights(opt)
        else:
            self.reanchor()

    # ---------------- anchors ----------------
    def reanchor(self):
        """Stores P0 = Ug^T B (the guard component to keep) and, for protect_a, Q and Q^T A."""
        import torch
        with torch.no_grad():
            for m in self.mods.values():
                Ug = m["Ug"]
                Bf = m["B"].detach().float()
                P0 = Ug.T @ Bf
                tol = 1e-5 * float(Bf.norm()) + 1e-12        # float residue after project_weights counts as zero
                if float(P0.abs().max()) <= tol:
                    P0 = torch.zeros_like(P0)
                m["P0"] = P0
                Q = _rowspace(P0, tol) if self.protect_a else None
                m["Q"] = Q
                m["QA0"] = None if Q is None else Q.T @ m["A"].detach().float()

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
        """Removes the existing guard component of every B: B <- B - Ug Ug^T B. Re-anchors to P0 = 0."""
        import torch
        mirrors = self._mirrors(opt)
        with torch.no_grad():
            for m in self.mods.values():
                Ug = m["Ug"]
                self._edit(m["B"], lambda X, Ug=Ug: Ug.to(X.device) @ (Ug.to(X.device).T @ X), mirrors)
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
                B, A, Ug = m["B"], m["A"], m["Ug"]
                if B.grad is not None:
                    g = B.grad.float()
                    B.grad.sub_((s * (Ug @ (Ug.T @ g))).to(B.grad.dtype))
                Q = m.get("Q")
                if Q is not None and A.grad is not None:
                    g = A.grad.float()
                    A.grad.sub_((s * (Q @ (Q.T @ g))).to(A.grad.dtype))

    def after_step(self, opt=None):
        """Removes what the optimizer step added to the guard component (Adam, weight decay). Call after opt.step()."""
        import torch
        s = self.strength
        if s == 0:
            return
        mirrors = self._mirrors(opt)
        with torch.no_grad():
            for m in self.mods.values():
                Ug, P0 = m["Ug"], m["P0"]
                self._edit(m["B"], lambda X, Ug=Ug, P0=P0: s * (Ug.to(X.device) @ (Ug.to(X.device).T @ X - P0.to(X.device))),
                           mirrors)
                Q = m.get("Q")
                if Q is not None:
                    QA0 = m["QA0"]
                    self._edit(m["A"], lambda X, Q=Q, QA0=QA0: s * (Q.to(X.device) @ (Q.to(X.device).T @ X - QA0.to(X.device))),
                               mirrors)

    # ---------------- diagnostics ----------------
    def overlap(self, delta_from=None):
        """{key: share of ||B A||^2 inside Ug} (same number as the weight map's guard metric, scale cancels).
        delta_from: {key: (A0, B0)} to measure the change B A - B0 A0 since then instead of B A itself."""
        import torch
        out = {}
        with torch.no_grad():
            for key, m in self.mods.items():
                D = m["B"].detach().float() @ m["A"].detach().float()
                if delta_from and key in delta_from:
                    A0, B0 = delta_from[key]
                    D = D - B0.float() @ A0.float()
                tot = float(D.pow(2).sum())
                out[key] = float((m["Ug"].T @ D).pow(2).sum()) / tot if tot > 0 else 0.0
        return out

    def describe(self):
        return dict(guard_dir=self.guard_dir, k=self.k, strength=self.strength, modules=len(self.mods),
                    skipped=len(self.skipped), protect_a=self.protect_a,
                    anchored=sum(1 for m in self.mods.values() if float(m["P0"].abs().max()) > 0),
                    a_protected=sum(1 for m in self.mods.values() if m.get("Q") is not None))
