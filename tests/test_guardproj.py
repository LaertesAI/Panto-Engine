"""Tests of panto.guardproj (online guard projection). CPU only; skipped without torch."""
import json
import os
import tempfile
import unittest

try:
    import torch
except ImportError:          # pragma: no cover
    torch = None


class _LoraLinear(torch.nn.Module if torch else object):
    def __init__(self, d_in, d_out, r, scale):
        super().__init__()
        self.base_layer = torch.nn.Linear(d_in, d_out, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(d_in, r, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, d_out, bias=False)})
        torch.nn.init.zeros_(self.lora_B["default"].weight)              # PEFT init: B = 0
        self.scaling = {"default": scale}

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](self.lora_A["default"](x))


class _Block(torch.nn.Module if torch else object):
    def __init__(self, d, r):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.up_proj = _LoraLinear(d, 2 * d, r, 2.0)
        self.mlp.down_proj = _LoraLinear(2 * d, d, r, 2.0)

    def forward(self, x):
        return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))


class _Toy(torch.nn.Module if torch else object):
    def __init__(self, d=16, r=4, n=2):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Block(d, r) for _ in range(n)])

    def forward(self, x):
        for b in self.model.layers:
            x = b(x)
        return x


def _lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


def _train(model, x, y, steps=150, lr=1e-2, gp=None, opt_cls=None):
    params = _lora_params(model)
    opt = (opt_cls or torch.optim.AdamW)(params, lr=lr)
    for _ in range(steps):
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        if gp:
            gp.apply()
        opt.step()
        if gp:
            gp.after_step(opt)
        opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(x), y))


def _bases_of(model, k):
    from panto.weightmap import lora_modules, lowrank_svd
    return {key: lowrank_svd(B, A, sc)[0][:, :k] for key, (A, B, sc) in lora_modules(model).items()}


def _save_adapter(model, d, r, alpha):
    from safetensors.torch import save_file
    sd = {}
    for name, m in model.named_modules():
        if hasattr(m, "lora_A"):
            sd[f"base_model.model.{name}.lora_A.weight"] = m.lora_A["default"].weight.detach().contiguous()
            sd[f"base_model.model.{name}.lora_B.weight"] = m.lora_B["default"].weight.detach().contiguous()
    save_file(sd, os.path.join(d, "adapter_model.safetensors"))
    with open(os.path.join(d, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"r": r, "lora_alpha": alpha}, f)


def _task(seed, d=16, n=128):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    W = torch.randn(d, d, generator=g) / d ** 0.5
    return x, x + torch.tanh(x @ W)


@unittest.skipIf(torch is None, "torch is not installed")
class TestGuardProjMath(unittest.TestCase):
    def test_apply_removes_guard_component_of_gradient(self):
        from panto.guardproj import GuardProjector
        torch.manual_seed(0)
        model = _Toy()
        g = torch.Generator().manual_seed(1)
        bases = {"L0.up_proj": torch.randn(32, 4, generator=g), "L1.down_proj": torch.randn(16, 4, generator=g)}
        gp = GuardProjector(model, bases=bases, k=3)
        self.assertEqual(sorted(gp.mods), ["L0.up_proj", "L1.down_proj"])
        self.assertEqual(sorted(gp.skipped), ["L0.down_proj", "L1.up_proj"])
        x, y = _task(2)
        torch.nn.functional.mse_loss(model(x), y).backward()
        before = {k: m["B"].grad.clone() for k, m in gp.mods.items()}
        gp.apply()
        for k, m in gp.mods.items():
            Ug = m["Ug"]
            self.assertEqual(Ug.shape[1], 3)
            self.assertTrue(torch.allclose(Ug.T @ Ug, torch.eye(3), atol=1e-5))
            self.assertGreater(float((Ug.T @ before[k]).norm()), 1e-6)       # there was something to remove
            self.assertLess(float((Ug.T @ m["B"].grad).norm()), 1e-6 * (1 + float(before[k].norm())))
            # the rest of the gradient is untouched
            P = torch.eye(Ug.shape[0]) - Ug @ Ug.T
            self.assertTrue(torch.allclose(P @ before[k], m["B"].grad, atol=1e-6))

    def test_half_strength_and_off(self):
        from panto.guardproj import GuardProjector
        torch.manual_seed(0)
        model = _Toy(n=1)
        Ug = torch.linalg.qr(torch.randn(32, 2))[0]
        x, y = _task(3)
        torch.nn.functional.mse_loss(model(x), y).backward()
        B = model.model.layers[0].mlp.up_proj.lora_B["default"].weight
        g0 = B.grad.clone()
        GuardProjector(model, bases={"L0.up_proj": Ug}, k=2, strength=0.5).apply()
        self.assertTrue(torch.allclose(Ug.T @ B.grad, 0.5 * (Ug.T @ g0), atol=1e-6))
        B.grad = g0.clone()
        GuardProjector(model, bases={"L0.up_proj": Ug}, k=2, strength=0.0).apply()
        self.assertTrue(torch.equal(B.grad, g0))

    def test_project_weights_and_after_step_with_adam(self):
        from panto.guardproj import GuardProjector
        torch.manual_seed(0)
        model = _Toy(n=1)
        for p in _lora_params(model):
            torch.nn.init.normal_(p, std=0.1)
        Ug = torch.linalg.qr(torch.randn(32, 3))[0]
        gp = GuardProjector(model, bases={"L0.up_proj": Ug}, k=3, project_weights=True)
        B = gp.mods["L0.up_proj"]["B"].detach()                        # shares storage with the parameter
        self.assertLess(float((Ug.T @ B).abs().max()), 1e-6)
        x, y = _task(4)
        # Adam without after_step leaks into the guard: the projected gradient is rescaled entry by entry
        leak = GuardProjector(model, bases={"L0.up_proj": Ug}, k=3)
        opt = torch.optim.AdamW(_lora_params(model), lr=1e-2)
        for _ in range(5):
            torch.nn.functional.mse_loss(model(x), y).backward()
            leak.apply()
            opt.step()
            opt.zero_grad()
        self.assertGreater(float((Ug.T @ B).abs().max()), 1e-4)
        gp.after_step(opt)                                              # back to the anchor P0 = 0
        self.assertLess(float((Ug.T @ B).abs().max()), 1e-6)

    def test_offload_mirror_is_corrected(self):
        """PinnedOffloadAdamW keeps CPU master copies; after_step must fix both or the next step undoes it."""
        from panto.guardproj import GuardProjector

        class _Mirror:
            def __init__(self, params):
                self.gpu_params = list(params)
                self.cpu_params = [p.detach().clone() for p in self.gpu_params]

        torch.manual_seed(0)
        model = _Toy(n=1)
        for p in _lora_params(model):
            torch.nn.init.normal_(p, std=0.1)
        Ug = torch.linalg.qr(torch.randn(32, 2))[0]
        opt = _Mirror(_lora_params(model))
        gp = GuardProjector(model, bases={"L0.up_proj": Ug}, k=2, project_weights=True, opt=opt)
        B = gp.mods["L0.up_proj"]["B"]
        cpu_B = opt.cpu_params[[id(p) for p in opt.gpu_params].index(id(B))]
        self.assertLess(float((Ug.T @ cpu_B).abs().max()), 1e-6)
        self.assertTrue(torch.allclose(cpu_B, B.detach()))


@unittest.skipIf(torch is None, "torch is not installed")
class TestGuardProjTraining(unittest.TestCase):
    def _two_tasks(self, project, seed=0):
        """Adapter A trained on task A gives the guard; a fresh adapter then learns task B."""
        from panto.guardproj import GuardProjector
        torch.manual_seed(seed)
        guard_model = _Toy()
        xa, ya = _task(10 + seed)
        _train(guard_model, xa, ya)
        bases = _bases_of(guard_model, k=2)
        torch.manual_seed(seed + 100)
        model = _Toy()
        model.load_state_dict({k: v for k, v in guard_model.state_dict().items() if "base_layer" in k}, strict=False)
        xb, yb = _task(50 + seed)
        gp = GuardProjector(model, bases=bases, k=2, strength=1.0 if project else 0.0)
        loss_b = _train(model, xb, yb, gp=gp)
        probe = GuardProjector(model, bases=bases, k=2)
        return probe.overlap(), loss_b

    def test_guard_overlap_stays_near_zero(self):
        on, loss_on = self._two_tasks(True)
        off, loss_off = self._two_tasks(False)
        self.assertLess(max(on.values()), 1e-6)
        self.assertGreater(sum(off.values()) / len(off), 100 * max(max(on.values()), 1e-8))
        self.assertGreater(sum(off.values()) / len(off), 0.05)
        x, y = _task(50)
        base = float(torch.nn.functional.mse_loss(x, y))                # loss without any adapter would be larger
        self.assertLess(loss_on, base)                                  # it still learns task B

    def test_weightmapper_guard_metric_drops(self):
        """The weight map, sharing the projector's bases, reports guard ~0 with projection."""
        from panto.guardproj import GuardProjector
        from panto.weightmap import WeightMapper
        torch.manual_seed(0)
        guard_model = _Toy()
        xa, ya = _task(10)
        _train(guard_model, xa, ya)
        bases = _bases_of(guard_model, k=2)
        out = {}
        for project in (True, False):
            torch.manual_seed(7)
            model = _Toy()
            gp = GuardProjector(model, bases=bases, k=2, strength=1.0 if project else 0.0, project_weights=True)
            with tempfile.TemporaryDirectory() as d:
                wm = WeightMapper(model, d, every=50, guard=gp.bases)
                xb, yb = _task(60)
                _train(model, xb, yb, steps=50, gp=gp)
                rows = wm.snapshot(50)["modules"]
            out[project] = max(r["guard"] for r in rows.values())
        self.assertLess(out[True], 1e-3)
        self.assertGreater(out[False], 0.05)

    def test_bases_from_saved_adapter_folder(self):
        from panto.guardproj import GuardProjector
        torch.manual_seed(3)
        guard_model = _Toy(r=4)
        xa, ya = _task(11)
        _train(guard_model, xa, ya, steps=60)
        with tempfile.TemporaryDirectory() as d:
            _save_adapter(guard_model, d, r=4, alpha=8)
            model = _Toy(r=4)
            gp = GuardProjector(model, guard_dir=d, k=3)
            self.assertEqual(len(gp.mods), 4)
            want = _bases_of(guard_model, k=3)
            for key, Ug in gp.bases.items():
                # same subspace as the in-memory SVD (signs may differ): projectors agree
                self.assertTrue(torch.allclose(Ug @ Ug.T, want[key] @ want[key].T, atol=1e-4), key)

    def test_continuing_from_guard_keeps_guard_part_fixed(self):
        """Continuing the guard adapter itself: protect_a keeps Ug^T delta fixed, without it A moves it."""
        from panto.guardproj import GuardProjector
        res = {}
        for protect in (True, False):
            torch.manual_seed(5)
            model = _Toy(r=4)
            xa, ya = _task(12)
            _train(model, xa, ya, steps=80)
            bases = _bases_of(model, k=2)
            gp = GuardProjector(model, bases=bases, k=2, protect_a=protect)
            before = {k: (m["Ug"].T @ (m["B"] @ m["A"])).detach().clone() for k, m in gp.mods.items()}
            xb, yb = _task(70)
            _train(model, xb, yb, steps=80, gp=gp)
            res[protect] = max(float((m["Ug"].T @ (m["B"] @ m["A"]) - before[k]).norm() / before[k].norm())
                               for k, m in gp.mods.items())
        self.assertLess(res[True], 1e-4)
        self.assertGreater(res[False], 1e-2)

    def test_right_side_and_both_projection(self):
        from panto.guardproj import GuardProjector
        from panto.weightmap import lora_modules, lowrank_svd
        torch.manual_seed(9)
        guard_model = _Toy(r=4)
        xa, ya = _task(15)
        _train(guard_model, xa, ya, steps=60)
        u_b, v_b = {}, {}
        for k, (A, B, sc) in lora_modules(guard_model).items():
            U, _, V = lowrank_svd(B, A, sc)
            u_b[k], v_b[k] = U[:, :2], V[:, :2]
        # Right-only keeps delta @ Vg near 0
        m_r = _Toy(r=4)
        gp_r = GuardProjector(m_r, right_bases=v_b, k=2, strength=1.0, project_weights=True, side="right")
        xb, yb = _task(77)
        _train(m_r, xb, yb, steps=50, gp=gp_r)
        self.assertLess(max(gp_r.overlap().values()), 1e-5)
        # Both keeps both Ug^T delta and delta Vg near 0
        m_b = _Toy(r=4)
        gp_b = GuardProjector(m_b, bases=u_b, right_bases=v_b, k=2, strength=1.0, project_weights=True, side="both")
        _train(m_b, xb, yb, steps=50, gp=gp_b)
        self.assertLess(max(gp_b.overlap().values()), 1e-5)
        for k, m in gp_b.mods.items():
            D = m["B"].detach().float() @ m["A"].detach().float()
            self.assertLess(float((D @ m["Vg"]).norm()) / max(1e-8, float(D.norm())), 1e-4)

    def test_activation_bases_save_load_mask_and_overlap(self):
        from panto.guardproj import (
            GuardProjector,
            collect_activation_bases,
            load_activation_bases,
            save_activation_bases,
            subspace_overlap,
        )
        torch.manual_seed(11)
        m = _Toy(r=4)
        xa = torch.randn(32, 16)
        xb = torch.randn(32, 16)
        ba = collect_activation_bases(m, lambda mod: mod(xa), k=4)
        bb = collect_activation_bases(m, lambda mod: mod(xb), k=4)
        # token_mask_fn keeping only first half of batch
        ba_mask = collect_activation_bases(m, lambda mod: mod(xa), k=4, token_mask_fn=lambda x: x[:16])
        self.assertEqual(set(ba.keys()), set(ba_mask.keys()))
        self.assertAlmostEqual(subspace_overlap(ba, ba)["mean"], 1.0, places=3)
        self.assertLess(subspace_overlap(ba, bb)["mean"], 0.99)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "act_guard.pt")
            save_activation_bases(ba, p)
            loaded = load_activation_bases(p)
            self.assertEqual(set(loaded.keys()), set(ba.keys()))
            gp = GuardProjector(m, right_bases=loaded, k=4, strength=0.7, side="right")
            self.assertEqual(gp.describe()["side"], "right")


if __name__ == "__main__":
    unittest.main()
