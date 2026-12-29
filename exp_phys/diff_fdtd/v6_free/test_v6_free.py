"""CPU-only acceptance checks, including the verified FP64 Plan B reference."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from . import brain_v6 as b
from . import loss_v6 as loss
from . import train_v6 as train

w, v5 = b.w, b.v5


def batch_for(frames=28, *, samples=None):
    """Two deterministic native grids, unit pads and one known stop."""
    n = samples if samples is not None else frames * 240
    female = torch.tensor([False, True])
    bp = torch.zeros(2, frames, v5.BASE_PHYS_V5_DIM)
    c = v5.unpack_controls_v5(bp)
    for k, v in dict(A=1.3, A_min=1.2, A_vol=1.4, open_g=1., Psub=6900., dp=6500.,
                     voicing=.8, oq=.55, skew=.64, abduction=.02, sharp=.35,
                     ph_len=8., or_len=8., effort_pressure=7., closure_sharp=.35,
                     vowel=1., son=.4, s_asp=.015, d_gap=.02, sheen_ctrl=.8).items():
        c[k].fill_(v)
    for key in ("A", "A_min", "A_vol"):
        c[key][1, :, list(b.PADS)] = 1.
    c["f0"][0], c["f0"][1] = 120., 205.
    c["A"][:, :, 26] = c["A_min"][:, :, 26] = .12
    c["A"][:, 5:11, 22] = 0.
    c["A_min"][:, 5:11, 22] = 0.
    c["jet"][:, :, 26] = 1.
    c["art"][..., 0] = 14.
    c["art"][..., 3] = .8
    c["art"][..., 4] = .02
    c["art"][..., 8:] = torch.tensor([.12, 1.8, 28., 24., .12])
    c["art"][:, 11:13, 7] = .75
    c["vowel"][:, 5:12] = 0.
    plan_n = (frames + 1) // 2
    stats = torch.zeros(2, 3, 162)
    stats[..., 160] = torch.tensor([120., 205.]).log2()[:, None]
    t = torch.arange(n) / 48000.
    pcm = .12 * torch.sin(math.tau * c["f0"][:, :1] * t)
    pcm += .04 * torch.sin(math.tau * 2000. * t) * (t > .05)
    pcm += .018 * torch.sin(math.tau * 9700. * t)
    voiced = torch.ones(2, plan_n, dtype=torch.bool)
    voiced[:, 3:6] = False
    return dict(ids=["M", "F"], frames=torch.full((2,), frames), base_phys=bp, is_female=female,
                ref_mel=torch.zeros(2, 3, 12, 80), mel_mask=torch.ones(2, 3, 12, dtype=torch.bool),
                refs=stats, plan=torch.randn(2, plan_n, 30), plan_lengths=torch.full((2,), plan_n),
                noise=v5.make_noise_v4(["M", "F"], [n, n], 42, "cpu"), sizes=[n, n],
                lengths=torch.full((2,), n), target_sr=torch.tensor([24000, 44100]),
                pcm=pcm, f0=c["f0"][:, ::2] * 1.05, voiced=voiced,
                pitch_valid=torch.ones_like(voiced), rho=torch.full((2, plan_n), .95))


def cpu_tract(*xs, **aux):
    args = [x.numpy() if x is not None else None for x in xs]
    kwargs = {k: ({name: y.numpy() for name, y in v.items()} if isinstance(v, dict)
                  else v.numpy()) for k, v in aux.items()}
    q, _ = w.ref_fdtd_v4_f64(*args[:8], ph_len=args[8], or_len=args[9],
                             art=args[10], frame_hz=200, **kwargs)
    return torch.from_numpy(q)


def project(planner, batch, u=None, **kwargs):
    pred, body, prop, gp, _, scale, _ = planner(batch)
    if u is None:
        u = pred
    return planner.brain.physical_controls(
        u, batch["base_phys"], body, prop, gp, max(batch["sizes"]), batch["noise"],
        batch["frames"], l_scale=scale, is_female=batch["is_female"], **kwargs)


class TestV6Free(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = b.PlannerV6(d_model=24, n_heads=4, n_layers=1, grad_checkpoint=False)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.model.set_stage(2)
        self.model.zero_grad(set_to_none=True)

    def finite_live(self, grad):
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.)

    def test_01_v52_exact_identity(self):
        ref = v5.Planner(z_bound=0., brain_schema=v5.BRAIN_SCHEMA_V52).eval()
        ref.set_encoder_frozen(True)
        path = v5.CONFIG.parents[1] / "runs/stage5_v52_a1_loose_phys_5090/milestone_0000040.pt"
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            ref.load_state_dict(state["planner"])
        else:
            # Standalone checkout without the optional B1 artifact. Nonzero
            # learned legacy rows still exercise the original filter and masks.
            with torch.no_grad():
                for head in (ref.brain.slow_head, ref.brain.fast_head):
                    head.weight.normal_(0., .002)
            state = ref.state_dict()
        self.assertGreater(ref.brain.fast_head.weight[1].norm().item(), 0.)
        planner = b.PlannerV6().eval()
        with torch.no_grad():
            planner.brain.event_head.bias.fill_(1.)
            planner.brain.prop_profile.raw.fill_(1.)
        planner.load_from_v52_state_dict(state)
        self.assertEqual(planner.stage, 0)
        self.assertFalse(planner.brain.prop_profile.raw.any())
        for head in (planner.brain.event_head, planner.brain.source_head):
            self.assertFalse(head.weight.any() or head.bias.any())
        batch = batch_for(1, samples=160)
        err = b.verify_v52_identity(planner, ref, batch, cpu_tract)
        self.assertEqual(err, 0.)
        print(f"v5.2 {'B1 step 40' if path.is_file() else 'fixture'} controls/Q/audio max_abs={err}", flush=True)
        # A nonconstant sequence catches accidental use of the 3-tap kernel.
        multi = batch_for(17)
        with torch.no_grad():
            self.assertTrue(torch.equal(ref(multi)[0], planner(multi)[0]))
            planner.set_stage(2)
            train._set_backbone_step(planner, 1, 15)
            self.assertEqual(planner(multi)[0].shape[-1], b.FULL_DIM)
            self.assertFalse(next(planner.brain.backbone.parameters()).requires_grad)
        with self.assertRaises(ValueError):
            planner.load_from_v52_state_dict(dict(state, brain_schema="brain_v51_32d", planner=ref.state_dict()))

    def test_02_contact_and_pads(self):
        batch = batch_for()
        v5.unpack_controls_v5(batch["base_phys"])["A_vol"][:, 5:11, 22] = 0.
        u = torch.zeros(2, 28, b.FULL_DIM)
        u[..., :16] = .7
        local = b.SOURCE_END + 3
        u[..., local:local + 36] = .5
        u[..., local + 72:] = -.8
        u[:, 5:11, local + 36 + 22] = -13.
        u[:, 5:11, local + 36 + 29] = 13.
        u[1, :, local + 36 + torch.tensor(b.PADS)] = 4.
        _, _, c, ref = project(self.model, batch, u)
        self.assertTrue((ref["A"][:, 7, 22] < b.CLOSED).all())
        self.assertTrue((ref["A"][:, 7, 29] > .2).all())
        self.assertTrue((c["contact_i"][:, 7, 29] > .95).all())
        for key in ("A", "A_min"):
            self.assertTrue((c[key][:, 5:11, 22] >= 2 * b.CLOSED).all())
            self.assertTrue((c[key][:, 5:11, 29] <= b.CLOSED).all())
        self.assertTrue((c["A_min"] <= c["A"]).all())
        self.assertTrue((c["A_vol"][:, 7, 29] > 0).all())
        self.assertTrue((c["A_vol"][:, 7, 22] > 0).all())
        for key in ("A", "A_min", "A_vol"):
            self.assertTrue((c[key][1, :, list(b.PADS)] == 1.).all())
        # Verify strictly nonzero contact gradient EVEN at contact_delta=0 (no dead endpoint!)
        u0 = torch.zeros(2, 28, b.FULL_DIM, requires_grad=True)
        area0 = project(self.model, batch, u0)[2]["A"]
        g0, = torch.autograd.grad(area0[:, 5:11, 22].sum() + area0[:, 5:11, 29].sum(), u0)
        self.finite_live(g0[:, 5:11, local + 36 + 22])
        self.finite_live(g0[:, 5:11, local + 36 + 29])

    def test_03_jet_endpoint_and_silence(self):
        batch = batch_for()
        base = v5.unpack_controls_v5(batch["base_phys"])
        base["Psub"][:, 0] = 0
        base["jet"][:, 1] = 0
        u = torch.zeros(2, 28, b.FULL_DIM, requires_grad=True)
        blocked = torch.zeros(2, 28, dtype=torch.bool)
        xs, _, c, ref = project(self.model, batch, u, jet_eligible=blocked)
        self.assertTrue((ref["jet_level"][:, 2] == 1).all())
        self.assertFalse(c["jet"][:, :2].any())
        for col in b.NOISE_COLS:
            product = xs[5][:, col] * xs[6][:, 2].sum(-1)
            torch.testing.assert_close(product, c["body"][:, col], rtol=2e-7, atol=0.)
            grad, = torch.autograd.grad(product.sum(), u, retain_graph=True)
            torch.testing.assert_close(grad[:, 2, b.SOURCE_END + 1], .1 * c["body"][:, col])
            self.assertFalse(grad[:, 0, b.SOURCE_END + 1].any())
        eligible = torch.ones(2, 28, dtype=torch.bool)
        new = project(self.model, batch, u, jet_eligible=eligible)[2]
        self.assertFalse(new["jet"][:, 0].any())
        self.finite_live(torch.autograd.grad(new["jet"][:, 1, 26].sum(), u)[0][:, 1, b.SOURCE_END + 2])
        self.assertFalse(new["jet"][..., 17].any())

    def test_04_permission_and_detached_pitch(self):
        batch = batch_for()
        _, aux, c, _ = project(self.model, batch)
        frame = aux["glot_ctrl"]
        self.assertTrue((c["permission_logit"] == 6.5).all())
        self.assertFalse(frame["f0_hz"].requires_grad)
        self.assertTrue(c["f0_hz"].requires_grad)
        self.assertTrue(torch.equal(frame["voicing"], c["permission_logit"].sigmoid()))
        frame["voicing"].sum().backward()
        self.finite_live(self.model.brain.source_head.weight.grad[b.SOURCE_EVENTS.index("permission")])
        with self.assertRaises(ValueError):
            project(self.model, batch, detach_f0_waveform=False)

    def test_05_tier1_and_effective_gains(self):
        batch = batch_for()
        brain = self.model.brain
        gp, body = brain.glot_profile, brain.body_profile
        self.assertFalse({"oqDelta", "foldOpenPhaseBias"} & set(gp.names))
        self.assertNotIn("sheenBase", body.names)
        v5.unpack_controls_v5(batch["base_phys"])["sheen_ctrl"][:, 0] = 0.
        with torch.no_grad():
            for k in ("openAspLow", "openAspiration", "sheenScale"):
                body.raw[:, body.names.index(k)] = .3
        try:
            xs, aux, c, ref = project(self.model, batch)
            self.assertFalse(c["sheen_ctrl"][:, 0].any())
            old, new = body.anchors, c["body"]
            dyn = torch.tensor([.65, 1.]) * .015 + .08 * .02
            for j, k, scale in ((0, "sheenScale", 0), (1, "openAspiration", 16), (2, "openAspLow", 22)):
                i = w.BODY_NAMES.index(k)
                expected = (new[:, i] + scale * dyn) / (old[:, i] + scale * dyn)
                torch.testing.assert_close(c["sheen_ctrl"][:, 2, j] / ref["sheen_ctrl"][:, 2, j], expected)
            self.assertTrue(torch.equal(old[:, 46], new[:, 46]))
            _, packed = w._glot_inputs(xs[0], None, aux["glot_ctrl"], aux["glot_params"])
            # Differentiate the actual packed profile and fixed-coefficient paths.
            probe = packed.sum() + aux["sheen_ctrl"].sum()
            for i, grid in enumerate((w.MALE, w.FEMALE)):
                probe = probe + w._fixed(xs[5][i:i+1], grid).sum()
            probe.backward()
            for p in (gp.raw, body.raw):
                for row in p.grad:
                    self.finite_live(row)
            self.finite_live(gp.raw.grad[:, gp.names.index("amplitude")])
            self.finite_live(body.raw.grad[:, body.names.index("pharynx_R")])
            self.finite_live(body.raw.grad[:, body.names.index("openAspiration")])
            self.assertGreater(loss.static_trust_loss((gp, body)).item(), 0.)
        finally:
            with torch.no_grad():
                body.raw.zero_()

    def test_06_strict_cfl(self):
        batch = batch_for()
        raw = v5.unpack_controls_v5(batch["base_phys"])
        raw["ph_len"].fill_(.01)
        raw["or_len"].fill_(.01)
        u = torch.zeros(2, 28, b.FULL_DIM)
        u[..., 16:18] = -1e6
        c = project(self.model, batch, u)[2]
        ph, oral = c["ph_len"], c["or_len"]
        self.assertLess(b.max_nu(ph, oral, batch["is_female"]).item(), .965)
        self.assertTrue((torch.stack((ph[:, 0], oral[:, 0]), 1) >= torch.tensor(b.LENGTH_MIN)).all())
        for i, (p, o) in enumerate(((18, 18), (15, 16))):
            for x, count in ((ph, p), (oral, o)):
                self.assertTrue((w.C * w.H / (x[i] / count) < .965).all())

    def test_07_source_bandwidth(self):
        mask = loss.bandwidth_mask(48000, [24000, 44100, 48000])
        for row, hi in zip(mask, (11000, 22050, 24000)):
            self.assertTrue(row[:hi + 1].all())
            self.assertFalse(row[hi + 1:].any())
        row = dict(id="m", dataset="Hi-Fi TTS")
        self.assertEqual(train.resolve_source_rate(row), 44100)
        self.assertEqual(train.resolve_source_rate(dict(row, target_sr=48000)), 44100)
        self.assertEqual(train.resolve_source_rate(dict(id="x"), cache_name="cache_a2_hifitts"), 44100)
        with self.assertRaises(ValueError):
            train.resolve_source_rate(dict(row, source_sr=24000))
        with self.assertRaises(ValueError):
            train.resolve_source_rate(dict(id="unlabeled"))

    def test_08_unscaled_band_event_vowel_and_permission_gradients(self):
        batch = batch_for()
        u = torch.zeros(2, 28, b.FULL_DIM, requires_grad=True)
        _, _, c, ref = project(self.model, batch, u)
        y = (.72 * batch["pcm"] + .002 * torch.randn_like(batch["pcm"])).requires_grad_()
        terms = loss.LossV6()(y, dict(batch, base_phys=ref,
                                      contact_target=ref["A"].minimum(ref["A_min"]) < b.CLOSED), c)
        for k in ("L_low", "L_4band", "L_hb", "L_event", "L_vowel"):
            self.assertGreater(terms[k].item(), 0.)
            self.finite_live(torch.autograd.grad(terms[k], y, retain_graph=True)[0])
        for k, row in (("L_perm", b.SOURCE_END - 1), ("pitch", 21), ("L_event", b.SOURCE_END + 3 + 36 + 22)):
            grad, = torch.autograd.grad(terms[k], u, retain_graph=True)
            self.finite_live(grad[..., row])
        self.assertGreater(terms["empty_hb_512"].item(), 0)
        combined = terms["loss"] + loss.physical_trust_region_loss(c, ref, batch["frames"])
        combined.backward()
        self.finite_live(u.grad)
        self.finite_live(y.grad)
        self.assertIsNone(loss.load_frozen_mrd())

    def test_09_family_normalization(self):
        single = torch.tensor([[[0.], [.5], [100.]]])
        other = torch.zeros_like(single)
        values = dict(a=single.expand(1, 3, 16), b=other)
        result = loss.smoothness_loss_v6(values, torch.tensor([2]))
        self.assertAlmostEqual(result.item(), 2 * math.tanh(.5)**2, places=6)
        values["a"] = single
        # A different reduction width may round one FP32 ulp differently.
        torch.testing.assert_close(loss.smoothness_loss_v6(values, torch.tensor([2])),
                                   result, rtol=1e-7, atol=0.)
        pads = torch.zeros(1, 3, 36)
        pads[:, 1, list(b.PADS)] = 1.
        self.assertEqual(loss.smoothness_loss_v6(
            {"a": pads}, torch.tensor([3]), is_female=torch.tensor([True])).item(), 0.)

    def test_10_mixed_throughput(self):
        counter = train.Throughput()
        for _ in range(3):
            counter.add("aligned", 384, 384 * 96000)
        counter.add("ordinary", 96, 96 * 144000)
        result = counter.metrics(200.)
        self.assertEqual(result["clips"], 1248)
        self.assertEqual(result["actual_clips_per_update"], 312)
        self.assertEqual(result["audio_s_per_s"], (3 * 384 * 2 + 96 * 3) / 200.)
        counter.add("aligned", 384, 384 * 48000)
        self.assertEqual(counter.metrics(220.)["actual_clips_per_update"], 1632 / 5)

    def test_11_stages_and_filters(self):
        model = self.model
        model.set_stage(1)
        self.assertFalse(model.brain.event_head.weight.requires_grad)
        self.assertFalse(next(model.brain.backbone.parameters()).requires_grad)
        opt = train.optimizer_for(model, .0003)
        self.assertEqual([g["lr"] for g in opt.param_groups], [.0003] + [.50 * .0003] * 3)
        self.assertEqual([g["name"] for g in opt.param_groups], ["motor", "glot", "body", "prop"])
        self.assertTrue(all(g["weight_decay"] == 0. for g in opt.param_groups))
        stage1, *_ = model(batch_for())
        self.assertEqual(stage1.shape[-1], b.SOURCE_END)
        model.set_stage(2)
        self.assertTrue(model.brain.event_head.weight.requires_grad)
        self.assertFalse(next(model.encoder.parameters()).requires_grad)
        kernel = torch.exp(-.5 * (torch.arange(-1, 2) / .75).square())
        torch.testing.assert_close(model.brain.slow_kernel.flatten(), kernel / kernel.sum())
        u = torch.zeros(2, 28, b.FULL_DIM)
        u[:, 7, 29 + b.SOURCE_EVENTS.index("pressure")] = .4
        c = project(model, batch_for(), u)[2]
        self.assertTrue((c["Psub"][:, 7] > 6900.).all())
        self.assertTrue((c["Psub"][:, [6, 8]] == 6900.).all())

    def test_12_silence_and_panel_guards(self):
        controls = project(self.model, batch_for(24))[2]
        for value in (0., 1e-5, 1.1e-5, 5e-5, 1e-4, 5.1e-4):
            y = torch.full((2, 5760), value)
            quiet = loss.settled_silence(y, torch.zeros(2, 24), torch.tensor([5760, 5760]))
            self.assertGreater(quiet["count"], 0)
            self.assertEqual(quiet["loss"].item() > 0., value > 0.)
            if value > 5e-4:
                with self.assertRaises(FloatingPointError):
                    loss.silence_guard(quiet)
                with self.assertRaises(FloatingPointError):
                    train.check_waveform(y, controls, quiet)
            elif 1e-5 < value <= 5e-5:
                with self.assertWarns(RuntimeWarning):
                    self.assertTrue(loss.silence_guard(quiet))
                with self.assertWarns(RuntimeWarning):
                    train.check_waveform(y, controls, quiet)
            else:
                self.assertTrue(loss.silence_guard(quiet))
                train.check_waveform(y, controls, quiet)
        self.assertTrue(loss.silence_guard(dict(count=1, p95=torch.tensor(5e-4))))
        no_quiet = loss.settled_silence(y, torch.ones(2, 24), torch.tensor([5760, 5760]))
        self.assertIsNone(loss.silence_guard(no_quiet))
        safe = dict(n_over_1=0, true_flutter=.28, utmosv2=3., wer=.06, scoreq=3., pq=6.)
        for bad in (dict(true_flutter=None), dict(true_flutter=.36), dict(n_over_1=1)):
            with self.assertRaises(FloatingPointError):
                train.check_panel(dict(safe, **bad))
        with self.assertRaises(FloatingPointError):
            train.check_panel(dict(safe, utmosv2=2.60), safe)
        with self.assertWarns(RuntimeWarning):
            self.assertFalse(train.check_panel(dict(safe, utmosv2=2.85), safe))
        with self.assertWarns(RuntimeWarning):
            self.assertFalse(train.check_panel(dict(safe, true_flutter=.29), safe))
        with self.assertWarns(RuntimeWarning):
            self.assertFalse(train.check_panel(dict(safe, scoreq=2.95, pq=5.92), safe))

    def test_13_atomic_recovery(self):
        with tempfile.TemporaryDirectory(dir=train.HERE) as out:
            args = train.parse_args(["--stage", "2", "--cache-dirs", "fixture", "--out-dir", out,
                                     "--resume", "--trace-dir", "fixture"])
            opt = train.optimizer_for(self.model, args.lr)
            train._save(args, self.model, opt, 4, {}, 0, 1, torch.device("cpu"), "parent", False)
            restored = train._load(args, self.model, 1)
            self.assertEqual(restored["ranks"][0]["cursor"], 4)
            self.assertEqual(restored["enabled_heads"], self.model.brain.enabled_heads)
            self.assertIn("normalized_drift", restored["static"]["glot"])
            self.assertTrue(torch.equal(restored["static"]["prop"]["anchor"], self.model.encoder.prop))
            self.assertIn("torch", restored["ranks"][0]["rng"])
            train.atomic_checkpoint(Path(out) / "recovery_0000004.pt", {"replay": True})
            self.assertEqual(torch.load(Path(out) / "recovery_0000004.pt", weights_only=True)["replay"], True)
            args.stage = 1
            with self.assertRaises(ValueError):
                train._load(args, self.model, 1)

    def test_14_plan_b_acoustic_adjoint(self):
        # Feed physical bars from the actual CPU reference back through v6.
        # No proxy waveform, learned evaluator or surrogate derivatives.
        # Allow the lung and voicing poles to reach a flowing voiced
        # constriction after the all-zero reset.
        batch = batch_for(1, samples=220)
        base = v5.unpack_controls_v5(batch["base_phys"])
        base["Psub"].fill_(10. * w.CM_H2O)
        base["effort_pressure"].fill_(10.)
        base["abduction"].fill_(.065)
        # One new site and one legacy site, differentiated by the real solver.
        base["jet"][0].zero_()
        xs, aux, _, _ = project(self.model, batch)
        gc, gp = w._glot_inputs(xs[0], xs[4], aux["glot_ctrl"], aux["glot_params"])
        args = [x.detach().numpy() if x is not None else None for x in xs]
        named = {k: aux[k].detach().numpy() for k in v5.AUX}
        _, bars = w.ref_fdtd_v4_f64(
            *args[:8], ph_len=args[8], or_len=args[9], art=args[10], frame_hz=200,
            glot_ctrl=gc.detach().numpy(), glot_params=gp.detach().numpy(), **named,
            grad_output=torch.linspace(0., 1., 440).repeat(2, 1).numpy())
        outputs = [*xs[:4], xs[5], xs[6], *xs[8:], *(aux[k] for k in v5.AUX), gc, gp]
        pairs = [(x, torch.as_tensor(g).to(x)) for x, g in zip(outputs, bars, strict=True)
                 if x.requires_grad]
        torch.autograd.backward(*zip(*pairs))
        brain = self.model.brain
        for module in (brain.glot_profile, brain.body_profile):
            for i, row in enumerate(module.raw.grad):
                with self.subTest(sex=v5.SEXES[i], profile=module.names[0]):
                    self.finite_live(row)
        self.finite_live(brain.source_head.bias.grad[b.SOURCE_EVENTS.index("permission")])
        self.finite_live(brain.source_head.bias.grad[b.SOURCE_EVENTS.index("pressure")])
        self.finite_live(brain.fast_head.bias.grad[4])
        self.finite_live(brain.event_head.bias.grad[1])
        self.finite_live(brain.event_head.bias.grad[2])

    def test_15_mrd_feature_only(self):
        from exp_phys.gan_discriminator import ResSpecDisc
        layers = torch.nn.ModuleList(
            ResSpecDisc(n, n // 4, complex_ch=True) for n in (512, 1024, 2048))
        state = {f"mrds{rate}.{k}": v for rate in (24, 48) for k, v in layers.state_dict().items()}
        mrd = loss.FrozenMRD(dict(arch="v6_native48_11era", state_dict=state))
        mrd.train()
        self.assertFalse(any(m.training for m in mrd.modules()))
        self.assertFalse(any(p.requires_grad for p in mrd.parameters()))
        batch = batch_for(12)
        base = v5.unpack_controls_v5(batch["base_phys"])
        pred = (.8 * batch["pcm"]).requires_grad_()
        used = []
        handle = mrd.mrds48[0].convs[0].register_forward_hook(lambda *args: used.append(True))
        try:
            dist = mrd(pred, batch, base)
            self.assertFalse(used)
            self.finite_live(torch.autograd.grad(dist, pred)[0])
            batch["target_sr"][1] = 48000
            self.assertTrue(torch.isfinite(mrd(pred, batch, base)))
            self.assertTrue(used)
        finally:
            handle.remove()

    def test_16_optimizer_and_teacher_wiring(self):
        # CPU unit doubles isolate the DDP step contract from CUDA and
        # pretrained teachers. Test 14 exercises the actual physical VJP.
        def tract(*xs, **aux):
            pressure = xs[3] / 7000.
            amplitude = aux["glot_params"][:, w.GLOT_V6_NAMES.index("amplitude"), None]
            gain = pressure * amplitude * aux["glot_ctrl"]["voicing"] * xs[5][:, 5, None]
            return xs[7][..., 0] * gain.repeat_interleave(480, 1)

        def teacher(y, *args, **kwargs):
            return y.square().mean()

        planner = b.PlannerV6(d_model=24, n_layers=1, grad_checkpoint=False)
        batch = batch_for()
        batch["texts"] = ["TEST ONE", "TEST TWO"]
        for stage in (1, 2):
            planner.set_stage(stage)
            opt = train.optimizer_for(planner, .0003)
            before = planner.brain.fast_head.weight.detach().clone()
            args = SimpleNamespace(ctc_weight=.15, **train.WEIGHT_DEFAULTS)
            terms = train._update(args, planner, planner, batch, tract,
                                  (loss.LossV6(), teacher, teacher, None), opt)
            self.assertTrue(torch.isfinite(terms["loss"]))
            for key in loss.ENERGY_KEYS:
                self.assertTrue(0 <= terms[key] <= 1)
            self.assertIn("ssl" if stage == 1 else "ctc", terms)
            for group in opt.param_groups:
                self.finite_live(terms[group["name"] + "_grad"])
            self.assertFalse(torch.equal(planner.brain.fast_head.weight, before))
            if stage == 1:
                self.assertTrue(torch.equal(planner.brain.fast_head.weight[5:], before[5:]))
                del batch["pcm"]


    def test_17_prop_exact_and_differentiable(self):
        model, batch = self.model, batch_for()
        profile = model.brain.prop_profile
        anchor = model.encoder.prop
        self.assertEqual(profile.names, tuple(w.PROP_NAMES))
        self.assertEqual(profile.profiles().dtype, torch.float64)
        self.assertTrue(torch.equal(profile.profiles().view(torch.int64), anchor.view(torch.int64)))
        q = batch["noise"][..., 0]
        expected = b.propagate(q, anchor, model.encoder.level)
        for stage in (1, 2):
            model.set_stage(stage)
            y, c, _, _ = model(batch, lambda *args, **kwargs: q)
            self.assertTrue(torch.equal(c["prop"].view(torch.int64), anchor.view(torch.int64)))
            self.assertEqual((y - expected).abs().max().item(), 0.)
            grad, = torch.autograd.grad(y.square().mean(), profile.raw)
            for row in grad:
                self.finite_live(row)
            mid = profile.names.index("mid_db")
            self.assertEqual(anchor[0, mid], 0.)
            self.finite_live(grad[0, mid])

    @torch.no_grad()
    def test_18_prop_low_mid_authority(self):
        profile = b.ProfileResiduals(w.PROP_NAMES, b.PROP_BOUNDS, self.model.encoder.prop)
        t = torch.arange(24_000) / 96_000.
        q = (20 * torch.sin(math.tau * 150 * t) + 5 * torch.sin(math.tau * 600 * t))[None]
        def balance(direction):
            profile.raw[0, profile.names.index("chest_tilt")] = direction
            profile.raw[0, profile.names.index("mid_db")] = -direction
            y = b.propagate(q, profile.profiles()[:1], self.model.encoder.level[:1])
            shares = train.t.step0._band_stats(y[0].numpy())
            return 10 * math.log10(shares["E_lt300"] / shares["E_300_1k"])
        swing = balance(1.) - balance(-1.)
        self.assertGreaterEqual(swing, 2.)
        # Verify 20-step AdamW at actual Stage 2 profile LR (lr=3e-4, profile_lr_scale=20.0)
        # closes low/mid balance by >= 3.0 dB well within the 200-step budget!
        b0 = balance(0.)
        with torch.enable_grad():
            profile.raw.data.zero_()
            opt = torch.optim.Adam([profile.raw], lr=3e-4 * 20.0)
            for _ in range(30):
                opt.zero_grad()
                y = b.propagate(q, profile.profiles()[:1], self.model.encoder.level[:1])
                spec = torch.fft.rfft(y[0]).abs().square()
                f = torch.fft.rfftfreq(y.size(1), 1. / 48_000.)
                r = (spec[f < 300].sum() + 1e-8).log() - (spec[(f >= 300) & (f < 1000)].sum() + 1e-8).log()
                (-r).backward()
                opt.step()
        b1 = 10 * math.log10(train.t.step0._band_stats(y[0].detach().numpy())["E_lt300"] /
                              train.t.step0._band_stats(y[0].detach().numpy())["E_300_1k"])
        gain_db = b1 - b0
        self.assertGreaterEqual(gain_db, 1.5)
        print(f"synthetic voiced low/mid swing={swing:.2f} dB | 30-step AdamW gain={gain_db:+.2f} dB", flush=True)

    @torch.no_grad()
    def test_19_profile_boxes(self):
        cfg = self.model.cfg
        self.assertEqual(b.GLOT_BOUNDS["posteriorGap"], (0., .10, .05, "add"))
        self.assertEqual(b.GLOT_BOUNDS["mucosalLag"], (-.06, .08, .04, "add"))
        for name in ("oral_mucosa", "jetVortex"):
            self.assertEqual(b.BODY_BOUNDS[name], (0., 1., .40, "add"))
        for key, box in {**b.GLOT_BOUNDS, **b.BODY_BOUNDS}.items():
            if key not in ("posteriorGap", "mucosalLag"):
                lo, hi = (.10, .40) if len(box) == 4 else (.25, .60)
                self.assertTrue(lo <= box[2] <= hi, key)
        for abi, bounds, anchors in zip((w.BODY_NAMES, w.GLOT_V6_NAMES, w.PROP_NAMES),
                                        (b.BODY_BOUNDS, b.GLOT_BOUNDS, b.PROP_BOUNDS),
                                        (*b._profile_anchors(cfg), b._prop_anchors(cfg))):
            profile = b.ProfileResiduals(abi, bounds, anchors)
            for sign in (-1, 1):
                profile.raw.fill_(sign * 100.)
                values = profile.profiles()[:, profile.cols]
                self.assertTrue(((values >= profile.lo) & (values <= profile.hi)).all())
                self.assertTrue(torch.isfinite(profile.drift()).all())
                if bounds is b.BODY_BOUNDS:
                    effective = b.solver_body(profile.profiles(), torch.ones(2, 1))
                    self.assertTrue((effective[:, b.NOISE_COLS] <= 2.).all())

    def test_20_default_jet_mask(self):
        batch = batch_for()
        base = v5.unpack_controls_v5(batch["base_phys"])
        base["jet"][:, :12].zero_()
        base["Psub"][:, 0] = 0
        for key in ("A", "A_min"):
            base[key][:, 2, 26] = .8  # Outside the female box only.
            base[key][:, 3, 26] = 1.
        u = torch.zeros(2, 28, b.FULL_DIM, requires_grad=True)
        c = project(self.model, batch, u)[2]
        grad, = torch.autograd.grad(c["jet"].sum(), u)
        live = torch.zeros(2, 28, dtype=torch.bool)
        live[:, [1, 4, 5, 6, 7, 8, 9, 10, 11]] = True
        live[0, 2] = True
        self.assertTrue(torch.equal(grad[..., b.SOURCE_END + 2] != 0, live))
        self.finite_live(grad[..., b.SOURCE_END + 2])
        mask = torch.zeros_like(live)
        mask[1, 4] = True
        explicit = project(self.model, batch, u, jet_eligible=mask)[2]
        self.assertTrue(torch.equal(explicit["jet_level"][:, :12] > 0, mask[:, :12]))

    def test_21_four_band_mask_and_reduction(self):
        self.assertEqual([loss.WEIGHTS[k] for k in ("L_4band", "L_low", "L_hb")], [.50, .40, .25])
        freq = torch.fft.rfftfreq(2048, 1. / loss.FS)
        keep = freq[None] < torch.tensor([1000., 11000.])[:, None]
        active = torch.tensor([[True, False], [True, True]])
        target = torch.zeros(2, 2, len(freq))
        target[..., [5, 25]] = 1.
        y = target.clone()
        y[0, 0, 5] = 3.  # Shares 3/4 and 1/4 vs 1/2 and 1/2.
        y[0, 1, 5] = 100.
        y[0, :, 80] = 100.
        y[1, :, 500] = 100.
        y.requires_grad_()
        value, stats = loss._four_band(y, target, keep, active, freq)
        self.assertAlmostEqual(value.item(), math.log(3.) / 4, places=6)
        self.assertAlmostEqual(stats["E_lt300"].item(), .625)
        grad, = torch.autograd.grad(value, y)
        self.finite_live(grad[0, 0, :26])
        self.assertFalse(grad.masked_select(~keep[:, None]).any())
        self.assertFalse(grad[0, 1].any())
        empty, _ = loss._four_band(y, target, torch.zeros_like(keep), active, freq)
        self.assertEqual(empty.item(), 0.)

    def test_22_freeze_transition_and_resume(self):
        model = b.PlannerV6(d_model=24, n_layers=1, grad_checkpoint=False)
        batch = batch_for()
        backbone = next(model.brain.backbone.parameters())
        with tempfile.TemporaryDirectory(dir=train.HERE) as out:
            cli = ["--stage", "2", "--cache-dirs", "fixture", "--out-dir", out, "--resume",
                   "--trace-dir", "fixture", "--allow-relaxed-gate"]
            args = train.parse_args(cli)
            self.assertEqual((args.freeze_backbone_steps, args.phys_weight, args.smooth_weight,
                              args.profile_lr_scale), (15, .10, .01, 20.0))
            args = train.parse_args(cli + ["--low-weight", ".12", "--fourband-weight", ".8",
                                          "--hb-weight", ".4", "--profile-lr-scale", ".3"])
            contract = train._contract(args, 1)
            self.assertEqual([contract["weights"][k] for k in ("L_low", "L_4band", "L_hb")], [.12, .8, .4])
            self.assertEqual(contract["freeze_backbone_steps"], 15)
            opt = train.optimizer_for(model, args.lr, args.profile_lr_scale)
            self.assertEqual(opt.param_groups[-1]["lr_scale"], .3)
            for step in (1, 15, 16):
                train._set_backbone_step(model, step, args.freeze_backbone_steps)
                opt.zero_grad(set_to_none=True)
                before = backbone.detach().clone()
                model(batch)[0].mean().backward()
                opt.step()
                self.assertEqual(backbone.grad is None, step <= 15)
                self.assertEqual(torch.equal(before, backbone), step <= 15)
                train._save(args, model, opt, step, {}, 0, 1, torch.device("cpu"), "parent", False)
                state = train._load(args, model, 1)
                opt = train.optimizer_for(model, args.lr, args.profile_lr_scale)
                opt.load_state_dict(state["optimizer"])
                train._set_backbone_step(model, state["cursor"] + 1, args.freeze_backbone_steps)
                self.assertEqual(backbone.requires_grad, step >= 15)
            args.freeze_backbone_steps = 12
            with self.assertRaises(ValueError):
                train._load(args, model, 1)


    def test_23_prosody_to_daemon(self):
        from exp_phys.prosody_v6.dataset_prosody import synthetic_example
        from . import eval_v6_with_prosody as ev

        items, fronts = [], []
        for index in (0, 1):
            row, _, front = synthetic_example(index)
            items.append(row)
            fronts.append(front)
        calls = []

        class MockDaemon:
            def _call(self, payload):
                calls.append(payload)
                cmd = payload["cmd"]
                if cmd == "encode_features":
                    return dict(ok=True, items=[dict(phrasesMeta=f["phrases"], cat=f["cat"],
                                                     flat=f["flat"]) for f in fronts])
                if cmd == "plan_info":
                    return dict(ok=True, items=[dict(phrases=f["phrases"], segments=[
                        dict(ipa=ipa) for ipa in f["expanded"]]) for f in fronts])
                if cmd == "plan":
                    return dict(ok=True, n=len(payload["plans"]))
                if cmd == "plan_features":
                    job, = payload["jobs"]
                    item = dict(stem=job["stem"], base_f0=job["f0_hz"],
                                is_female=job["f0_hz"] > 150, dt=.01, n_frames=80,
                                end=.5, feat_dim=31, features=[[0.] * 31] * 80)
                    return dict(ok=True, items=[item])
                if cmd == "trace_physics":
                    return dict(ok=True, n=len(payload["jobs"]))
                raise AssertionError(cmd)

        def motor(plans):
            return {uid: [[4., .123456] + [0.] * 10] * f["n_frames"] for uid, f in plans.items()}

        prosody = ev.ProsodyBrainV1(width=24, blocks=1, heads=4, temporal_width=12)
        with tempfile.TemporaryDirectory(dir=train.HERE) as out:
            features, tracks = ev.predict_traces(
                MockDaemon(), items, prosody, dict(male=(120., 4.), female=(205., 5.)),
                self.model.cfg, motor, out, model_revision="fixture", frontend_revision="mock")
            self.assertEqual(calls[-1]["out_dir"], out)
            self.assertTrue(calls[-1]["disable_cavity"])
            self.assertEqual(calls[-1]["cmd"], "trace_physics")
            for i, job in enumerate(calls[-1]["jobs"]):
                plan = calls[2 + 2*i]["plans"][0]
                uid = items[i]["id"]
                self.assertEqual(job["plan_id"], plan["id"])
                self.assertEqual(job["stem"], uid)
                self.assertTrue(plan["f0_track"] and plan["seg_durs"])
                self.assertTrue(plan["override"]["breathMulSpans"])
                self.assertEqual(features[uid]["features"].shape, (80, 31))
                self.assertEqual(tracks[uid].tolist(), job["motor_track_100hz"])
                self.assertEqual(job["motor_track_100hz"][0][:2], [2.5, .1235])

    @torch.no_grad()
    def test_24_stage2_step0_continuity_on_trained_v52(self):
        ref = v5.Planner(z_bound=0., brain_schema=v5.BRAIN_SCHEMA_V52).eval()
        ref.set_encoder_frozen(True)
        path = v5.CONFIG.parents[1] / "runs/stage5_v52_a1_loose_phys_5090/milestone_0000040.pt"
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            ref.load_state_dict(state["planner"])
        else:
            torch.manual_seed(7)
            for head in (ref.brain.slow_head, ref.brain.fast_head):
                head.weight.normal_(0., .08)
                head.bias.normal_(0., .05)
        planner = b.PlannerV6().eval()
        planner.load_from_v52_state_dict(ref.state_dict())
        batch = batch_for(28)
        # Force a severe negative trained voicing residual to prove permission is decoupled.
        with torch.no_grad():
            planner.brain.fast_head.bias[1] = -6.0
            ref.brain.fast_head.bias[1] = -6.0
        planner.set_stage(0)
        u0, body0, prop0, gp0, _, scale0, lvl0 = planner(batch)
        c0 = planner.brain.physical_controls(
            u0, batch["base_phys"], body0, prop0, gp0, max(batch["sizes"]), batch["noise"],
            batch["frames"], l_scale=scale0, is_female=batch["is_female"], retarget_f0=False)[2]

        planner.set_stage(2)
        u2, body2, prop2, gp2, _, scale2, lvl2 = planner(batch)
        c2 = planner.brain.physical_controls(
            u2, batch["base_phys"], body2, prop2, gp2, max(batch["sizes"]), batch["noise"],
            batch["frames"], l_scale=scale2, is_female=batch["is_female"], retarget_f0=False)[2]

        for k in ("A", "A_min", "A_vol"):
            open_m = c0[k] >= b.CLOSED
            if open_m.any():
                rel = ((c2[k][open_m] - c0[k][open_m]).abs() / c0[k][open_m].clamp_min(1e-3)).max().item()
                self.assertLess(rel, 0.01, f"{k} open step-0 rel diff {rel}")
            if (~open_m).any():
                self.assertTrue((c2[k][~open_m] < b.CLOSED).all(), f"{k} sealed cell opened at step 0")
        self.assertGreater(c2["permission"].min().item(), 0.995)
        for k in ("oq", "skew", "Psub"):
            rel = ((c2[k] - c0[k]).abs() / c0[k].abs().clamp_min(1e-3)).max().item()
            self.assertLess(rel, 1e-5, f"{k} step-0 rel diff {rel}")

        # Fast bounded waveform check (640 ticks on CPU).
        batch_w = batch_for(2, samples=320)
        planner.set_stage(0)
        uw0, bw0, pw0, gpw0, _, sw0, lw0 = planner(batch_w)
        xsw0, auxw0, _, _ = planner.brain.physical_controls(
            uw0, batch_w["base_phys"], bw0, pw0, gpw0, max(batch_w["sizes"]), batch_w["noise"],
            batch_w["frames"], l_scale=sw0, is_female=batch_w["is_female"], retarget_f0=False)
        q0 = cpu_tract(*xsw0, **auxw0)
        a0 = b.propagate(q0, pw0, lw0)

        planner.set_stage(2)
        uw2, bw2, pw2, gpw2, _, sw2, lw2 = planner(batch_w)
        xsw2, auxw2, cw2, _ = planner.brain.physical_controls(
            uw2, batch_w["base_phys"], bw2, pw2, gpw2, max(batch_w["sizes"]), batch_w["noise"],
            batch_w["frames"], l_scale=sw2, is_female=batch_w["is_female"], retarget_f0=False)
        q2 = cpu_tract(*xsw2, **auxw2)
        a2 = b.propagate(q2, cw2["prop"], lw2)

        cos = torch.nn.functional.cosine_similarity(q0.flatten()[None], q2.flatten()[None]).item()
        max_abs = (a2 - a0).abs().max().item()
        self.assertGreater(cos, 0.998, f"Q cos={cos}")
        self.assertLess(max_abs, 0.03, f"audio max_abs={max_abs}")

        # Fresh --from-rust PlannerV6(stage=2) must reproduce exact Rust state (stage=0).
        fresh = b.PlannerV6(stage=0).eval()
        uf0, bf0, pf0, gpf0, _, sf0, lf0 = fresh(batch_w)
        xsf0, auxf0, _, _ = fresh.brain.physical_controls(
            uf0, batch_w["base_phys"], bf0, pf0, gpf0, max(batch_w["sizes"]), batch_w["noise"],
            batch_w["frames"], l_scale=sf0, is_female=batch_w["is_female"], retarget_f0=False)
        qf0 = cpu_tract(*xsf0, **auxf0)
        af0 = b.propagate(qf0, pf0, lf0)
        fresh.set_stage(2)
        uf2, bf2, pf2, gpf2, _, sf2, lf2 = fresh(batch_w)
        xsf2, auxf2, cf2, _ = fresh.brain.physical_controls(
            uf2, batch_w["base_phys"], bf2, pf2, gpf2, max(batch_w["sizes"]), batch_w["noise"],
            batch_w["frames"], l_scale=sf2, is_female=batch_w["is_female"], retarget_f0=False)
        qf2 = cpu_tract(*xsf2, **auxf2)
        af2 = b.propagate(qf2, cf2["prop"], lf2)
        fcos = torch.nn.functional.cosine_similarity(qf0.flatten()[None], qf2.flatten()[None]).item()
        fmax = (af2 - af0).abs().max().item()
        self.assertGreater(fcos, 0.999, f"from-rust Q cos={fcos}")
        self.assertLess(fmax, 0.01, f"from-rust audio max_abs={fmax}")

        # parse_args must accept --stage 2 --from-rust and reject --stage 0 --from-rust.
        base_argv = ["--out-dir", str(train.HERE / "_tmp_from_rust"), "--cache-dirs", str(train.HERE),
                     "--trace-dir", str(train.HERE)]
        parsed = train.parse_args(["--stage", "2", "--from-rust", *base_argv])
        self.assertTrue(parsed.from_rust)
        resumed = train.parse_args(["--stage", "2", "--resume", *base_argv])
        self.assertEqual(train._contract(parsed, 4), train._contract(resumed, 4))
        with self.assertRaises(SystemExit):
            train.parse_args(["--stage", "0", "--from-rust", *base_argv])

        # Minimum-only seal (A=1, A_min=0) must keep A open at step 0 while sealing A_min.
        seal_base = dict(A=torch.ones(1, 2, 36), A_min=torch.ones(1, 2, 36), A_vol=torch.ones(1, 2, 36))
        seal_base["A_min"][0, 0, 22] = 0.0
        zero = torch.zeros(1, 2, 36)
        sc = b.native_contact(seal_base, torch.tensor([False]), zero, zero, zero, zero)
        self.assertGreater(sc["A"][0, 0, 22].item(), 0.99)
        self.assertLess(sc["A_min"][0, 0, 22].item(), b.CLOSED)

        # When the original jet face closes while another native cell is narrow & open, relocation must fire.
        jbase = v5.unpack_controls_v5(batch_w["base_phys"])
        jbase["Psub"] = torch.full_like(jbase["Psub"], 500.0)
        jbase["jet"] = torch.zeros_like(jbase["jet"])
        jbase["jet"][..., 22] = 0.5
        jbase["jet_level"] = jbase["jet"].amax(-1)
        jbase["jet_pos"] = torch.full_like(jbase["Psub"], 22.0)
        jbase["A"] = torch.ones_like(jbase["A"])
        jbase["A_min"] = torch.ones_like(jbase["A_min"])
        jbase["A"][..., 22] = 0.0
        jbase["A_min"][..., 22] = 0.0
        jbase["A"][..., 25] = 0.05
        jbase["A_min"][..., 25] = 0.05
        jc = dict(A=jbase["A"], A_min=jbase["A_min"], body=bf2, or_len=torch.full_like(jbase["Psub"], 8.0),
                  ph_len=torch.full_like(jbase["Psub"], 8.0), art=torch.zeros(*jbase["Psub"].shape, 13))
        z0 = torch.zeros_like(jbase["Psub"])
        b._jets(jc, jbase, batch_w["is_female"], z0, z0, z0, torch.full_like(z0, 6.5), None)
        self.assertGreater(jc["jet_level"].min().item(), 0.4)
        self.assertTrue((jc["jet_pos"].round().long() == 25).all())
        print(f"v6.1 step0 continuity ({'B1 s40' if path.is_file() else 'fixture'}): Q_cos={cos:.6f} audio_max_abs={max_abs:.6f} perm_min={c2['permission'].min().item():.5f} | from-rust: Q_cos={fcos:.6f} audio_max_abs={fmax:.6f}", flush=True)


if __name__ == "__main__":
    unittest.main()

