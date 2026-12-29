#!/usr/bin/env python3
"""Focused CPU regression checks for the Stage 5 v5.1 training contract."""
import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import torch

import diag_v51_grads as diag
import train_diff_brain_v5 as train
from diff_motor_brain_v5 import BASE_PHYS_V5_DIM, DiffMotorBrainV5, Planner, unpack_controls_v5, w
from loss_v4 import LossV4, physical_trust_region_loss


def _offline_wavlm():
    """Allow real WavLM12Match construction with synthetic features and no downloads."""
    model = torch.nn.Module()
    model.encoder = Mock(layers=range(12))
    transformers = Mock()
    transformers.AutoModel.from_pretrained.return_value = model
    return patch.dict("sys.modules", transformers=transformers)


def _sidecar(n, frames):
    packed = torch.zeros(n, frames, BASE_PHYS_V5_DIM)
    b = unpack_controls_v5(packed)
    for key in ("A", "A_vol", "A_min", "open_g"):
        b[key].fill_(1.)
    for key, value in dict(ph_len=9., or_len=9., Av=.02, Psub=5000., f0=150.,
                           voicing=.8, abduction=.04, closure_sharp=.5, oq=.55, skew=.65).items():
        b[key].fill_(value)
    b["art"][..., 3] = b["voicing"]
    b["art"][..., 4] = b["abduction"]
    b["art"][..., 7] = .2
    return packed


def _batch():
    refs = torch.zeros(2, 3, 162)
    refs[..., 160] = torch.tensor([[7.], [8.]])
    return dict(ref_mel=torch.zeros(2, 3, 8, 80), mel_mask=torch.ones(2, 3, 8, dtype=torch.bool),
                refs=refs, is_female=torch.tensor([False, True]), plan=torch.zeros(2, 8, 30),
                frames=torch.tensor([16, 14]), plan_lengths=torch.tensor([8, 7]),
                base_phys=_sidecar(2, 16), base_f0_ref=torch.tensor([140., 200.]),
                sizes=[3840, 3360], noise=torch.zeros(2, 7680, 5))


def _training_fixture(args):
    planner, batch = Planner(z_bound=args.encoder_z_bound), _batch()
    planner.brain = DiffMotorBrainV5(d_model=16, n_layers=1)
    batch.update(ids=["a", "b"], texts=["A", "B"], control_hz=200, pcm=torch.randn(2, 3840),
                 lengths=torch.tensor(batch["sizes"]), voiced=torch.ones(2, 8, dtype=torch.bool),
                 pitch_valid=torch.ones(2, 8, dtype=torch.bool), lag=torch.full((2, 8), 480),
                 rho=torch.zeros(2, 8), f0=torch.full((2, 8), 120.))

    def teacher(y, *unused, **kwargs):
        return y.mean()

    return planner, batch, (train._aligned_loss("cpu", args), teacher, teacher)


def _controls(planner, batch, voice):
    u, body, prop, glot, f0, scale, level = voice
    return planner.brain.physical_controls(
        u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
        batch["frames"], f0_target=f0, l_scale=scale, base_f0_ref=batch["base_f0_ref"],
        enrolled_f0=planner.encoder.enrolled_f0)[2:]


class V51Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_frozen_profile_dead_heads_and_zero_trust(self):
        planner, batch = Planner(), _batch()
        with torch.no_grad():
            planner.encoder.encoder.head.bias.fill_(1.)
            planner.brain.fast_head.bias[5:10].fill_(2.)
            planner.brain.fast_head.weight[5:10].fill_(.1)
        planner.set_encoder_frozen(True)
        voice = planner(batch)
        u, body, prop, glot, f0, scale, level = voice
        self.assertEqual(u.shape, (2, 16, 32))
        self.assertNotIn("brain.live_mask", planner.state_dict())
        self.assertFalse(u.any() or planner.last_z.any())
        for key, value in dict(body=body, prop=prop, glot=glot, level=level).items():
            self.assertTrue(torch.equal(value, getattr(planner.encoder, key)), key)
        self.assertTrue(torch.equal(f0, torch.tensor([128., 256.])))
        self.assertTrue(scale.eq(1.).all())
        c, base = _controls(planner, batch, voice)
        phys, stats = physical_trust_region_loss(c, base, batch["frames"], return_stats=True)
        self.assertEqual(phys.item(), 0.)
        self.assertEqual(len(stats), 12)
        for name in ("av", "abduction", "closure_sharp", "burst", "voicing"):
            self.assertEqual(stats[name]["loss"], 0.)
            self.assertEqual(stats[name]["count"], 30)
        (u.sum() + body.sum() + glot.sum() + f0.sum() + planner.last_z.sum()).backward()
        grad = planner.brain.fast_head.weight.grad
        self.assertFalse(grad[5:10].any())
        self.assertTrue(grad[:5].any() and grad[10].any())
        for name, p in planner.encoder.named_parameters():
            self.assertTrue(p.requires_grad and p.grad is not None and not p.grad.any(), name)

    def test_bounded_unfreeze_and_immutable_trust(self):
        planner, batch = Planner(z_bound=.1), _batch()
        with torch.no_grad():
            planner.encoder.encoder.head.bias.fill_(2.)
        planner.set_encoder_frozen(True)
        _, anchor = _controls(planner, batch, planner(batch))
        planner.set_encoder_frozen(False)
        voice = planner(batch)
        u, body, _, glot, f0, scale, _ = voice
        self.assertFalse(u.any())
        d = .1 * planner.last_z.tanh()
        torch.testing.assert_close(scale, 1. + .03 * d[:, 0])
        self.assertTrue((scale - 1).abs().max() <= .003)
        torch.testing.assert_close(body[:, 1], planner.encoder.body[:, 1] + .025 * d[:, 1])
        gap = w.GLOT_V6_NAMES.index("posteriorGap")
        delta = glot[:, gap] - planner.encoder.glot[:, gap]
        self.assertTrue((delta.abs() <= .001).all())
        torch.testing.assert_close(delta, .01 * d[:, -4])
        torch.testing.assert_close(f0, planner.encoder.enrolled_f0 * (.12 * d[:, -1]).exp2())
        torch.testing.assert_close(planner.last_l_cm_penalty, planner.last_z[:, 0].square().mean())
        c, base = _controls(planner, batch, voice)
        for key in ("ph_len", "or_len", "f0_hz"):
            self.assertTrue(torch.equal(base[key], anchor[key]), key)
            self.assertFalse(torch.equal(c[key], base[key]), key)
        torch.testing.assert_close(base["f0_hz"][:, 0], 150. * planner.encoder.enrolled_f0 / batch["base_f0_ref"])
        phys, stats = physical_trust_region_loss(c, base, batch["frames"], return_stats=True)
        self.assertGreater(stats["length"]["loss"], 0.)
        phys.backward()
        self.assertTrue(planner.encoder.encoder.head.bias.grad[:2].ne(0).all())

    def test_dynamic_group_masks_and_legacy_call(self):
        batch, planner = _batch(), Planner()
        unpack_controls_v5(batch["base_phys"])["voicing"][:, 0] = 0.
        c, base = _controls(planner, batch, planner(batch))
        for key, scale in (("Av", .01), ("abduction", .01), ("closure_sharp", .02), ("voicing", .05)):
            c[key] = c[key] + scale
        c["art"][..., 7] += .05
        phys, stats = physical_trust_region_loss(c, base, batch["frames"], return_stats=True)
        self.assertAlmostEqual(phys.item(), 2.5, places=5)
        for name in ("av", "closure_sharp", "abduction", "burst", "voicing"):
            self.assertEqual(stats[name]["count"], 28 if name in ("av", "closure_sharp") else 30)
        legacy = torch.zeros(2, 16, 94)
        legacy[..., :36] = base["A"]
        for i, k in ((72, "Psub"), (74, "f0_hz"), (75, "voicing"), (76, "oq"), (77, "skew"),
                     (80, "ph_len"), (81, "or_len")):
            legacy[..., i] = base[k]
        old = {k: base[k] for k in ("A", "Psub", "f0_hz", "oq", "skew", "ph_len", "or_len", "jet_pos")}
        value, stats = physical_trust_region_loss(old, legacy, is_female=batch["is_female"], return_stats=True)
        self.assertEqual((value.item(), len(stats)), (0., 7))

    def test_lr_resume_and_wer(self):
        planner, args = Planner(), train.parse_args(["--train"])
        legacy = torch.optim.AdamW(planner.parameters(), lr=args.lr)
        encoder = planner.encoder.encoder.head.bias
        brain = planner.brain.fast_head.bias
        encoder.grad, brain.grad = torch.ones_like(encoder), -torch.ones_like(brain)
        legacy.step()
        opt = train._optimizer(planner, args)
        train._restore_optimizer(opt, legacy.state_dict(), planner)
        for step in (65, 66):
            lr = train._set_step(args, planner, opt, step, 200)
            rates = {g["name"]: g["lr"] for g in opt.param_groups}
            self.assertEqual(rates, dict(brain=lr, encoder=0. if step == 65 else .05 * lr))
            self.assertEqual(planner.freeze_deltas, step == 65)
        restored = train._optimizer(planner, args)
        train._restore_optimizer(restored, opt.state_dict(), planner)
        for p in (encoder, brain):
            self.assertTrue(torch.equal(restored.state[p]["exp_avg"], legacy.state[p]["exp_avg"]))
        lr = train._set_step(args, planner, restored, 100, 200)
        self.assertEqual(restored.param_groups[1]["lr"], .05 * lr)
        baseline = dict(utmosv2=3., wer=.1, true_flutter=.05)
        current = dict(baseline, wer=.106)
        self.assertFalse(train._guard(args, current, baseline))
        args.early_stop_max_wer_rise = .005
        self.assertTrue(train._guard(args, current, baseline))
        self.assertFalse(train._guard(args, current, dict(baseline, wer=.105)))

    def test_mutual_pitch_and_logging_only_bce(self):
        valid = torch.tensor([[True] * 7 + [False]])
        voiced = torch.tensor([[True] * 6 + [False, True]])
        base = dict(Psub=torch.ones(1, 16), voicing=torch.ones(1, 16), f0_hz=torch.full((1, 16), 100.))
        base["voicing"][0, 2:6:2] = torch.tensor([0., .5])
        base["f0_hz"][0, 6] = 10.
        batch = dict(pcm=torch.randn(1, 3840), sizes=[3840], control_hz=200, frames=torch.tensor([16]),
                     base_phys=base, voiced=voiced, pitch_valid=valid, lag=torch.full((1, 8), 480),
                     rho=torch.zeros(1, 8), f0=torch.tensor([[100., 50., 50., 50., 10., 0., 50., 50.]]))
        pred = torch.full((1, 16), 200., requires_grad=True)
        logits = torch.ones_like(pred, requires_grad=True)
        weights = dict(pitch=.05, bce_v=0.)
        criterion = LossV4(weights=weights)
        weights["pitch"] = 1.
        terms = criterion(batch["pcm"], batch, dict(f0_hz=pred, v_logit=logits))
        self.assertEqual(terms["pitch"].item(), 12.)
        self.assertAlmostEqual(terms["loss"].item(), .6)
        self.assertAlmostEqual(terms["bce_v"].item(), math.log1p(math.exp(-1)) + 1 / 7, places=6)
        terms["loss"].backward()
        self.assertEqual(pred.grad.nonzero().tolist(), [[0, 0]])
        self.assertIsNone(logits.grad)

    def test_active_cmn_eq_and_raw_silence(self):
        pcm = torch.zeros(2, 9600)
        pressure = torch.zeros(2, 40)
        pressure[:, :12] = 1.
        batch = dict(pcm=pcm, sizes=[9600, 6720], frames=torch.tensor([40, 28]), control_hz=200,
                     base_phys=dict(Psub=pressure), target_sr=[48000, 24000])

        def measure(*, eq=True, leak=False, transient=False, **flags):
            # The raw target is quiet, so Q starts at knot 12. A shared time
            # envelope makes a fixed per-bin EQ static after mel projection too.
            spectra = [torch.zeros(2, (pcm.size(1) - 2048) // 512 + 1, 1025)]
            for n in train.loss.v3.FFTS_V3:
                hop = n // 4
                t = torch.arange((pcm.size(1) - n) // hop + 1)[None, :, None]
                freq = torch.arange(n // 2 + 1)[None, None, :]
                tilt = torch.sin(.07 * freq + torch.tensor([0., 2.])[:, None, None])
                active = t * hop < 12 * 240
                x = (10. + t % 7) * (1. + .2 * tilt)
                y = x * tilt.exp() if eq else x
                if transient:
                    y = y * (1. + (t == 0))
                spectra.extend((torch.where(active, y, 1. if leak else 1e-6),
                                torch.where(active, x, 1e-6)))
            with patch.object(train.loss.v2, "_stft", side_effect=spectra):
                return LossV4(**flags)(pcm, batch)

        mel = measure(cmn_mel=True)
        mr = measure(cmn_mrstft=True)
        self.assertGreater(mel["mrstft"], .1)
        self.assertGreater(mr["mel"], .1)
        raw_leak = measure(eq=False, leak=True)
        leak = measure(cmn_mel=True, cmn_mrstft=True, leak=True)
        transient = measure(cmn_mel=True, cmn_mrstft=True, transient=True)
        for name, terms in (("mel", mel), ("mrstft", mr)):
            self.assertLess(terms[name], 2e-6)
            self.assertGreater(transient[name], .01)
            self.assertGreater(leak[name], .1)
            torch.testing.assert_close(leak[name], raw_leak[name], atol=2e-6, rtol=0.)

    def test_all_silent_cmn(self):
        x = torch.zeros(1, 3840)
        batch = dict(pcm=x, sizes=[3840], frames=torch.tensor([8]), base_phys=dict(Psub=torch.zeros(1, 8)))
        criterion = LossV4(cmn_mel=True, cmn_mrstft=True)
        for level in (0., .01):
            y = (level * torch.randn_like(x)).requires_grad_()
            terms = criterion(y, batch)
            self.assertEqual(terms["q_mel"], 4)
            for name in ("mel", "mrstft"):
                self.assertTrue(torch.isfinite(terms[name]))
                self.assertEqual(terms[name] > 0, level > 0)
            terms["loss"].backward()
            self.assertTrue(torch.isfinite(y.grad).all())

    def test_ssl_weights_and_disabled_gradient(self):
        match = train.loss.v3.WavLM12Match
        for weights in ((1., 2.), (0., 0., 0.), (-1., 1., 1.), (1., math.inf, 1.), (1., 1., math.nan)):
            with self.assertRaises(ValueError):
                match("cpu", band_weights=weights)
        with self.assertRaises(ValueError):
            match("cpu", cmn="lo")
        with _offline_wavlm():
            baseline = match("cpu")
            ssl = match("cpu", band_weights=(0., 4., 6.))
        self.assertEqual(ssl.band_weights, (0., .4, .6))
        valid = torch.ones(1, 5, dtype=torch.bool)
        baseline.features = ssl.features = lambda wav, sizes: (wav, valid, sizes)
        pred, target = torch.randn(2, 1, 5, 3, 8)
        lo, mid, hi = (1. - torch.nn.functional.cosine_similarity(pred, target, dim=-1)).unbind(-1)
        torch.testing.assert_close(baseline(pred, target, [5], ["a"], use_cache=False),
                                   (.25 * lo + .35 * mid + .40 * hi).mean(), rtol=0., atol=0.)
        # A disabled low band must have neither a direct gradient nor a 0 * NaN term.
        pred[:, :, 0] = target[:, :, 0] = math.nan
        value = ssl(pred.requires_grad_(), target, [5], ["a"], use_cache=False)
        torch.testing.assert_close(value, (.4 * mid + .6 * hi).mean())
        value.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertFalse(pred.grad[:, :, 0].any())
        self.assertTrue((pred.grad[:, :, 1:].abs().sum((0, 1, 3)) > 0).all())

    def test_ssl_cmn_valid_frames_and_cache(self):
        sizes, ids = [6, 4, 0], ["a", "b", "empty"]
        valid = torch.arange(6)[None] < torch.tensor(sizes)[:, None]
        pred, target = torch.randn(2, 3, 6, 3, 8, dtype=torch.float64)
        for mode in ("mid", "all"):
            with self.subTest(mode=mode), _offline_wavlm():
                ssl = LossV4(use_ssl=True, ssl_cmn=mode, ssl_band_weights=(2, 3, 5)).ssl
                self.assertEqual(ssl.band_weights, (.2, .3, .5))
                ssl.features = lambda wav, sizes: (wav, valid, sizes)
                centered = torch.tensor([mode == "all", True, mode == "all"])
                mask = valid[:, :, None, None] & centered[None, None, :, None]
                offsets = torch.randn(2, 3, 1, 3, 8, dtype=pred.dtype) * 5
                y = (pred + offsets[0] * mask).requires_grad_()
                x = target + offsets[1] * mask
                original = ssl(pred, target, sizes, ids)
                shifted = ssl(y, x, sizes, ids, use_cache=False)
                self.assertTrue(torch.isfinite(shifted))
                torch.testing.assert_close(original, shifted, atol=1e-12, rtol=0.)
                torch.testing.assert_close(ssl(y, target, sizes, ids), original)
                for i, uid in enumerate(ids):
                    torch.testing.assert_close(ssl.targets[uid], target[i, :sizes[i]])
                shifted.backward()
                self.assertTrue(torch.isfinite(y.grad).all())
                self.assertFalse(y.grad[~valid].any())
                if mode == "mid":
                    # The high band still carries its absolute feature direction.
                    y_hi = pred.clone()
                    y_hi[:, :, 2] += offsets[0, :, :, 2]
                    self.assertGreater((ssl(y_hi, target, sizes, ids) - original).abs(), 1e-5)

    def test_train_exclusion_and_pre_crop_f0(self):
        root = Path("cache_v3")
        rows = [dict(id=f"t{i}", speaker="train", split="train", text=chr(65 + i), body="male",
                     samples=9600, ordinary_frames=20, mel_frames=1, shard="s", local=i,
                     offsets=dict(mel=i, plan=0, pcm=0, ordinary=0)) for i in range(7)]
        rows[1]["dataset"] = "other"  # Source metadata takes precedence.
        rows[5]["dataset"] = "expresso"
        val = [dict(rows[0], id="v", split="val", speaker="val", dataset="expresso")]
        pools = {0: [[1, 2], [3], [4], [5]], 1: [[2], [3], [4]], 5: [[2], [3], [4]], 6: [[1], [2], [3]]}
        meta = dict(config=dict(disable_cavity=True, no_cavity=True), gate_passed=True,
                    index=dict(train=rows, val=val), queries=dict(train=[0, 1, 5, 6], val=[0]),
                    references=dict(train=pools, val={0: [1, 2, 3]}),
                    reference_stats=dict(train=torch.arange(7.)[:, None].expand(-1, 162)))
        lengths = {r["id"]: 9600 for r in rows + val}
        args = train.parse_args(["--train", "--cache-dir", str(root), "--exclude-datasets", "expresso",
                                 "--crop-frames", "16"])
        with patch.object(train, "cache_meta", return_value=meta), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_text", side_effect=[json.dumps({"t1": {"dataset": "Expresso"}}),
                                                            "{}", json.dumps(lengths)]), \
                patch.object(train, "blocked_texts", return_value=set()), patch("builtins.print") as log:
            clips, (m,), (ordinary,) = train._training_data(args, rank=0, world=1)
        log.assert_any_call("[train_kept] aligned=1 ordinary=1", flush=True)
        self.assertEqual(m["queries"], dict(train=[0], val=[0]))
        self.assertEqual(ordinary, dict(train=[0], val=[0]))
        self.assertEqual(m["references"], dict(train={0: [[2], [3], [4]]}, val={0: [1, 2, 3]}))
        clips.shards[0, "s"] = dict(ids=[r["id"] for r in rows], mel=torch.zeros(7, 80),
                                    plan=torch.zeros(20, 30), pcm=torch.zeros(9600),
                                    **{k: torch.zeros(20) for k in train.PITCH})
        bp = _sidecar(1, 40)[0]
        full = unpack_controls_v5(bp)
        full["f0"][:20], full["f0"][20:] = 100., 180.
        clips.sidecars[0, "s"] = dict(sex=["male"], offsets=[(0, 40, 40)], base_phys=bp)
        item = clips[0, 0, False, 42]
        self.assertEqual(sorted(item["refs"][:, 0].tolist()), [2., 3., 4.])
        batch = train.to_device(train.collate([item]), "cpu", 42)
        self.assertEqual(batch["base_f0_ref"].item(), 140.)
        self.assertNotEqual(unpack_controls_v5(batch["base_phys"])["f0"].mean().item(), 140.)
        full["voicing"].zero_()
        self.assertEqual(clips[0, 0, False, 42]["base_f0_ref"], 150.)

    def test_diagnostic_weighted_gradients(self):
        args = diag.parse_args(["--unfrozen", "--ssl-weight", "2", "--ctc-weight", ".25"])
        self.assertEqual((args.batch_size, args.ordinary_batch_size), (8, 4))
        self.assertEqual((args.cmn_mel, args.cmn_mrstft, args.ssl_band_weights, args.ssl_cmn),
                         (False, False, (.25, .35, .40), "off"))
        planner, batch, teachers = _training_fixture(args)
        reference = self._measure_both(args, planner, batch, teachers)
        torch.testing.assert_close(reference["slow_head"][-21], torch.tensor(2.))
        torch.testing.assert_close(reference["fast_head"][-11], torch.tensor(2.))

    def test_a1_diagnostic(self):
        flags = ["--cmn-mel", "--cmn-mrstft", "--ssl-band-weights", "0,0.40,0.60",
                 "--ssl-cmn", "mid", "--hf-cons-weight", "0", "--encoder-z-bound", "0"]
        args = diag.parse_args(flags)
        trainer = train.parse_args(["--train", *flags])
        for key in ("cmn_mel", "cmn_mrstft", "ssl_band_weights", "ssl_cmn", "hf_cons_weight"):
            self.assertEqual(getattr(args, key), getattr(trainer, key))
        with _offline_wavlm():
            criterion, ssl, _ = train._teachers("cpu", args)
        self.assertTrue(criterion.cmn_mel and criterion.cmn_mrstft)
        self.assertEqual((ssl.band_weights, ssl.cmn), ((0., .4, .6), "mid"))
        planner, batch, (_, _, ctc) = _training_fixture(args)

        def features(wav, sizes):
            frames = [n // 240 for n in sizes]
            bands = wav.reshape(len(wav), -1, 3, 80)
            return bands, train.loss.v2._mask(torch.tensor(frames), bands.size(1)), frames

        ssl.features = features
        reference = self._measure_both(args, planner, batch, (criterion, ssl, ctc))
        self.assertTrue(reference["slow_head"].any())
        self.assertEqual(ssl.targets, {})  # Crops must never populate the utterance cache.

    def _measure_both(self, args, planner, batch, teachers):
        planner.set_encoder_frozen(not args.unfrozen)
        reference = None
        for domain in ("aligned", "ordinary"):
            if domain == "ordinary":
                del batch["pcm"]
            voice = planner(batch)
            c, base = _controls(planner, batch, voice)
            u = voice[0]
            y = (u[..., 0] + u[..., 21]).repeat_interleave(240, dim=1) + .01 * torch.randn(2, 3840)
            with patch("builtins.print") as log:
                reference = diag.measure(args, planner, batch, (y, c, base, u), teachers, reference)
            self.assertEqual(log.call_count, 8 if domain == "aligned" else 5)
            self.assertEqual("encoder=" in log.call_args_list[0].args[0], args.unfrozen)
            self.assertIn("cos(ssl,", log.call_args_list[0].args[0])
        return reference

    def test_clipping_and_displacement_across_unfreeze(self):
        args = train.parse_args(["--train"])
        planner, batch, teachers = _training_fixture(args)
        opt = train._optimizer(planner, args)
        with torch.no_grad():
            planner.encoder.encoder.head.bias.fill_(.3)

        def tract(*xs, **aux):
            # Cheap differentiable source for testing the CPU optimizer path.
            return aux["glot_ctrl"]["f0_hz"].repeat_interleave(240, dim=1)

        for step, cap in ((65, 1.), (66, .25)):
            if step == 66:
                del batch["pcm"]
            train._set_step(args, planner, opt, step, 200)
            before = torch.nn.utils.parameters_to_vector(planner.parameters()).detach()
            with patch.object(train, "propagate", lambda q, *unused: q):
                terms = train.update(args, planner, planner, tract, batch, teachers, opt)
            after = torch.nn.utils.parameters_to_vector(planner.parameters()).detach()
            torch.testing.assert_close(terms["param_delta"], (after - before).norm())
            self.assertGreater(terms["param_delta"].item(), 0.)
            self.assertGreater(terms["grad_norm"].item(), cap)
            grads = torch.cat([p.grad.flatten() for p in planner.parameters()])
            self.assertAlmostEqual(grads.norm().item(), cap, places=5)
            self.assertEqual(terms["enc_l2"].item() > 0., step == 66)

    def test_detach_f0_waveform(self):
        args = train.parse_args(["--train", "--detach-f0-waveform"])
        self.assertTrue(args.detach_f0_waveform)
        planner, batch, _ = _training_fixture(args)
        planner.set_encoder_frozen(True)
        voice = planner(batch)
        u, body, prop, glot, f0, scale, level = voice
        _, aux_raw, c_raw, _ = planner.brain.physical_controls(
            u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
            batch["frames"], f0_target=f0, l_scale=scale, is_female=batch["is_female"],
            base_f0_ref=batch.get("base_f0_ref"), enrolled_f0=planner.encoder.enrolled_f0,
            detach_f0_waveform=False)
        _, aux_det, c_det, base_det = planner.brain.physical_controls(
            u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
            batch["frames"], f0_target=f0, l_scale=scale, is_female=batch["is_female"],
            base_f0_ref=batch.get("base_f0_ref"), enrolled_f0=planner.encoder.enrolled_f0,
            detach_f0_waveform=True)
        torch.testing.assert_close(aux_det["glot_ctrl"]["f0_hz"], aux_raw["glot_ctrl"]["f0_hz"], rtol=0, atol=0)
        torch.testing.assert_close(c_det["f0_hz"], c_raw["f0_hz"], rtol=0, atol=0)
        self.assertFalse(aux_det["glot_ctrl"]["f0_hz"].requires_grad)
        self.assertTrue(aux_raw["glot_ctrl"]["f0_hz"].requires_grad)
        self.assertTrue(c_det["f0_hz"].requires_grad)
        # Waveform loss sees zero f0 gradient, while L_pitch still updates fast_head row 0.
        planner.zero_grad(set_to_none=True)
        aux_det["glot_ctrl"]["f0_hz"].sum()  # detached leaf
        w_loss = (aux_det["glot_ctrl"]["f0_hz"] + c_det["Psub"]).sum()
        w_loss.backward(retain_graph=True)
        self.assertEqual(planner.brain.fast_head.bias.grad[0].item(), 0.)
        planner.zero_grad(set_to_none=True)
        target = c_det["f0_hz"].detach() * 1.2
        ((c_det["f0_hz"] - target).square().mean()).backward()
        self.assertGreater(planner.brain.fast_head.bias.grad[0].abs().item(), 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
