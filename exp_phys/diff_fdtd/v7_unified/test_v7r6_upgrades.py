"""Focused v7r6 contracts. The carrier and manifest checks also run without torch."""
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import pack_gt_realf0_ref_bundle as gt

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from exp_phys.prosody_v6 import render_prosody_v2_ab as render
    from . import brain_v7 as v7
    from . import distill_d1_v7 as d1
    from . import teacher_enc_v7 as teacher
    from .test_distill_d1_v7 import options, planner, teacher_checkpoint
    from .test_teacher_enc_v7 import TinyWavLM, _options
    from .test_v7_unified import mixed


class TestBundleContracts(unittest.TestCase):
    def test_full_log_carrier_and_wire_column(self):
        f = np.array([0, 101.23456, 160., 77., 0., 250., 0.], np.float32)
        voiced = np.array([False, True, True, False, False, True, False])
        valid = np.array([False, True, True, True, True, True, False])
        original = [x.copy() for x in (f, voiced, valid)]
        for body, length in (("male", 13), ("female", 14)):
            plan = np.ones((7, 30), np.float32)
            bp = np.ones((length, gt.wire.BASE_PHYS_V5_DIM), np.float32)
            gt.inject_f0(plan, bp, body, f, voiced, valid)
            hz = bp[:, gt.wire.BASE_PHYS_V5_SLICES["f0"][0]]
            self.assertTrue((hz > 0).all())
            np.testing.assert_array_equal(hz[::2][voiced], f[voiced])
            self.assertTrue((hz[:3] == f[1]).all() and (hz[10:] == f[5]).all())
            np.testing.assert_allclose(hz[[3, 7]], [math.sqrt(f[1]*160), 200.], rtol=1e-6)
            np.testing.assert_allclose(np.exp2(plan[:, 0])*gt.wire.BASE[body], hz[::2], rtol=2e-7)
            self.assertTrue((plan[:, 1:] == 1).all())
        for x, y in zip(original, (f, voiced, valid)):
            np.testing.assert_array_equal(x, y)
        with self.assertRaisesRegex(ValueError, "voiced knot"):
            gt.build_f0_carrier(f, np.zeros_like(voiced), valid, 13)

    def test_enrollment_is_seed_locked_disjoint_and_scoped(self):
        ids = ["a", "other", "b_mic1", "b_mic2", "c", "d"]
        texts = ["Hello world", " ＨＥＬＬＯ   world ", "two", "three", "four", "five"]
        data = dict(ids=ids*2, texts=texts*2, speaker_ids=["s"]*12,
                    caches=["c1"]*6 + ["c2"]*6)
        groups = gt.enrollment_indices(data, 17)
        self.assertEqual(groups, gt.enrollment_indices(data, 17))
        for q, group in enumerate(groups):
            items = (q, *group)
            self.assertEqual({i//6 for i in items}, {q//6})
            self.assertEqual(len({gt.text_key(data["texts"][i]) for i in items}), 4)
            self.assertEqual(len(set().union(*(gt.source_keys(data, i) for i in items))), 4)
        data["speaker_ids"][0] = "lonely"
        with self.assertRaisesRegex(ValueError, "3 disjoint"):
            gt.enrollment_indices(data, 17)


@unittest.skipIf(torch is None, "requires the Superpod torch environment")
class TestUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(711)

    def test_r5_default_identity_and_shortest_wide_lengths(self):
        batch = mixed()
        rust = planner()
        rust.set_stage(0)
        explicit = planner(tract_len_radius=.03, contact_bias=6.5, enable_ref_encoder=False)
        explicit.load_state_dict(rust.state_dict(), strict=True)
        self.assertFalse(hasattr(explicit.brain, "ref_encoder"))
        with torch.no_grad():
            baseline, ref, _, _ = rust(batch)
            y, controls, _, u = explicit(batch)
            self.assertEqual(u.count_nonzero(), 0)
            self.assertTrue(torch.equal(y, baseline))
            for key in ("A", "A_min", "A_vol", "ph_len", "or_len", "contact_i", "f0_hz", "q"):
                self.assertTrue(torch.equal(controls[key], ref[key]), key)
            wide = planner(tract_len_radius=.06, contact_bias=3.5, dyn6_mode="wide")
            y, controls, _, _ = wide(batch)
            self.assertTrue(torch.equal(y, baseline))
            for key in v7.DYNAMIC:
                self.assertTrue(torch.equal(controls[key], ref[key]), key)
            wide.brain.slow_head.bias[16:18].fill_(-100.)
            _, controls, _, _ = wide(batch)
            for key in ("ph_len", "or_len"):
                torch.testing.assert_close(controls[key], ref[key]*math.exp(-.06))
            self.assertLess(controls["stats"][:, 7].max(), v7.CFL)

    def test_centered_contact_and_legacy_gain(self):
        a = torch.full((1, 2, 36), .99*v7.CLOSED)
        a[:, :, 0] = 0.
        b = dict(A=a, A_min=a, A_vol=a)
        gain_input = torch.full_like(a, math.atanh(1 / 1.05))
        zero = torch.zeros_like(a)
        def contact(delta, bias):
            return v7._contact(b, gain_input, gain_input, delta, zero, torch.ones(1), bias)

        legacy = contact(zero, 6.5)
        gain = .45*gain_input.tanh() + .60*gain_input.tanh()
        want = a + (a + .25*v7.CLOSED)*(gain*(1 - torch.full_like(a, 6.5).sigmoid())).expm1()
        self.assertTrue(torch.equal(legacy["A"], want))
        sealed = contact(zero, 3.5)
        for key in ("A", "A_min"):
            self.assertTrue(torch.equal(sealed[key], a))
        delta = torch.full_like(a, -.5, requires_grad=True)
        opened = contact(delta, 3.5)["A"]
        self.assertTrue((opened > a).all())
        opened.sum().backward()
        self.assertTrue(torch.isfinite(delta.grad).all() and (delta.grad < 0).all())

    def test_filtered_guards_and_lag_gradients(self):
        loss = teacher.LossTeacherD1(TinyWavLM())
        weights = dict(teacher.WEIGHTS, voiced_period=.05, L_vowel=.04, L_event=.075)
        batch = mixed(48)
        n = batch["sizes"][0]
        x = (.1 * torch.sin(torch.arange(n) * (2*math.pi*150/48000))).repeat(2, 1).requires_grad_()
        y = (.02 * torch.randn_like(x)).requires_grad_()
        fx = torch.full((2, 24), 150., requires_grad=True)
        fy = torch.full((2, 48), 150., requires_grad=True)
        batch.update(pcm=x, f0=fx, voiced=fx > 55., pitch_valid=fx > 55.)
        base = planner().brain._base(batch["base_phys"], batch["is_female"])
        base["art"].zero_()
        base["vowel"].zero_()
        base["voicing"].zero_()
        def terms():
            return loss._spectral(y, batch, base, weights=weights, controls=dict(f0_hz=fy))

        empty = terms()
        keys = ("voiced_period", "L_vowel", "L_event")
        for key in keys:
            self.assertEqual(float(empty[key]), 0.)
        base["vowel"].fill_(1.)
        base["voicing"].fill_(1.)
        base["A_min"][:, 15:20, 2] = 0.
        live = terms()
        for key in keys:
            self.assertGreater(live[key], 0.)
            grad, *detached = torch.autograd.grad(live[key], (y, x, fx, fy),
                                                  allow_unused=True, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            self.assertEqual(detached, [None]*3)
        batch["voiced"].zero_()
        self.assertEqual(terms()["voiced_period"], 0.)
        for key in teacher.PITCH_KEYS:
            del batch[key]
        base["f0_hz"].fill_(150.)
        self.assertGreater(terms()["voiced_period"], 0.)

    def test_measured_pitch_only_and_detached_waveform(self):
        batch = mixed()
        batch["pcm"] = torch.randn(2, 4320)*.02
        batch["f0"] = torch.full((2, 9), 110., requires_grad=True)
        batch["pitch_valid"] = torch.ones(2, 9, dtype=torch.bool)
        batch["voiced"] = torch.zeros_like(batch["pitch_valid"])
        batch["voiced"][:, 1:4] = True
        model = planner()
        y, c, base, u = model(batch)
        self.assertIsNone(torch.autograd.grad(y.sum(), c["f0_hz"], retain_graph=True, allow_unused=True)[0])
        loss = teacher.LossTeacherD1(TinyWavLM())
        target = loss.target_features(batch["pcm"], batch["sizes"])
        terms, _ = loss(y, batch, c, base, u, target, model.brain.static_profiles,
                        weights=dict(teacher.WEIGHTS, pitch=.1))
        live, measured = torch.autograd.grad(terms["pitch"], (c["f0_hz"], batch["f0"]), allow_unused=True)
        self.assertIsNone(measured)
        self.assertGreater(live.abs().sum(), 0.)
        self.assertEqual(live[:, 7:].count_nonzero(), 0)

    def test_enrolled_profiles_and_clip_validation(self):
        model = planner(enable_ref_encoder=True, ref_static_mode="bounded")
        brain = model.brain
        model.set_ref_norm(torch.ones(162), torch.full((162,), 2.))
        batch = mixed()
        batch.update(ref_mel=torch.randn(2, 3, 8, 80).half(),
                     ref_mel_mask=torch.ones(2, 3, 8, dtype=torch.bool), ref_stats=torch.randn(2, 3, 162))
        code = brain.speaker_code(batch)
        self.assertFalse(torch.equal(code[0], code[1]))
        self.assertTrue(all(not m.raw.requires_grad for m in brain.static_profiles))
        with patch.object(brain, "physical_controls", side_effect=StopIteration) as call:
            with self.assertRaises(StopIteration):
                model(batch)
        args, kwargs = call.call_args
        self.assertTrue(torch.equal(kwargs["z"], code))
        self.assertEqual(args[0].count_nonzero(), 0)
        _, _, c, base = brain.physical_controls(*args, **kwargs)
        self.assertTrue(torch.equal(c["body"], brain.body_profile.anchors))
        self.assertTrue(torch.equal(c["ph_len"], base["ph_len"]))
        c["body"][:, brain.body_profile.cols[0]].sum().backward()
        self.assertGreater(brain.ref_static_head.weight.grad.abs().sum(), 0.)
        with torch.no_grad():
            brain.ref_static_head.bias.fill_(100.)
            _, _, c, base = brain.physical_controls(*args, **kwargs)
            for key, m in zip(("body", "glot_params", "prop"), brain.static_profiles):
                x = c[key][:, m.cols]
                self.assertTrue(((x >= m.lo) & (x <= m.hi)).all())
            self.assertTrue(torch.equal(c["or_len"], base["or_len"]))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            brain.speaker_code(dict(batch, ref_mel=batch["ref_mel"][:, :2]))
        batch["ref_mel_mask"][0, 2].zero_()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            brain.speaker_code(batch)

    def test_frozen_teacher_shared_enrollment_and_contract(self):
        modes = dict(enable_ref_encoder=True, ref_static_mode="bounded", contact_bias=3.5,
                     tract_len_radius=.06)
        with tempfile.TemporaryDirectory() as tmp, teacher_checkpoint(tmp, **modes) as (path, state):
            flags = ("--enable-ref-encoder", "--ref-static-mode", "bounded",
                     "--tract-len-radius", ".06", "--contact-bias", "3.5")
            args = options(tmp, "--from-rust", "--teacher-ckpt", str(path), "--u-loss-weight", "1",
                           "--u-only-steps", "7", *flags)
            student = planner(**modes)
            with torch.no_grad():
                student.brain.ref_static_head.bias.fill_(.3)
            frozen = d1._load_teacher(args, student)
            for name in ("ref_encoder", "ref_static_head"):
                module = getattr(student.brain, name)
                self.assertFalse(any(p.requires_grad for p in module.parameters()))
                for key, value in module.state_dict().items():
                    self.assertTrue(torch.equal(value, state["model"][f"planner.brain.{name}.{key}"]))
            contract = d1._contract(args, 1)
            self.assertEqual({k: contract[k] for k in modes}, modes)
            self.assertTrue(contract["bounds"]["centered_seals"])
            with self.assertRaisesRegex(ValueError, "eval-ref-bundle"):
                teacher.eval_enrollment(args, {}, [])
            targs = _options(tmp, *flags)
            self.assertTrue(all(getattr(targs, k) == 0. for k in teacher.EXTRA_LOSSES.values()))
            batch = mixed()
            batch.update(pcm=torch.randn(2, 4320)*.02, ref_mel=torch.randn(2, 3, 8, 80),
                         ref_mel_mask=torch.ones(2, 3, 8, dtype=torch.bool), ref_stats=torch.randn(2, 3, 162))
            seen = []
            def capture(module, inputs, result):
                seen.append((inputs, result["z_mean"]))
            for b in (frozen.brain, student.brain):
                self.addCleanup(b.ref_encoder.register_forward_hook(capture).remove)
            optimizer = d1.train.optimizer_for(student, 3e-4)
            d1.train_step(student, teacher.LossTeacherD1(TinyWavLM()), batch, None, optimizer,
                          teacher_model=frozen, u_w=1., u_only=True, first=True)
            self.assertEqual(len(seen), 2)
            for a, b in zip(seen[0][0], seen[1][0]):
                self.assertIs(a, b)
            self.assertTrue(torch.equal(seen[0][1], seen[1][1]))
            args.contact_bias = 6.5
            with self.assertRaisesRegex(ValueError, "contact_bias"):
                d1._load_teacher(args, student)

    def test_multicache_roundtrip_and_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = {}
            cfg = json.loads(v7.v5.CONFIG.read_text())
            roots = [root / name for name in gt.RATES]
            blocked_text = gt.blocked_panel_rows()[0]["text"]
            for ci, dest in enumerate(roots):
                (dest / gt.wire.SIDECAR).mkdir(parents=True)
                ids = [f"clip{ci}_{j}" for j in range(4)]
                rows = []
                for j, uid in enumerate(ids):
                    features[uid] = torch.ones(1, 768)
                    rows.append(dict(id=uid, text=f"sentence {uid}", body="male", speaker="voice",
                                     samples=4320, frames=9, mel_frames=4+j, local=j, shard="train.pt",
                                     offsets=dict(plan=9*j, pcm=4320*j, mel=7*j)))
                excluded = dict(rows[0], text=blocked_text, id=f"blocked{ci}")
                meta = dict(version=5, fs=48000, hop=480, index={"train": rows + [excluded]},
                            queries={"train": list(range(5))}, reference_stats={"train": torch.randn(5, 162)},
                            feat_mean=torch.full((30,), ci*.01), feat_std=torch.ones(30),
                            ref_mean=torch.ones(162), ref_std=torch.full((162,), 2.))
                torch.save(meta, dest / "meta.pt")
                f = torch.tensor([0., 0., 100.1, 121., 0., 200., 0., 0., 0.]).repeat(4)
                data = dict(ids=ids, plan=torch.ones(36, 30), pcm=torch.randn(4320*4)*.01,
                            mel=torch.randn(28, 80), f0=f, voiced=f > 0., pitch_valid=f > 0.,
                            timelines=[dict(word_timings=[[0., .05]])]*4)
                torch.save(data, dest / "train.pt")
                sc = dict(gt.wire.SCHEMA, config=cfg, ids=ids, sex=["male"]*4,
                          offsets=[(20*j, 20*j+18, 20*j+20) for j in range(4)],
                          ordinary_samples=[480]*4, base_phys=torch.ones(80, gt.wire.BASE_PHYS_V5_DIM))
                torch.save(sc, dest / gt.wire.SIDECAR / "train.pt")
            words, out = root / "words.pt", root / "gt.pt"
            torch.save(features, words)
            gt.pack_bundle(roots[::-1], None, words, out)
            loaded = teacher.load_bundle(out, enable_ref_encoder=True, seed=12)
            self.assertEqual(loaded["meta"]["feat_mean"].count_nonzero(), 0)
            self.assertEqual(len(loaded["ids"]), 12)
            self.assertEqual(loaded["target_sr"][::4].tolist(), [44100, 24000, 48000])
            self.assertLessEqual(float(loaded["plan_word_timings"][0][0, 1]), .05)
            rows = [0, 4, 8]
            a = teacher.crop_batch(loaded, rows, 11, random.Random(3))
            b = d1.crop_batch(loaded, rows, 11, random.Random(3), d1.text_features.TextCache(words))
            self.assertEqual(a["ref_ids"], b["ref_ids"])
            for key in ("ref_mel", "ref_mel_mask", "ref_stats", "plan", "base_phys", *teacher.PITCH_KEYS):
                self.assertTrue(torch.equal(a[key], b[key]), key)
            self.assertEqual(a["ref_mel"].dtype, torch.float16)
            self.assertTrue(a["ref_mel_mask"].any(-1).all())
            self.assertEqual(a["f0"].shape, (3, 6))
            carrier = v7.v5.unpack_controls_v5(a["base_phys"])["f0"][:, ::2]
            self.assertTrue((carrier > 0).all())
            voiced = a["voiced"] & a["pitch_valid"]
            self.assertTrue(torch.equal(carrier[voiced], a["f0"][voiced]))
            self.assertTrue((~voiced & (carrier > 0)).any())
            self.assertTrue(torch.equal(teacher.float_inputs(dict(a))["pcm"], a["pcm"]))

    def test_acoustic_anchor_is_never_the_rust_wire_base(self):
        front = dict(flat=[dict(isDiph=False)], phrases=[dict(segments=[{}])])
        for body, override in (("male", 196.), ("female", 210.), ("male", None)):
            female, base = body == "female", gt.wire.BASE[body]
            calls = []
            def daemon_call(_, msg):
                calls.append(msg)
                if msg["cmd"] == "plan":
                    return dict(n=1)
                if msg["cmd"] == "cached_plan_info":
                    seg = dict(ipa="a", t0=.05, t1=.15)
                    return dict(items=[dict(end=.15, segments=[seg])])
                self.assertEqual(msg["cmd"], "plan_features")
                feat = [0.] * (render.rust.p2.FEAT_DIM - 1) + [float(female)]
                return dict(items=[dict(end=.15, n_frames=1, features=[feat], is_female=female)])

            model = Mock()
            model.predict_on_timing.return_value = dict(
                f0_hz=torch.tensor([[190., 191.]]), clock=dict(frame_mask=torch.tensor([[True, True]])))
            row = dict(id="probe", body=body, text="one")
            inputs = dict(profile=torch.tensor([[female]]), mask=torch.tensor([[True]]))
            cfg = {"profile_" + body: {}, "v2_" + body: {}}
            with patch.object(render.wire, "call", side_effect=daemon_call):
                job, _, diag = render.plan_one(None, model, row, front, inputs, cfg,
                                               f0_only=True, anchor_override=override)
            self.assertEqual(model.predict_on_timing.call_args.kwargs["anchor_hz"], override or base)
            self.assertEqual(job["f0_hz"], base)
            self.assertEqual(diag["pass2_clock_delta_ms"], 0.)
            plans = [m["plans"][0] for m in calls if m["cmd"] == "plan"]
            self.assertEqual([p["f0_hz"] for p in plans], [base, base])
            self.assertEqual(plans[0]["f0_track"], [[0., base]])
            self.assertEqual(plans[1]["f0_track"], [[0., 190.], [.01, 191.]])
            self.assertTrue(all(m["jobs"][0]["f0_hz"] == base for m in calls if "jobs" in m))

    def test_target_rms_scaling_and_silence_max(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "b.pt"
            n = 2400
            f = (n + 239) // 240
            p = (n + 479) // 480
            wav_m = torch.full((n,), 0.08, dtype=torch.float32)
            wav_f = torch.full((n,), 0.08, dtype=torch.float32)
            data = dict(
                bundle_schema=gt.SCHEMA,
                bundle_id="test_rms",
                meta=dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30)),
                ids=["m0", "f0"],
                caches=["cache_a2_hifitts", "cache_a2_hifitts"],
                texts=["one", "two"],
                is_female=[False, True],
                ordinary_samples=[n, n],
                target_sr=torch.tensor([44100, 44100]),
                plan=[torch.zeros(p, 30), torch.zeros(p, 30)],
                base_phys=[torch.zeros(f, v7.v5.BASE_PHYS_V5_DIM), torch.zeros(f, v7.v5.BASE_PHYS_V5_DIM)],
                wav=[wav_m, wav_f],
                f0_100hz=[torch.full((p,), 120.), torch.full((p,), 200.)],
                voiced_100hz=[torch.ones(p, dtype=torch.bool), torch.ones(p, dtype=torch.bool)],
                pitch_valid_100hz=[torch.ones(p, dtype=torch.bool), torch.ones(p, dtype=torch.bool)],
            )
            torch.save(data, bundle)
            args = argparse.Namespace(
                bundle=bundle, enable_ref_encoder=False, seed=42, pitch_weight=0.,
                target_rms_male=0.0531, target_rms_female=0.0366,
            )
            loaded = teacher.training_bundle(args)
            self.assertIn("_wav_scale", loaded)
            batch = teacher.crop_batch(loaded, [0, 1], f, random.Random(0))
            out = teacher.float_inputs(batch)
            self.assertAlmostEqual(float(out["pcm"][0].square().mean().sqrt()), 0.0531, places=4)
            self.assertAlmostEqual(float(out["pcm"][1].square().mean().sqrt()), 0.0366, places=4)
            parsed = teacher.parse_args([
                "--bundle", str(bundle), "--dev16-trace-dir", tmp,
                "--dev16-teacher-wav-dir", tmp, "--out-dir", tmp,
                "--target-rms-male", "0.0531", "--target-rms-female", "0.0366",
                "--silence-max", "2e-4", "--silence-weight", "0.1", "--silence-floor", "1e-8",
            ])
            self.assertAlmostEqual(parsed.target_rms_male, 0.0531)
            self.assertAlmostEqual(parsed.target_rms_female, 0.0366)
            self.assertAlmostEqual(parsed.silence_max, 2e-4)
            self.assertAlmostEqual(parsed.silence_weight, 0.1)
            self.assertAlmostEqual(parsed.silence_floor, 1e-8)
            from . import loss_v7 as guards
            y_lo = torch.full((1, 4800), 1.2e-5, dtype=torch.float32, requires_grad=True)
            y_hi = torch.full((1, 4800), 1.2e-5, dtype=torch.float32, requires_grad=True)
            pres = torch.zeros(1, 20)
            lengths = torch.tensor([4800])
            s_lo = guards.settled_silence(y_lo, pres, lengths, floor=1e-10)["loss"]
            s_hi = guards.settled_silence(y_hi, pres, lengths, floor=1e-8)["loss"]
            s_lo.backward()
            s_hi.backward()
            ratio_loss = float(s_lo.detach() / s_hi.detach())
            ratio_grad = float(y_lo.grad.norm() / y_hi.grad.norm())
            self.assertGreater(ratio_loss, 40.)
            self.assertGreater(ratio_grad, 40.)

    def test_mask_quiet_losses_blocks_room_noise_pull(self):
        loss = teacher.LossTeacherD1(TinyWavLM())
        frames = 100
        n = frames * 240  # 24000 samples (0.5 s) at 48 kHz
        batch = mixed(frames)
        base = planner().brain._base(batch["base_phys"], batch["is_female"])
        # Active speech on [0, 25) and [75, 100); interior Psub==0 pause on [25, 75)
        base["Psub"].fill_(10.)
        base["Psub"][:, 25:75] = 0.
        base["voicing"].fill_(0.)
        t = torch.arange(n, dtype=torch.float32)
        speech = 0.1 * torch.sin(t * (2 * math.pi * 150 / 48000))
        x_clean = torch.zeros(2, n)
        x_clean[:, :25 * 240] = speech[:25 * 240]
        x_clean[:, 75 * 240:] = speech[75 * 240:]
        x_noisy = x_clean.clone()
        # Inject 1e-3 room noise deep inside the pause (>2048-sample margin on both sides)
        x_noisy[:, 38 * 240:62 * 240] = 1e-3 * torch.randn(2, 24 * 240)
        y = x_clean.clone()

        b_clean = dict(batch, pcm=x_clean)
        b_noisy = dict(batch, pcm=x_noisy)

        # Default (mask_quiet_losses=False) strictly matches explicit False
        mr_def = float(loss._spectral(y, b_noisy, base)["abs_mrstft"])
        mr_false = float(loss._spectral(y, b_noisy, base, mask_quiet_losses=False)["abs_mrstft"])
        self.assertEqual(mr_def, mr_false)

        # Without masking, room noise increases abs_mrstft vs clean pause
        mr_false_clean = float(loss._spectral(y, b_clean, base, mask_quiet_losses=False)["abs_mrstft"])
        self.assertGreater(mr_false, mr_false_clean)

        # With masking, interior room noise has zero effect on abs_mrstft
        mr_true_clean = float(loss._spectral(y, b_clean, base, mask_quiet_losses=True)["abs_mrstft"])
        mr_true_noisy = float(loss._spectral(y, b_noisy, base, mask_quiet_losses=True)["abs_mrstft"])
        self.assertAlmostEqual(mr_true_clean, mr_true_noisy, places=6)

        # Check _wavlm_active_mask marks interior quiet frames False and active frames True
        width = ((n + 2) // 3 - 400) // 320 + 1
        wmask = teacher._wavlm_active_mask(b_noisy, base, width)
        self.assertEqual(wmask.shape, (2, width))
        # WavLM frame j covers 200 Hz knots [4*j, 4*j + 5]
        # Frame 0 overlaps active [0, 25); Frame 10..12 is strictly inside [40, 53)
        self.assertTrue(wmask[:, 0].all())
        self.assertFalse(wmask[:, 11].any())
        self.assertTrue(wmask[:, width - 1].all())


