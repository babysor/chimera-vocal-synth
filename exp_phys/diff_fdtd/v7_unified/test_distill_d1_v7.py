"""CPU coverage for the deployable D1 path. No model downloads or CUDA."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import soundfile as sf
import torch

from exp_phys.prosody_v6.text_encoder_v2 import CACHE_VERSION
from . import build_panel_text_cache as panel_cache
from . import distill_d1_v7 as d1
from . import pack_d1_teacher_bundle as pack
from . import teacher_enc_v7 as teacher
from . import text_features as text
from . import train_v7 as train
from .test_teacher_enc_v7 import TinyWavLM
from .test_v7_unified import mixed


def planner(**kwargs):
    return d1.PlannerV7(stage=2, d_model=32, n_layers=1, grad_checkpoint=False, **kwargs)


def options(root, *start):
    return d1.parse_args(["--bundle", "bundle.pt", "--text-cache", "words.pt",
                          "--trace-dir", "traces", "--dev16-teacher-wav-dir", "teacher",
                          "--out-dir", str(root), "--steps", "7", "--warmup-steps", "2",
                          "--batch-size", "8", *start])


@contextmanager
def teacher_checkpoint(root, **kwargs):
    # Preserve the actual audio projection and checkpoint layout with one Conformer layer.
    with patch.object(teacher.v7, "PlannerV7", partial(teacher.v7.PlannerV7, n_layers=1)):
        meta = dict(feat_mean=torch.zeros(32), feat_std=torch.ones(32))
        model = teacher.AudioTeacherPlannerV7(meta, **kwargs)
        b = model.brain
        with torch.no_grad():
            b.source_head.bias.fill_(.25)
            for i, p in enumerate((b.glot_profile.raw, b.body_profile.raw, b.prop_profile.raw,
                                   *b.static_biases), 1):
                p.fill_(i * .001)
        path = Path(root) / "teacher_step37.pt"
        state = dict(step=37, args=kwargs, brain_schema=b.brain_schema, config=model.planner.cfg,
                     meta=meta, model=model.state_dict())
        torch.save(state, path)
        yield path, state


def make_bundle(root):
    cache = "cache_v3"
    dest = root / cache
    (dest / pack.SIDECAR).mkdir(parents=True)
    wavs = root / "d1" / "wavs" / cache
    wavs.mkdir(parents=True)
    ids = ["frontend", "timeline", "row", "absent"]
    sizes = [18 * 240 - 15, 18 * 240, 18 * 240, 18 * 240]
    sexes = ["male", "female"] * 2
    rows, index = [], []
    for j, uid in enumerate(ids):
        row = dict(id=uid, cache=cache, shard="train.pt", body=sexes[j], text=uid,
                   ordinary_frames=9 if j == 0 else 10, ordinary_samples=sizes[j])
        rows.append(row)
        index.append(dict(row, local=j, offsets={"ordinary": j * 10}))
        sf.write(wavs / f"{uid}.wav", np.arange(sizes[j], dtype=np.int16), 48000)
    rows[2]["plan_word_timings"] = [[0., .025], [.035, .05]]
    segments = [dict(kind="phone", ipa="a"), dict(kind="phone", ipa="i"),
                dict(kind="pause", ipa="_"), dict(kind="phone", ipa="p")]
    timeline = dict(segments=segments, phone=[0, 0, 1, 2, 3],
                    plan_seconds=[0., .010, .015, .025, .05, .089])
    shard = dict(ids=ids, ordinary=torch.randn(40, 30),
                 timelines=[timeline, dict(plan_word_timings=[[.005, .021], [.045, .08]]),
                            dict(plan_word_timings=[[0., .08]]), {}])
    torch.save(shard, dest / "train.pt")
    torch.save(dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30), index={"train": index}),
               dest / "meta.pt")
    torch.save(dict(train.t.SCHEMA, config=json.loads(train.v5.CONFIG.read_text()),
                    ids=ids, sex=sexes, ordinary_samples=sizes,
                    base_phys=mixed()["base_phys"].reshape(36, -1).repeat(2, 1),
                    offsets=[(i, i, i + 18) for i in range(0, 72, 18)]),
               dest / pack.SIDECAR / "train.pt")
    front = dict(flat=[dict(isDiph=True, wordEnd=True), dict(isDiph=False, wordEnd=True)])
    torch.save(dict(version=CACHE_VERSION, source="unit", catalog={},
                    frontends={ids[0]: zlib.compress(json.dumps(front).encode())},
                    features={uid: torch.randn(2, text.TEXT_DIM) for uid in ids[:3]}),
               root / "words.pt")
    selection = root / "selection.json"
    selection.write_text(json.dumps({"rows": rows}))
    pack.main(["--selection-file", str(selection), "--cache-root", str(root), "--max-clips", "4",
               "--d1-dir", str(root / "d1"), "--out", str(root / "bundle.pt"),
               "--text-cache", str(root / "words.pt")])
    return rows, shard


class TestDistillD1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        torch.manual_seed(231)

    def test_motor_cli_and_r4_contract(self):
        args = options(".", "--from-rust")
        self.assertEqual((args.teacher_ckpt, args.u_loss_weight, args.u_only_steps,
                          args.u_loss_decay_steps, args.init_profiles_from_teacher), (None, 0., 0, 0, False))
        expected = dict(world=1, guards=train.GUARDS, bounds=train.BOUNDS, weights=d1.WEIGHTS,
                        sidecar=train.t.SCHEMA, retarget=False, teacher="CHCV0008 0.00 ms",
                        bundle_size=None, text_cache_size=None, steps=7, seed=42, lr=3e-4,
                        warmup_steps=2, min_lr_ratio=.05, profile_lr_scale=10., freeze_backbone_steps=0,
                        batch_size=8, crop_frames=400, ckpt_every=64, **d1.R3_DEFAULTS, **d1.R4_DEFAULTS)
        self.assertEqual(d1._contract(args, 1), expected)
        ckpt = ["--teacher-ckpt", "teacher.pt"]
        valid = [*ckpt, "--u-loss-weight", "2"]
        invalid = [["--u-loss-weight", "1"], ["--u-only-steps", "1"], ["--u-loss-decay-steps", "1"],
                   ["--init-profiles-from-teacher"], ckpt, [*valid, "--u-only-steps", "-1"],
                   [*valid, "--u-only-steps", "8"], [*valid, "--u-loss-decay-steps", "-1"]]
        invalid.extend([*ckpt, "--u-loss-weight", s] for s in ("0", "-1", "nan", "inf"))
        for flags in invalid:
            with self.subTest(flags=flags), patch("sys.stderr", new_callable=io.StringIO), \
                    self.assertRaises(SystemExit):
                options(".", "--from-rust", *flags)
        args = options(".", "--resume", *valid, "--u-only-steps", "7", "--init-profiles-from-teacher")
        self.assertEqual(args.u_only_steps, args.steps)

    def test_motor_weight_schedule(self):
        args = options(".", "--from-rust", "--teacher-ckpt", "t.pt", "--u-loss-weight", "2",
                       "--u-only-steps", "2")
        self.assertEqual([d1._u_weight(args, s) for s in (1, 2, 3, 7)], [2.] * 4)
        args.u_loss_decay_steps = 4
        for step, expected in enumerate((2., 2., 2., 1.1 + .9 / 2**.5, 1.1, 1.1 - .9 / 2**.5, .2, .2), 1):
            self.assertAlmostEqual(d1._u_weight(args, step), expected)
        args.u_only_steps, args.u_loss_decay_steps = 0, 1
        self.assertEqual([d1._u_weight(args, s) for s in (1, 2)], [2., .2])

    def test_frozen_teacher_and_static_init(self):
        modes = dict(profile_mode="full", dyn6_mode="wide", shortcut_gain=.4)
        with tempfile.TemporaryDirectory() as tmp, teacher_checkpoint(
                tmp, **modes, native_wavlm_interp=True, include_energy=True) as (path, state):
            flags = ("--teacher-ckpt", str(path), "--u-loss-weight", "3", "--u-only-steps", "2",
                     "--u-loss-decay-steps", "5", "--init-profiles-from-teacher",
                     "--profile-mode", "full", "--dyn6-mode", "wide", "--shortcut-gain", ".4")
            args = options(tmp, "--from-rust", *flags)
            student = planner(**modes)
            before = {k: p.detach().clone() for k, p in student.brain.named_parameters()}
            frozen = d1._load_teacher(args, student)
            self.assertTrue(frozen.include_energy and frozen.native_wavlm_interp)
            self.assertFalse(frozen.training or any(p.requires_grad for p in frozen.parameters()))
            self.assertEqual(frozen.shortcut_gain, .4)
            static = {"glot_profile.raw", "body_profile.raw", "prop_profile.raw",
                      "oq_offset_bias", "sharp_offset_bias"}
            for k, p in student.brain.named_parameters():
                expected = state["model"]["planner.brain." + k] if k in static else before[k]
                self.assertTrue(torch.equal(p, expected), k)
            y, controls, base, u = student(mixed(), tract=None)
            self.assertEqual((y, controls, base), (None, None, None))
            self.assertFalse(u.any())
            contract = d1._contract(args, 1)
            for k, v in dict(teacher_ckpt=str(path), teacher_ckpt_size=path.stat().st_size, teacher_step=37,
                             u_loss_weight=3., u_only_steps=2, u_loss_decay_steps=5,
                             init_profiles_from_teacher=True).items():
                self.assertEqual(contract[k], v)
            fresh = planner(**modes)
            resume = options(tmp, "--resume", *flags)
            d1._load_teacher(resume, fresh)
            self.assertFalse(any(p.any() for p in d1._static_parameters(fresh.brain)))
            opt = train.optimizer_for(student, args.lr, args.profile_lr_scale)
            schedule = d1.scheduler_for(opt, args)
            d1.save_checkpoint(args, student, opt, schedule, 0, state["meta"], {})
            resume.u_loss_weight += 1
            with self.assertRaisesRegex(ValueError, "training contract"):
                d1.resume_checkpoint(resume, fresh, opt, schedule)

    def test_teacher_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, teacher_checkpoint(tmp) as (path, state):
            args = options(tmp, "--from-rust", "--teacher-ckpt", str(path), "--u-loss-weight", "1")
            student = planner()
            frozen = d1._load_teacher(args, student)
            self.assertFalse(frozen.include_energy or frozen.native_wavlm_interp)
            self.assertFalse(any(p.any() for p in d1._static_parameters(student.brain)))
            bad = dict(brain_schema="other", config={}, enabled_heads=("slow",))
            cases = [(key, dict(state, **{key: value})) for key, value in bad.items()]
            for key, value in dict(profile_mode="full", dyn6_mode="wide", shortcut_gain=.99).items():
                cases.append((key, dict(state, args={key: value})))
            for key in ("feat_mean", "feat_std"):
                for value in (torch.full((31,), 2.), torch.zeros(1)):
                    cases.append((key, dict(state, meta={**state["meta"], key: value})))
                for value in (torch.full((30,), 2.), torch.zeros(29)):
                    cases.append((key, dict(state, model={**state["model"], f"planner.brain.{key}": value})))
            for key, checkpoint in cases:
                with self.subTest(key=key), patch.object(d1, "_teacher_checkpoint", return_value=checkpoint), \
                        self.assertRaisesRegex(ValueError, key):
                    d1._load_teacher(args, student)

    def test_packed_text_full_and_cropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, shard = make_bundle(root)
            args = options(root, "--from-rust", "--allow-partial-text")
            args.bundle, args.text_cache = root / "bundle.pt", root / "words.pt"
            with self.assertRaisesRegex(ValueError, "3/4.*--allow-partial-text"):
                d1.load_inputs(SimpleNamespace(bundle=args.bundle, text_cache=args.text_cache))
            data, cache = d1.load_inputs(args)
            self.assertEqual(data["text_cache_meta"], dict(has_plan_word_timings=True, present=3, missing=1))
            self.assertIsNone(data["plan_word_timings"][-1])
            for j, spans in enumerate(data["plan_word_timings"][:-1]):
                self.assertEqual((spans.dtype, spans.shape), (torch.float32, (2, 2)))
                self.assertTrue(spans.is_contiguous())
                for left in (0, 6):
                    expected = text.clip_text(cache, rows[j], shard, j, 18, ordinary=True)[left:]
                    actual = text.align_words(cache[rows[j]["id"]], spans, 18 - left, start=left, clock=1)
                    self.assertLess((expected - actual).abs().max().item(), 1e-6)
            rng = SimpleNamespace(randint=lambda lo, hi: hi)
            data["target_sr"] = [24000, 48000, 24000, 48000]
            batch = d1.crop_batch(data, range(4), 12, rng, cache)
            original = teacher.crop_batch(data, range(4), 12, rng)
            for key in ("frames", "plan_lengths", "plan", "base_phys", "pcm"):
                self.assertTrue(torch.equal(batch[key], original[key]))
            self.assertEqual(batch["sizes"], [2865, 2880, 2880, 2880])
            self.assertEqual(batch["plan_lengths"].tolist(), [6, 7, 7, 7])
            self.assertEqual(batch["target_sr"].tolist(), data["target_sr"])
            for j, row in enumerate(rows):
                expected = text.clip_text(cache, row, shard, j, 12, start=6, ordinary=True)
                self.assertTrue(torch.equal(batch["text_features"][j], expected))
            self.assertFalse(batch["text_features"].requires_grad)
            self.assertFalse(batch["text_features"][-1].any())

    def test_invalid_timings(self):
        cache = text.TextCache.__new__(text.TextCache)
        cache.features = {"x": torch.ones(2, text.TEXT_DIM)}
        for spans in ([[.0, .01]], [[.0, .02], [.01, .03]], [[.02, .01], [.02, .04]],
                      [[0., .01], [.02, float("nan")]], [[0.], [.01]]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                pack._plan_word_timings(cache, dict(id="x", plan_word_timings=spans), {}, 0)

    def test_step_zero_identity_and_first_update(self):
        model = planner()
        tract = d1.UnifiedTract(tile=64, noise_scale=1.732)
        criterion = d1.LossTeacherD1(TinyWavLM())
        batch = mixed()
        batch["pcm"] = torch.randn(2, max(batch["sizes"])) * .03
        with torch.no_grad():
            model.set_stage(0)
            rust, reference, _, _ = model(batch, tract)
            model.set_stage(2)
        captured = {}

        def observe(_, inputs, output):
            self.assertNotIn("pcm", inputs[0])
            y, controls, _, u = output
            captured["u"] = u.detach()
            captured["y"] = y.detach()
            captured["nu"] = controls["stats"][:, 7].detach()

        hook = model.register_forward_hook(observe)
        optimizer = train.optimizer_for(model, 3e-4, 10.)
        terms = d1.train_step(model, criterion, batch, tract, optimizer, first=True)
        hook.remove()
        self.assertEqual(captured["u"].count_nonzero(), 0)
        self.assertTrue(torch.equal(captured["y"], rust))
        # stats[:,7] is the physical CFL upper bound. At identity its
        # difference from the Rust replay is zero, even for a moving tract.
        self.assertEqual((captured["nu"] - reference["stats"][:, 7]).abs().max(), 0.)
        self.assertEqual(terms["nu"], captured["nu"].max())
        self.assertLess(terms["nu"], train.CFL)
        self.assertEqual(terms["n_over_1"], 0)
        self.assertTrue(torch.isfinite(terms["loss"]))
        self.assertEqual(terms["loss"], sum(w * terms[k] for k, w in d1.WEIGHTS.items()))
        self.assertEqual(criterion.wavlm.calls, [(False, False), (True, True)])
        self.assertIsNone(criterion.wavlm.scale.grad)
        for name in ("motor", "text_proj", "glot", "body", "prop"):
            grad = terms[name + "_grad"]
            self.assertTrue(torch.isfinite(grad) and grad > 0, name)
        for parameter in (model.brain.text_proj.weight, model.brain.source_head.weight,
                          *(m.raw for m in train._profiles(model.brain).values())):
            self.assertGreater(parameter.grad.norm(), 0.)
        self.assertFalse([k for k, p in model.named_parameters() if p.requires_grad and p.grad is None])

    def test_motor_only_mask_gradients_and_guards(self):
        model = planner(profile_mode="full")
        optimizer = train.optimizer_for(model, 3e-4)
        model = d1._model_for_step(model, 1, 0, 1, u_only_steps=3)
        criterion = d1.LossTeacherD1(TinyWavLM())
        batch = mixed()
        del batch["noise"]
        batch["frames"][1], batch["plan_lengths"][1] = 12, 6
        batch["lengths"][1] = batch["sizes"][1] = 12 * d1.HOP
        batch["pcm"] = torch.randn(2, max(batch["sizes"])) * .03
        star = torch.full((2, 18, teacher.v7.FULL_DIM), .25)
        star[1, :12], star[1, 12:] = 1., 1000.

        def motor(inputs, pcm, layers):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(inputs, batch)
            self.assertIs(pcm, batch["pcm"])
            self.assertEqual(len(layers), 3)
            return star

        def update(first):
            return d1.train_step(model, criterion, batch, d1.UnifiedTract(), optimizer, first=first,
                                 teacher_model=SimpleNamespace(motor=motor), u_w=2., u_only=True)

        model.register_forward_pre_hook(lambda m, inputs: self.assertNotIn("pcm", inputs[0]))
        with patch.object(model.brain, "physical_controls", side_effect=AssertionError), \
                patch.object(d1.UnifiedTract, "forward", side_effect=AssertionError), \
                patch.object(criterion, "forward", side_effect=AssertionError), \
                patch.object(train, "check_waveform", side_effect=AssertionError), \
                patch.object(model.brain, "project_profiles", side_effect=AssertionError), \
                patch.object(criterion, "target_features", wraps=criterion.target_features) as features:
            terms = update(True)
            features.assert_called_once()
            # One WavLM target pass per native length, no prediction pass.
            self.assertEqual(criterion.wavlm.calls, [(False, False)] * 2)
            self.assertAlmostEqual(terms["u_loss"].item(), (18 * .0625 + 12 * .75) / 30)
            self.assertAlmostEqual(terms["u_l1"].item(), (18 * .25 + 12) / 30)
            self.assertEqual(terms["loss"], 2 * terms["u_loss"])
            self.assertEqual(terms["u_only"], 1.)
            for key in ("motor_grad", "text_proj_grad"):
                self.assertTrue(torch.isfinite(terms[key]) and terms[key] > 0)
            self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
            for p in d1._static_parameters(model.brain):
                self.assertFalse(p.requires_grad or p.any())
                self.assertIsNone(p.grad)
                self.assertNotIn(p, optimizer.state)
            with self.assertRaisesRegex(FloatingPointError, "Rust identity"):
                update(True)
            star[1, -1] = torch.nan
            with self.assertRaisesRegex(FloatingPointError, "u_star"):
                update(False)

    def test_motor_ddp_and_simultaneous_thaw(self):
        from torch.testing._internal.distributed import multi_threaded_pg as pg
        dist, store = d1.dist, d1.dist.HashStore()
        students = [planner(profile_mode="full") for _ in range(2)]
        batches = [mixed() for _ in students]
        for b in batches:
            b["pcm"] = torch.randn(2, max(b["sizes"])) * .03

        def worker(rank):
            dist.init_process_group("threaded", rank=rank, world_size=2, store=store)
            try:
                raw = students[rank]
                opt = train.optimizer_for(raw, 3e-4)
                criterion = d1.LossTeacherD1(TinyWavLM())
                target = torch.full((2, 18, teacher.v7.FULL_DIM), -.25 if rank else .5)
                frozen = SimpleNamespace(motor=lambda *args: target)
                for start, steps in ((1, (1, 2)), (3, (3,))):
                    model = d1._model_for_step(raw, start, 2, 2, u_only_steps=2)
                    self.assertIsInstance(model, d1.DistributedDataParallel)
                    self.assertFalse(model.find_unused_parameters)
                    for s in steps:
                        d1.train_step(model, criterion, batches[rank], d1.UnifiedTract(), opt,
                                      first=s == 1, teacher_model=frozen, u_w=1., u_only=s <= 2)
                        self.assertTrue(all(p.grad is not None for p in raw.parameters() if p.requires_grad))
                    del model
                self.assertTrue(all(p.requires_grad for p in raw.parameters()))
                self.assertEqual(criterion.wavlm.calls, [(False, False)] * 3 + [(True, True)])
            except BaseException as exc:
                pg.ProcessLocalGroup.exception_handle(exc)
                raise
            finally:
                dist.destroy_process_group()

        torch._C._distributed_c10d._set_thread_isolation_mode(True)
        pg._install_threaded_pg()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(worker, range(2)))
        finally:
            pg.ProcessLocalGroup.reset()
            pg._uninstall_threaded_pg()
            torch._C._distributed_c10d._set_thread_isolation_mode(False)
        torch.testing.assert_close(students[0].state_dict(), students[1].state_dict(), rtol=0, atol=0)

    def test_cpu_loop_freeze_thaw_and_final_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_bundle(root)
            args = options(root, "--from-rust", "--allow-partial-text", "--skip-step0-eval", "--steps", "2",
                           "--batch-size", "2", "--freeze-backbone-steps", "1")
            args.bundle, args.text_cache = root / "bundle.pt", root / "words.pt"
            model = planner()
            frozen = []
            model.register_forward_pre_hook(
                lambda m, _: frozen.append(not next(m.brain.backbone.parameters()).requires_grad))
            with patch.object(d1, "PlannerV7", return_value=model), \
                    patch.object(d1, "LossTeacherD1", return_value=d1.LossTeacherD1(TinyWavLM())), \
                    patch.object(d1, "_writer", return_value=None), \
                    patch.object(d1, "prepare_eval", return_value={}), patch.object(d1, "evaluate") as ev:
                d1.run(args, torch.device("cpu"))
            self.assertEqual(frozen, [True, False])
            ev.assert_called_once()
            self.assertEqual(ev.call_args.args[6], 2)
            self.assertTrue((root / "milestone_0000002.pt").is_file())
            logs = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in logs], [1, 2])
            self.assertTrue(all(r["clips_s"] > 0 and r["text_proj_grad"] > 0 for r in logs))

    def test_online_transition_reporting_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp, teacher_checkpoint(tmp, profile_mode="full",
                dyn6_mode="legacy", include_energy=True, native_wavlm_interp=True) as (path, _):
            root = Path(tmp)
            make_bundle(root)

            def run(out, start=0):
                out.mkdir()
                if start:
                    (out / "latest.pt").hardlink_to(root / "all" / f"milestone_{start:07d}.pt")
                args = options(out, "--resume" if start else "--from-rust", "--allow-partial-text",
                               "--steps", "5", "--batch-size", "2", "--freeze-backbone-steps", "1",
                               "--profile-mode", "full", "--teacher-ckpt", str(path), "--dropout", ".1",
                               "--u-loss-weight", "2", "--u-only-steps", "3", "--u-loss-decay-steps", "2",
                               "--init-profiles-from-teacher", "--log-every", "4", "--save-every", "2")
                args.bundle, args.text_cache = root / "bundle.pt", root / "words.pt"
                student = planner(profile_mode="full", dropout=args.dropout)
                criterion = d1.LossTeacherD1(TinyWavLM())
                forwards = []

                def observe(m, inputs):
                    self.assertNotIn("pcm", inputs[0])
                    forwards.append((next(m.brain.backbone.parameters()).requires_grad,
                                     all(p.requires_grad for p in d1._static_parameters(m.brain)),
                                     "noise" in inputs[0]))

                student.register_forward_pre_hook(observe)
                with patch.object(d1, "PlannerV7", return_value=student), \
                        patch.object(d1, "LossTeacherD1", return_value=criterion), \
                        patch.object(d1, "_writer", return_value=None), \
                        patch.object(d1, "prepare_eval", return_value={}), \
                        patch.object(d1, "evaluate", autospec=True) as ev, \
                        patch.object(d1, "_model_for_step", wraps=d1._model_for_step) as wrap, \
                        patch("sys.stdout", new_callable=io.StringIO):
                    d1.run(args, torch.device("cpu"))
                self.assertEqual(forwards, [(s > 1, s > 3, s > 3) for s in range(start + 1, 6)])
                self.assertEqual([c.args[1] for c in wrap.call_args_list],
                                 [start + 1] + [s for s in (2, 4) if s > start + 1])
                self.assertEqual([c.args[6] for c in ev.call_args_list],
                                 [s for s in (0, 3, 5) if s > start or s == start == 0])
                for call in ev.call_args_list:
                    self.assertIs(call.args[1], student)
                    self.assertEqual(call.args[4], {})
                    self.assertFalse(call.kwargs)
                    self.assertFalse(any(isinstance(x, (teacher.AudioTeacherPlannerV7, torch.Tensor))
                                         for x in call.args))
                return torch.load(out / "latest.pt", weights_only=True)

            expected = run(root / "all")
            records = [json.loads(r) for r in (root / "all" / "train.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in records], [1, 3, 4, 5])
            for r, weight in zip(records, (2., 2., 2., 1.1), strict=True):
                self.assertAlmostEqual(r["u_w"], weight)
                self.assertGreater(r["u_l1"], 0.)
                self.assertGreater(r["u_loss"], 0.)
                self.assertEqual(r["u_only"], float(r["step"] <= 3))
                if r["u_only"]:
                    self.assertEqual((r["nu"], r["n_over_1"]), (0., 0))
                    self.assertNotIn("abs_mel", r)
                    self.assertNotIn("E_<300", r)
                    self.assertEqual(r["loss"], weight * r["u_loss"])
                else:
                    acoustic = sum(w * r[k] for k, w in d1.WEIGHTS.items())
                    self.assertAlmostEqual(r["loss"], acoustic + weight * r["u_loss"], places=5)
                    self.assertGreater(r["glot_grad"], 0.)
                    self.assertIn("E_<300", r)
            # Resume inside 2A, exactly at the handoff, and inside 2B.
            for start in (2, 3, 4):
                with self.subTest(start=start):
                    resumed = run(root / f"resume{start}", start)
                    torch.testing.assert_close(resumed["planner"], expected["planner"], rtol=0, atol=0)
                    torch.testing.assert_close(resumed["optimizer"]["state"], expected["optimizer"]["state"],
                                               rtol=0, atol=0)
                    self.assertEqual(resumed["optimizer"]["param_groups"], expected["optimizer"]["param_groups"])
                    self.assertEqual(resumed["scheduler"], expected["scheduler"])

    def test_leakage(self):
        data = dict(ids=["d1"], texts=["This is speech"])
        for name in ("dev16", "paired_modern_32", "val_ordinary_64"):
            d1.check_leakage(data, {name: [dict(id="ok", text="Other")]})
            for row in (dict(id="d1", text="Other"), dict(id="new", text=" THIS   is Ｓpeech ")):
                with self.subTest(panel=name, row=row), self.assertRaisesRegex(ValueError, name):
                    d1.check_leakage(data, {name: [row]})

    def test_rank_striding_and_restart(self):
        data = dict(is_female=[False, True] * 10)
        args = options(".", "--from-rust")
        shards = [list(d1.batch_indices(data, args, r, 4)) for r in range(4)]
        order = []
        for step in zip(*shards):
            for pair in step:
                self.assertEqual(sorted(i % 2 for i in pair), [0, 1])
            order.extend(i for column in zip(*step) for i in column)
        self.assertEqual(sorted(order[:20]), list(range(20)))
        self.assertEqual(sorted(order[20:40]), list(range(20)))
        for r in range(4):
            self.assertEqual(shards[r][3:], list(d1.batch_indices(data, args, r, 4, 3)))
        with self.assertRaises(ValueError):
            next(d1.batch_indices(data, args, 0, 3))

    def test_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = options(root, "--from-rust")
            model = planner()
            opt = train.optimizer_for(model, args.lr, args.profile_lr_scale)
            schedule = d1.scheduler_for(opt, args)
            self.assertEqual(opt.param_groups[0]["lr"], args.lr / 2)
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            opt.step()
            schedule.step()
            self.assertEqual(opt.param_groups[0]["lr"], args.lr)
            d1.save_checkpoint(args, model, opt, schedule, 1, {}, {"dev16": {"wer": .1}})
            expected_rng = (torch.rand(4), random.random(), np.random.random())
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["latest.pt", "milestone_0000001.pt"])
            for start in (["--resume"], ["--resume-from", str(root / "milestone_0000001.pt")]):
                fresh = planner()
                opt2 = train.optimizer_for(fresh, args.lr, args.profile_lr_scale)
                schedule2 = d1.scheduler_for(opt2, args)
                step, baseline = d1.resume_checkpoint(options(root, *start), fresh, opt2, schedule2)
                self.assertEqual(step, 1)
                self.assertEqual(baseline["dev16"]["wer"], .1)
                torch.testing.assert_close(fresh.state_dict(), model.state_dict(), rtol=0, atol=0)
                self.assertEqual(opt2.state_dict()["param_groups"], opt.state_dict()["param_groups"])
                torch.testing.assert_close(opt2.state_dict()["state"], opt.state_dict()["state"],
                                           rtol=0, atol=0)
                self.assertEqual(schedule2.state_dict(), schedule.state_dict())
                self.assertTrue(torch.equal(torch.rand(4), expected_rng[0]))
                self.assertEqual((random.random(), np.random.random()), expected_rng[1:])
            # Also consumable as a native V7 planner checkpoint.
            native = SimpleNamespace(init_from_ckpt=root / "latest.pt", resume=False, stage=2)
            self.assertEqual(train._load(native, planner(), 1)["cursor"], 1)

    def test_r3_contract_and_clip_dropout(self):
        args = options("run", "--from-rust", "--profile-mode", "full", "--phys-mode", "relaxed",
                       "--dropout", ".15", "--text-dropout", ".5", "--weight-decay", ".02",
                       "--panel-text-cache", "panel.pt", "--utt-band-weight", ".3")
        contract = d1._contract(args, 1)
        self.assertEqual(contract["panel_text_cache"], "panel.pt")
        self.assertEqual(contract["bounds"], d1.BOUNDS_FULL)
        self.assertEqual(contract["weights"]["L_utt_band"], .3)
        batch = mixed()
        b = d1.PlannerV7(d_model=32, n_layers=1, grad_checkpoint=False,
                         text_dropout=args.text_dropout).brain
        with torch.no_grad():
            b.text_proj.bias.fill_(1.)

            def motor():
                u = b(batch["plan"], batch["base_phys"], torch.zeros(2, train.v5.SPK_DIM),
                      batch["frames"], batch["plan_lengths"], is_female=batch["is_female"],
                      text=batch["text_features"])
                return u[..., teacher.v7.BASE_DIM:teacher.v7.SOURCE_END]

            with patch.object(torch, "rand", return_value=torch.tensor([.1, .9]).view(2, 1, 1)):
                source = motor()
            self.assertFalse(source[0].any())
            self.assertTrue(source[1].all())
            b.eval()
            self.assertTrue(motor().all())

    def test_eval_guards(self):
        with patch("sys.stderr", new_callable=io.StringIO) as errors, self.assertRaises(SystemExit):
            options(".", "--from-rust", "--paired-eval-panel", "paired.json")
        self.assertIn("--paired-eval-trace-dir", errors.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            args = options(tmp, "--from-rust")
            args.panel = Path(tmp) / "panel.json"
            args.panel.write_text(json.dumps({"dev16": [dict(id="x", text="test", plan_seconds=[0., .2])]}))
            data = dict(ids=[], texts=[], meta=dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30)))
            device = torch.device("cpu")
            with self.assertRaisesRegex(ValueError, "--panel-text-cache"):
                d1.prepare_eval(args, {}, device, data, None)
            x = torch.zeros(1, 10, 30)
            x[0, -1] = torch.nan
            batch = dict(ids=["x"], plan=x, plan_lengths=torch.tensor([9]))
            with patch.object(d1, "_trace_batches", return_value=[([0], batch, None)]):
                d1.prepare_eval(args, {}, device, data, None)
                x[0, :-1, 17] = 167.
                with self.assertRaisesRegex(ValueError, "dev16 col=17.*x"):
                    d1.prepare_eval(args, {}, device, data, None)

    def test_r4_contract_compatibility(self):
        args = options(".", "--from-rust", "--dyn6-mode", "wide", "--phys-mode", "balanced",
                       "--shortcut-gain", ".3", "--allow-partial-text")
        contract = d1._contract(args, 2)
        for key in ("dyn6_mode", "phys_mode", "shortcut_gain", "allow_partial_text"):
            self.assertEqual(contract[key], getattr(args, key))
        with tempfile.TemporaryDirectory() as tmp:
            args = options(tmp, "--resume")
            p = planner()
            opt = train.optimizer_for(p, args.lr)
            scheduler = d1.scheduler_for(opt, args)
            d1.save_checkpoint(args, p, opt, scheduler, 0, {}, {})
            state = torch.load(Path(tmp) / "latest.pt", weights_only=True)
            self.assertTrue(set(d1.TEACHER_KEYS).isdisjoint(state["args"]))
            args.resume_from = Path(tmp) / "historical.pt"
            for drop in (d1.R4_DEFAULTS, d1.R3_DEFAULTS):
                for key in drop:
                    del state["contract"][key]
                torch.save(state, args.resume_from)
                self.assertEqual(d1.resume_checkpoint(args, p, opt, scheduler), (0, {}))
            with torch.no_grad():
                p.brain.feat_mean[17] = .7
            with self.assertRaisesRegex(ValueError, "normalization"):
                d1.resume_checkpoint(args, p, opt, scheduler)
            state["contract"]["profile_mode"] = "full"
            torch.save(state, args.resume_from)
            with self.assertRaisesRegex(ValueError, "--dyn6-mode wide"):
                d1.resume_checkpoint(args, p, opt, scheduler)

    def test_panel_text_cache(self):
        front = dict(phrases=[dict(words=["word"])], flat=[dict(isDiph=True, wordEnd=True)])
        plan = dict(segments=[dict(kind="vowel", ipa="a", t0=.05, t1=.06),
                              dict(kind="vowel", ipa="i", t0=.06, t1=.07)])
        daemon = SimpleNamespace(get_cached_plan_info=lambda rows: {r["id"]: plan for r in rows})
        encoder = SimpleNamespace(encode_batch=lambda texts, words: [torch.ones(1, text.TEXT_DIM)] * len(texts))
        with patch.object(panel_cache, "fetch_frontends", lambda d, rows: {r["id"]: front for r in rows}):
            payload = panel_cache.build_cache(daemon, encoder)
        self.assertEqual(payload["version"], "panel_text_v2")
        self.assertEqual({k: len(v) for k, v in payload["panels"].items()},
                         {"dev16": 16, "paired_modern_32": 32})
        batch = mixed()
        n = batch["sizes"][0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.pt"
            pack.atomic_save(payload, path)
            args = options(tmp, "--from-rust", "--panel-text-cache", str(path))
            for name, ids in payload["panels"].items():
                rows = [dict(id=uid) for uid in ids]
                clips = [(uid, "male", n, batch["base_phys"][:1], batch["plan"][:1], None) for uid in ids]
                with patch.object(d1, "_trace_clips", return_value=clips), \
                        patch.object(sf, "read", return_value=(np.ones(n, dtype=np.float32), 48000)):
                    batches = d1._trace_batches(args, {}, torch.device("cpu"), name, rows, None)
                self.assertEqual(sum(len(b["ids"]) for _, b, _ in batches), len(ids))
                for _, b, _ in batches:
                    self.assertTrue(b["text_features"].any())
                    for j in range(len(b["ids"])):
                        self.assertFalse(b["text_features"][j, 0].any())
                        self.assertTrue(b["text_features"][j, 10].all())
                        self.assertFalse(b["text_features"][j, 14].any())
            payload["features"][ids[-1]] = torch.zeros(1, text.TEXT_DIM)
            pack.atomic_save(payload, path)
            with patch.object(d1, "_trace_clips", return_value=clips[-1:]), self.assertRaises(AssertionError):
                d1._trace_batches(args, {}, torch.device("cpu"), name, rows[-1:], None)

    def test_batched_render_parity_and_sharding(self):
        from .kernel import waveguide_unified_36cell_cuda as wave_mod
        with self.assertRaises(ValueError):
            wave_mod.build("float32", host=True, fw=-1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = options(root, "--from-rust")
            args.dev16_teacher_wav_dir = root
            model, tract = planner(), d1.UnifiedTract()
            model.eval()
            criterion = d1.LossTeacherD1(TinyWavLM())
            batch = mixed()
            items = [dict(id="c0", body="male", plan_word_timings=[[.01, .06]]),
                     dict(id="c1", body="female", plan_word_timings=[[.01, .05]])]
            n0, n1 = batch["sizes"][0], batch["sizes"][1] - 240
            f1 = (n1 + d1.HOP - 1) // d1.HOP
            clips = [("c0", "male", n0, batch["base_phys"][:1], batch["plan"][:1], None),
                     ("c1", "female", n1, batch["base_phys"][1:2, :f1], batch["plan"][1:2, :(f1 + 1) // 2], None)]
            for uid, n in (("c0", n0), ("c1", n1)):
                sf.write(root / f"{uid}.wav", torch.randn(n).numpy() * .03, 48000)
            torch.save({"c0": torch.randn(1, text.TEXT_DIM), "c1": torch.randn(1, text.TEXT_DIM)}, root / "text.pt")
            cache = text.TextCache(root / "text.pt")
            with patch.object(d1, "_trace_clips", side_effect=lambda *a, rank, world: clips[rank::world]):
                b_single_0 = d1._trace_batches(args, model.cfg, torch.device("cpu"), "dev16", items, cache, rank=0, world=2)
                b_single_1 = d1._trace_batches(args, model.cfg, torch.device("cpu"), "dev16", items, cache, rank=1, world=2)
                b_batched = d1._trace_batches(args, model.cfg, torch.device("cpu"), "dev16", items, cache, rank=0, world=1, batch_size=2)
            with torch.no_grad():
                w0, s0 = d1._render(model, tract, criterion, items, b_single_0)
                w1, s1 = d1._render(model, tract, criterion, items, b_single_1)
                wb, sb = d1._render(model, tract, criterion, items, b_batched)
            merged_w = {**w0, **w1}
            self.assertEqual(set(merged_w), {"c0", "c1"})
            self.assertEqual(set(wb), {"c0", "c1"})
            for uid in ("c0", "c1"):
                diff = float(np.max(np.abs(merged_w[uid] - wb[uid])))
                self.assertLess(diff, 1e-5, f"{uid} diff={diff}")
                self.assertAlmostEqual({**s0, **s1}[uid]["abs_mel"], sb[uid]["abs_mel"], places=4)
                self.assertAlmostEqual({**s0, **s1}[uid]["abs_wavlm"], sb[uid]["abs_wavlm"], places=4)
                self.assertGreater(sb[uid]["pre_peak_max"], 0.)
                self.assertAlmostEqual({**s0, **s1}[uid]["pre_peak_max"], sb[uid]["pre_peak_max"], places=5)

    def test_pre_peak_panel_aggregation_without_teacher(self):
        from exp_phys.diff_fdtd import eval_multi_metrics as metrics
        items = [dict(id="x", body="male"), dict(id="y", body="female")]
        result = dict(overall={}, male={}, female={}, clips=items)
        waves = {row["id"]: np.ones(4) for row in items}
        scores = {"x": dict(pre_peak_max=1.2), "y": dict(pre_peak_max=.8)}
        with patch.object(train.t.gate, "_write", return_value=(None, [Path(".")])), \
                patch.object(train.t.gate, "_score", return_value=result), \
                patch.object(metrics, "JUDGES", {}), patch.object(metrics, "_aggregate", return_value={}):
            actual = d1._score_panel("paired", items, waves, scores, None, None, 3)
        self.assertEqual([actual[k]["pre_peak_max"] for k in ("overall", "male", "female")],
                         [1.2, 1.2, .8])
        self.assertNotIn("abs_mel", actual["overall"])

    def test_r3b_contract_versioning(self):
        args = options("run", "--from-rust", "--profile-mode", "full", "--phys-mode", "relaxed")
        contract = d1._contract(args, 1)
        self.assertEqual(contract["bias_scale_v"], 2)
        self.assertEqual(contract["relaxed_static_trust"], .02)

    def test_eval_text_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # A training-only checkpoint must never be opened by the evaluation path.
            args = options(root, "--from-rust", "--teacher-ckpt", "unused.pt", "--u-loss-weight", "1")
            args.dev16_teacher_wav_dir = root
            model, tract = planner(), d1.UnifiedTract()
            criterion = d1.LossTeacherD1(TinyWavLM())
            batch = mixed()
            items = [dict(id="dev", body="male", plan_word_timings=[[.01, .08]])]
            clip = ("dev", "male", batch["sizes"][0], batch["base_phys"][:1], batch["plan"][:1], None)
            sf.write(root / "dev.wav", torch.randn(clip[2]).numpy() * .03, 48000)
            torch.save({"dev": torch.randn(1, text.TEXT_DIM)}, root / "text.pt")
            cache = text.TextCache(root / "text.pt")
            with patch.object(d1, "_trace_clips", return_value=[clip]):
                batches = d1._trace_batches(args, model.cfg, torch.device("cpu"), "dev16", items, cache)
            calls = []

            def observe(_, inputs):
                self.assertFalse(torch.is_grad_enabled())
                self.assertNotIn("pcm", inputs[0])
                calls.append(inputs[0]["text_features"])

            def score(name, rows, waves, scores, *unused):
                self.assertTrue(torch.isfinite(torch.tensor(list(scores["dev"].values()))).all())
                random.random(), torch.rand(1), np.random.random()
                return dict(overall=dict(utmosv2=3.5, wer=.1, true_flutter=.1, n_over_1=0))

            model.register_forward_pre_hook(observe)
            initial = train._rng(model.level.device)
            with patch.object(train.t, "Scorer"), patch.object(d1, "_score_panel", side_effect=score):
                d1.evaluate(args, model, tract, criterion, {"dev16": (items, batches)}, {}, 0, 0, 1)
            self.assertTrue(model.training)
            self.assertTrue((root / "dev16_step0.json").is_file())
            self.assertTrue(torch.equal(calls[0][0], text.align_words(cache["dev"], [[.01, .08]], 18, clock=1)))
            self.assertEqual(criterion.wavlm.calls, [(False, False), (False, False)])
            self.assertTrue(torch.equal(initial["torch"], torch.get_rng_state()))
            self.assertEqual(initial["python"], random.getstate())
            self.assertEqual(initial["numpy"], train._rng(model.level.device)["numpy"])


if __name__ == "__main__":
    unittest.main()
