"""Offline CPU regression tests for Stage 5 v5.2."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import partial
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, mock_open, patch

import numpy as np
import soundfile as sf
import torch

import diag_v51_grads as diag
import diff_motor_brain_v5 as motor
import eval_brain_v5_dev16 as dev
import eval_multi_metrics as metrics
import loss_v4 as loss
import train_diff_brain_v5 as train
from diff_motor_brain_v5 import BRAIN_SCHEMA_V51, BRAIN_SCHEMA_V52, V52_RETAINED_FAST_ROWS
from test_v51_fixes import _batch, _controls, _training_fixture


PANEL = Path(__file__).with_name("paired_modern_32.json")
RETAINED = [*range(21), *(21 + i for i in V52_RETAINED_FAST_ROWS)]


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(52)


def _small_planner(schema=BRAIN_SCHEMA_V51):
    small = partial(motor.DiffMotorBrainV5, d_model=16, n_layers=1, grad_checkpoint=False)
    with patch.object(motor, "DiffMotorBrainV5", small):
        return motor.Planner(brain_schema=schema)


def _pitch_source(*xs, **aux):
    return aux["glot_ctrl"]["f0_hz"].repeat_interleave(240, dim=1)


class NativePitchAndPanels(unittest.TestCase):
    def test_paired_panel(self):
        panel = json.loads(PANEL.read_text())
        locked = json.loads(train.PANEL.read_text())
        canonical = loss.sanitize_transcript
        forbidden = {canonical(r["text"]) for k in ("dev16", "held16") for r in locked[k]}
        self.assertEqual(panel["sample_rate"], 48000)
        rows = panel[train.PAIRED_KEY]
        self.assertEqual(len(rows), 32)
        cats = {r["cat"] for r in locked["dev16"]}
        self.assertEqual(len(cats), 8)
        self.assertEqual(Counter(r["cat"] for r in rows), {cat: 4 for cat in cats})
        unique = set()
        for i in range(16):
            male, female = rows[2*i:2*i+2]
            self.assertEqual((male["text"], male["cat"]), (female["text"], female["cat"]))
            for row, sex in zip((male, female), ("male", "female")):
                self.assertEqual(row["id"], f"pm_{i+1:02d}_{sex[0]}")
                self.assertEqual(row["body"], sex)
                self.assertEqual(row["split"], train.PAIRED_KEY)
                self.assertRegex(row["text"], r"^[a-zA-Z ,]+[.!?]$")
                unique.add(canonical(row["text"]))
        self.assertEqual(len(unique), 16)
        self.assertFalse(unique & forbidden)

    def test_paired_evaluator_loads_both_profiles_for_all_items(self):
        args = train.parse_args(["--train", "--paired-eval-panel", str(PANEL),
                                 "--paired-eval-trace-dir", "paired_traces"])
        args.panel, args.trace_dir = args.paired_eval_panel, args.paired_eval_trace_dir
        trace = (None, None, None, np.zeros(3840), None, None, np.zeros((8, 12)), None)
        packed = np.zeros((16, motor.BASE_PHYS_V5_DIM), np.float32)
        with patch.object(dev.w, "DiffMultiOrganTractV4"), patch.object(torch.cuda, "Stream"), \
                patch.object(dev, "read_trace_v5", return_value=trace) as read, \
                patch.object(dev, "prepare_controls") as prepare, patch.object(dev, "pack_controls_v5", return_value=packed):
            panel = dev.Dev16(args, json.loads(dev.CONFIG.read_text()), "cpu", panel_key=train.PAIRED_KEY)
        self.assertEqual(len(panel.clips), 32)
        self.assertEqual([c.args[1]["base_f0"] for c in prepare.call_args_list],
                         [dev.gate.BASE_F0[it["body"]] for it in panel.items])
        self.assertTrue(all(c.args[0] == Path("paired_traces") for c in read.call_args_list))

    def test_native_evaluation_with_and_without_enrollment(self):
        planner = _small_planner(BRAIN_SCHEMA_V52).eval()
        planner.set_encoder_frozen(True)
        batch = _batch()
        bp, plan = batch["base_phys"][:1], batch["plan"][:1]
        with torch.no_grad():
            planner.brain.fast_head.bias[0] = .6
        panel = dev.Dev16.__new__(dev.Dev16)
        panel.panel_key, panel.device = train.PAIRED_KEY, torch.device("cpu")
        panel.items, panel.speakers, panel.tract = [], {}, _pitch_source
        panel.clips = [("test", "male", 3840, bp, plan, Mock())]
        panel.refs = (batch["ref_mel"], batch["mel_mask"], batch["refs"])
        factor = 2 ** (.25 * math.tanh(.6))
        with patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "stream"), \
                patch.object(torch.Tensor, "record_stream"), patch.object(dev, "propagate", lambda q, *_: q), \
                patch.object(dev, "score", side_effect=lambda name, items, raw, scorer: dict(hz=raw["test"][0])), \
                patch.object(planner.brain, "forward", wraps=planner.brain.forward) as forward, \
                patch.object(planner.brain, "physical_controls", wraps=planner.brain.physical_controls) as phys:
            enrolled = panel.evaluate(planner, None)
            self.assertFalse(enrolled["native_f0"])
            self.assertAlmostEqual(enrolled["hz"], 128 * factor, places=4)
            for refs in (panel.refs, None):
                panel.refs = refs
                result = panel.evaluate(planner, None, native_f0=True)
                self.assertTrue(result["native_f0"])
                self.assertAlmostEqual(result["hz"], 150 * factor, places=4)
                self.assertIsNone(phys.call_args.kwargs["f0_target"])
            self.assertIsNone(phys.call_args.kwargs["l_scale"])
            torch.testing.assert_close(forward.call_args.args[2], bp.new_zeros(1, motor.SPK_DIM))
            panel.clips = [("test", "male", 3840, bp, None, Mock())]
            self.assertEqual(panel.evaluate(planner, None, native_f0=True)["hz"], 150.)
            self.assertEqual(phys.call_args.args[0].size(-1), 29)

    def test_standalone_restores_checkpoint_before_loading_and_honors_override(self):
        for step, schema, flags, native, frozen in (
                (9, BRAIN_SCHEMA_V52, [], True, True),
                (10, BRAIN_SCHEMA_V52, ["--no-fixed-body-native-f0"], False, False),
                (65, None, ["--fixed-body-native-f0"], True, True)):
            state = dict(step=step, config={}, schema=dev.SCHEMA, planner={"weights": 1},
                         args=dict(cache_dir="cache"))
            if schema:
                state["brain_schema"] = schema
                state["args"].update(freeze_encoder_steps=9, encoder_z_bound=.03, fixed_body_native_f0=True)
            with self.subTest(step=step), patch.object(dev, "Planner") as make, \
                    patch.object(dev, "Dev16") as panel, patch.object(dev, "cache_meta"), \
                    patch.object(dev, "Scorer"), patch.object(torch, "load", return_value=state), \
                    patch.object(Path, "read_text", return_value="{}"), patch.object(Path, "mkdir"), \
                    patch.object(Path, "open", mock_open()):
                panel.return_value.evaluate.return_value = {}
                dev.main(["--ckpt", "brain.pt", "--panel-key", train.PAIRED_KEY, "--out", "unused.json", *flags])
                make.assert_called_once_with(cfg={}, z_bound=.03 if schema else .10,
                                             brain_schema=schema or BRAIN_SCHEMA_V51)
                self.assertEqual(make.return_value.method_calls[:2],
                                 [call.set_encoder_frozen(frozen), call.load_state_dict(state["planner"])])
                self.assertEqual(panel.call_args.kwargs["panel_key"], train.PAIRED_KEY)
                self.assertIs(panel.return_value.evaluate.call_args.kwargs["native_f0"], native)

    def test_trace_builder_skips_existing_and_publishes_metadata_last(self):
        import build_base_phys_sidecar_v3 as v3
        items = json.loads(PANEL.read_text())[train.PAIRED_KEY][:2]
        cfg = json.loads(dev.CONFIG.read_text())
        root = Path("traces")
        uid = items[1]["id"]
        plan = dict(dt=.01, base_f0=dev.gate.BASE_F0["female"], n_frames=2,
                    features=np.zeros((2, 30)), end=.02)
        files = [Path("tmp") / (uid + ext) for ext in ("_trace.json", "_ctrl.f32")]
        with patch.object(dev, "ChimeraDaemon") as daemon, patch.object(Path, "mkdir"), \
                patch.object(Path, "exists", lambda p: p.name.startswith("pm_01_m")), \
                patch.object(dev, "extract_plan_features_daemon", return_value={uid: plan}) as extract, \
                patch.object(v3, "_motor", return_value=(None, {})) as net, \
                patch.object(v3, "_predict", return_value={uid: np.zeros((2, v3.MOTOR_DIM))}), \
                patch.object(dev.tempfile, "TemporaryDirectory") as temp, \
                patch.object(Path, "iterdir", return_value=files), patch.object(dev.os, "link") as link, \
                patch.object(np, "save"), patch.object(np, "savez"):
            temp.return_value.__enter__.return_value = "tmp"
            dev.ensure_panel_traces(root, items[:1], cfg)
            daemon.assert_not_called()
            dev.ensure_panel_traces(root, items, cfg)
            extract.assert_called_once_with(daemon.return_value, items[1:], cfg)
            net.assert_called_once_with(dev.MOTOR)
            job, = daemon.return_value._call.call_args.args[0]["jobs"]
            self.assertEqual((job["stem"], job["f0_hz"]), (uid, dev.gate.BASE_F0["female"]))
            daemon.return_value.close.assert_called_once()
            self.assertEqual([c.args[1] for c in link.call_args_list], [root / f.name for f in reversed(files)])


class TrainingPitch(unittest.TestCase):
    def test_train_outliers_are_removed_from_all_pools(self):
        rows = [dict(body=sex, id=str(i), speaker="train", text=f"clip {i}")
                for i, sex in enumerate(["male"] * 6 + ["female"] * 6)]
        stats = torch.zeros(12, 162)
        stats[:, 160] = torch.tensor([128, 63, 129, 64, 96, 100, 256, 127, 300, 128, 175, 200]).log2()
        groups = {0: [[1, 3], [2, 4], [5]], 1: [[3], [4], [5]], 2: [[3], [4], [5]],
                  6: [[7, 9], [10], [11]], 7: [[9], [10], [11]], 9: [[8], [10], [11]]}
        meta = dict(config=dict(disable_cavity=True, no_cavity=True), gate_passed=True,
                    index=dict(train=rows, val=[]), queries=dict(train=list(groups), val=[7]),
                    references=dict(train=groups, val={7: [1, 2, 3]}), reference_stats=dict(train=stats))
        with patch.object(train, "cache_meta", return_value=meta), patch.object(train, "_source_meta", return_value={}), \
                patch("builtins.print") as log:
            train._metadata(Path("cache"), set(), male_f0_min=64., male_f0_max=128.,
                            female_f0_min=128., female_f0_max=256.)
        self.assertEqual(meta["queries"], dict(train=[0, 6], val=[7]))
        self.assertEqual(meta["references"], dict(train={0: [[3], [4], [5]], 6: [[9], [10], [11]]},
                                                  val={7: [1, 2, 3]}))
        self.assertIn("male:kept=1", log.call_args.args[0])
        self.assertIn("female:kept=1", log.call_args.args[0])

    def test_clamp_applies_to_control_and_enrollment_trust(self):
        planner, b = _small_planner(), _batch()
        u, body, prop, glot, *_ = planner(b)
        def controls(bounds):
            return planner.brain.physical_controls(
                u, b["base_phys"], body, prop, glot, 3840, b["noise"], b["frames"],
                f0_target=torch.tensor([40., 360.]), enrolled_f0=torch.tensor([300., 50.]),
                base_f0_ref=torch.tensor([150., 150.]), retarget_f0_clamp=bounds)[2:]
        c, base = controls((.9, 1.2))
        torch.testing.assert_close(c["f0_hz"][:, 0], torch.tensor([135., 180.]))
        torch.testing.assert_close(base["f0_hz"][:, 0], torch.tensor([180., 135.]))
        for bad in ((0., 1.), (1., .5), (.5, float("inf")), (math.nan, 1.)):
            with self.assertRaises(ValueError):
                controls(bad)

    def test_training_keeps_aligned_retarget_and_disables_ordinary(self):
        args = train.parse_args(["--train", "--fixed-body-native-f0", "--retarget-f0-clamp", ".8,1.2"])
        planner, batch, teachers = _training_fixture(args)
        planner.set_encoder_frozen(True)
        opt = train._optimizer(planner, args)
        with patch.object(train, "propagate", lambda q, *_: q), \
                patch.object(planner.brain, "physical_controls", wraps=planner.brain.physical_controls) as phys:
            for aligned in (True, False):
                if not aligned:
                    del batch["pcm"]
                train.update(args, planner, planner, _pitch_source, batch, teachers, opt)
                kwargs = phys.call_args.kwargs
                self.assertIs(kwargs["retarget_f0"], aligned)
                self.assertIs(kwargs["f0_target"] is not None, aligned)
                self.assertEqual(kwargs["retarget_f0_clamp"], (.8, 1.2))

    def test_native_ordinary_validation(self):
        row = dict(id="one", samples=3840, is_female=False, dataset="source", text="one")
        with patch.object(train, "collate"), patch.object(train, "to_device"), \
                patch.object(train, "render", return_value=(torch.ones(1, 3840),)) as render, \
                patch.object(train.sf, "write"), patch.object(train.shutil, "rmtree"), \
                patch.object(train.gate, "_score", return_value={}):
            result, *_ = train.score_ordinary(None, None, {(0,): row}, [(0,)], None, "cpu", 1, 0, 1,
                                              Path("unused"), native_f0=True)
        self.assertFalse(render.call_args.kwargs["retarget_f0"])
        self.assertTrue(result["native_f0"])

    def test_options_and_shared_diagnostic(self):
        args = train.parse_args(["--train"])
        self.assertEqual((args.brain_schema, args.retarget_f0_clamp), (BRAIN_SCHEMA_V51, (.65, 1.55)))
        self.assertFalse(args.fixed_body_native_f0)
        self.assertIsNone(args.paired_eval_panel)
        self.assertIsNone(args.init_from_ckpt)
        self.assertEqual(train._aligned_loss("cpu", args).ffts, loss.v3.FFTS_V3)
        args = diag.parse_args(["--consonant-stop-weight", "2", "--consonant-fric-weight", "1.5",
                                "--voiced-tilt-weight", ".1", "--voiced-period-weight", ".2",
                                "--retarget-f0-clamp", "1,1", "--brain-schema", BRAIN_SCHEMA_V52])
        criterion = train._aligned_loss("cpu", args)
        self.assertEqual((criterion.consonant_stop_weight, criterion.consonant_fric_weight), (2., 1.5))
        self.assertEqual((criterion.weights["voiced_tilt"], criterion.weights["voiced_period"]), (.1, .2))
        self.assertEqual(args.retarget_f0_clamp, (1., 1.))
        for flags in (["--retarget-f0-clamp", "1"], ["--retarget-f0-clamp", "nan,1"],
                      ["--male-f0-max", "99", "--male-f0-min", "100"], ["--female-f0-min", "-1"],
                      ["--consonant-fric-weight", ".5"], ["--voiced-tilt-weight", "-.1"],
                      ["--voiced-period-weight", "inf"], ["--resume", "--init-from-ckpt", "old.pt"]):
            with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                train.parse_args(["--train", *flags])


class ConsonantLoss(unittest.TestCase):
    def test_knot_boundaries_precedence_cutoff_and_unit_mean(self):
        for bad in (.999, math.nan, math.inf):
            with self.assertRaises(ValueError):
                loss.LossV4(consonant_stop_weight=bad)
            with self.assertRaises(ValueError):
                loss.LossV4(consonant_fric_weight=bad)
        # Two clips, one entirely quiet. The last frame in the first clip is padding.
        act = torch.tensor([[True]*4 + [False]*2, [False]*6])
        q = ~act
        q[0, -1] = False
        keep = loss.bandwidth_mask(512, [24000, 48000])
        mx = torch.full((2, 6, 257), .001)
        mx[..., 5] = 1.
        mx[0, 0, 118:] = 1000.  # Bin 117 is still below the 11 kHz cutoff.
        mx[0, 3, 40] = 2.
        k0 = torch.arange(6).expand(2, -1) * 4
        art, jet = torch.zeros(2, 24, 13), torch.zeros(2, 24)
        art[0, 6, 7] = .1  # Inclusive right knot of frame 1.
        jet[0, [4, 8]] = .1  # A stop takes precedence over an overlapping jet.
        base = dict(art=art.requires_grad_(), jet_level=jet.requires_grad_())
        weights = loss._consonant_weights(mx.requires_grad_(), mx.square(), keep, act, q, base,
                                          (None, k0, k0+2), 512, 3., 2.)
        self.assertFalse(weights.requires_grad)
        torch.testing.assert_close(weights[0], torch.tensor([.5, 1.5, 1., 1., 1., 0.]))
        self.assertEqual(weights[act].mean(), 1.)
        self.assertTrue(weights[q].eq(1.).all())
        # Distinguish jets and HF energy from an unweighted event at unit mean.
        weights = loss._consonant_weights(mx, mx.square(), keep, act, q, base, (None, k0, k0+2), 512, 2., 3.)
        torch.testing.assert_close(weights[0, :4], torch.tensor([1., 2., 3., 3.]) * (4/9))

    def test_positive_flux_requires_recent_closure_or_stronger_fallback(self):
        mx = torch.full((1, 4, 257), .001)
        mx[..., 5] = 1.
        mx *= torch.tensor([0., .4, .8, 1.4]).exp()[None, :, None]
        act = torch.ones(1, 4, dtype=torch.bool)
        k0 = torch.tensor([[0, 4, 8, 12]])
        def measure(base):
            return loss._consonant_weights(mx, mx.square(), loss.bandwidth_mask(512, [24000]),
                                           act, ~act, base, (None, k0, k0+2), 512, 3., 2.)
        area = torch.ones(1, 16, 36)
        area[0, 0, 7] = .1
        torch.testing.assert_close(measure({"A": area}), torch.tensor([[1., 3., 1., 1.]]) * (4/6))
        torch.testing.assert_close(measure({}), torch.tensor([[1., 1., 1., 3.]]) * (4/6))

    def test_closed_form_post_cmn_and_raw_silence_all_four_resolutions(self):
        pcm = torch.zeros(1, 7680)
        ps = torch.zeros(1, 32)
        ps[:, :10] = 1.
        batch = dict(pcm=pcm, sizes=[7680], frames=torch.tensor([32]), control_hz=200)
        criterion = loss.LossV4(cmn_mrstft=True, cmn_mel=True, consonant_stop_weight=3., consonant_fric_weight=2.)
        self.assertEqual(criterion.ffts, (256, 512, 1024, 2048))
        for stop, weight in ((True, 3.), (False, 2.)):
            art, jet = torch.zeros(1, 32, 13), torch.zeros_like(ps)
            art[0, 0, 7], jet[0, 0] = float(stop), float(not stop)
            batch["base_phys"] = dict(Psub=ps, art=art, jet_level=jet)
            spectra = [torch.zeros(1, 12, 1025)]
            expected = []
            for n in criterion.ffts:
                hop = n // 4
                frames = (pcm.size(1) - n) // hop + 1
                k = math.ceil(2400 / hop)
                events = math.ceil(240 / hop)  # The first knot contributes until the next 5 ms knot.
                x = torch.full((1, frames, n//2+1), .2)
                x[..., 1:n//32] = 30.  # Low-frequency target without a fricative trigger.
                y = x.clone()
                y[:, 0] *= 2.
                y[:, k:] = .002
                spectra.extend((y, x))
                # One doubled active frame. Unweighted CMN leaves (k-1)/k of
                # its log difference on it and 1/k on each other active frame.
                def reduction(target, pred, tau):
                    delta = (loss.v2._log(pred) - loss.v2._log(target)).mean().item()
                    other = (events-1) * weight + (k-events)
                    active_sum = delta * ((k-1)*weight + other) / (weight + other)
                    silent_sum = (frames-k) * .5 * math.log1p((.002**2-1e-12) / tau)
                    return (active_sum + silent_sum) / frames
                expected.append(reduction(x[0, 0], y[0, 0], 1e-6))
                if n == 2048:
                    mel = x[0, 0].square() @ criterion.mel_bank.T
                    expected_mel = reduction(mel, 4*mel, criterion.tau_mel)
            with patch.object(loss.v2, "_stft", side_effect=spectra):
                terms = criterion(pcm, batch)
            self.assertAlmostEqual(terms["mrstft"].item(), np.mean(expected), places=5)
            self.assertAlmostEqual(terms["mel"].item(), expected_mel, places=5)
            self.assertEqual(terms["q_mel"], 7)


def _voiced_batch():
    pcm = .05 * torch.randn(3, 3840)
    valid = torch.ones(3, 8, dtype=torch.bool)
    voicing = torch.zeros(3, 16)
    voicing[0] = 1.
    voicing[1, 8] = 1.  # Exactly one supported knot. Row 2 has none.
    base = dict(Psub=torch.ones_like(voicing), voicing=voicing)
    batch = dict(pcm=pcm, sizes=[3840]*3, frames=torch.tensor([16]*3), control_hz=200, base_phys=base,
                 pitch_valid=valid, voiced=valid, f0=torch.full((3, 8), 100.), lag=torch.full((3, 8), 480),
                 rho=torch.full((3, 8), .9))
    f0 = torch.full((3, 16), 200.)
    f0[:, 4:14:2] = torch.tensor([55., 90., 120., 500., 60.])
    return batch, dict(f0_hz=f0.requires_grad_(), v_logit=torch.zeros_like(f0))


class VoicedLoss(unittest.TestCase):
    def test_detached_predicted_lag_grain_and_finite_waveform_gradients(self):
        batch, controls = _voiced_batch()
        t = torch.arange(3840) / loss.FS
        tone = (.01 * torch.sin(2 * math.pi * 1000 * t)
                + torch.exp(100 * t - 8) * torch.sin(2 * math.pi * 7000 * t))
        y = (tone + .005 * torch.randn_like(batch["pcm"])).requires_grad_()
        criterion = loss.LossV4(weights=dict(voiced_period=1., voiced_tilt=1.), cmn_mel=True,
                                cmn_mrstft=True, consonant_stop_weight=2., consonant_fric_weight=1.5)
        with patch.object(loss.v2, "_periodicity", wraps=loss.v2._periodicity) as periodicity:
            terms = criterion(y, batch, controls)
        target, prediction = periodicity.call_args_list
        self.assertTrue(target.args[1].eq(480).all())
        wy, lag = prediction.args
        self.assertFalse(lag.requires_grad)
        torch.testing.assert_close(lag, torch.tensor([[872, 533, 400, 115, 800]]).expand(3, -1))
        penalty = (.85 - loss.v2._periodicity(wy, lag)).relu()
        expected = (penalty[0, 1:4].mean() + penalty[1, 2]) / 3
        torch.testing.assert_close(terms["voiced_period"], expected)
        for key in ("voiced_period", "voiced_tilt"):
            grad, pitch_grad = torch.autograd.grad(terms[key], (y, controls["f0_hz"]),
                                                   allow_unused=True, retain_graph=True)
            self.assertIsNone(pitch_grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue(grad[0].any())
            self.assertFalse(grad[2].any())
        (terms["loss"] + terms["mrstft"] + terms["mel"]).backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_utterance_centering_singleton_absolute_guard_and_empty_support(self):
        batch, controls = _voiced_batch()
        criterion = loss.LossV4(weights=dict(voiced_tilt=1.))
        dx = torch.tensor([[0., 1., 3., -2.], [0., 0., 1., 0.], [0., 0., 0., 0.]])
        def measure(delta):
            dy = (dx + delta).requires_grad_()
            with patch.object(loss, "_tilt_flatness", side_effect=[(dy, dy*0), (dx, dx*0)]):
                terms = criterion(batch["pcm"], batch, controls)
            terms["loss"].backward()
            self.assertTrue(torch.isfinite(dy.grad).all())
            return terms["voiced_tilt"].item()
        self.assertAlmostEqual(measure(torch.ones_like(dx)), 0.)
        delta = torch.tensor([[10., -1., 0., 1.], [0., 3., 2., 0.], [5., 5., 5., 5.]])
        self.assertAlmostEqual(measure(delta), (2*.65/3 + .25*.8)/3, places=6)
        controls["f0_hz"] = torch.full((3, 16), 55.)
        self.assertEqual(measure(delta), 0.)
        silent = torch.zeros_like(batch["pcm"], requires_grad=True)
        terms = criterion(silent, batch, controls)
        self.assertEqual(terms["voiced_period"], 0.)
        (terms["voiced_period"] + terms["voiced_tilt"]).backward()
        self.assertTrue(torch.isfinite(silent.grad).all())


class BrainMigration(unittest.TestCase):
    def test_schema_forward_controls_and_smoothness(self):
        old, new = _small_planner().eval(), _small_planner(BRAIN_SCHEMA_V52).eval()
        self.assertEqual((old.brain.fast_dim, old.brain.out_dim), (11, 32))
        self.assertEqual((new.brain.fast_dim, new.brain.out_dim), (8, 29))
        self.assertEqual(new.brain.live_mask.tolist(), [1.]*26 + [0., 0., 1.])
        with torch.no_grad():
            for head in (old.brain.slow_head, old.brain.fast_head):
                head.weight.normal_(std=.03)
                head.bias.normal_(std=.1)
        ck = dict(schema=train.SCHEMA, planner=old.state_dict(), optimizer={"unused": True})
        with self.assertRaisesRegex(ValueError, "brain schema"):
            train._load_planner_checkpoint(new, ck)
        train._load_planner_checkpoint(new, ck, initialize=True)
        self.assertEqual(ck["planner"]["brain.fast_head.weight"].size(0), 11)
        batch = _batch()
        motor.unpack_controls_v5(batch["base_phys"])["open_g"].uniform_(.1, .9)
        first, second = old(batch), new(batch)
        u, v = first[0], second[0]
        self.assertEqual(v.shape, (2, 16, 29))
        self.assertTrue(v[..., 28].any())
        self.assertFalse(v[..., 26:28].any())
        torch.testing.assert_close(v, u[..., RETAINED])
        legacy, _ = _controls(old, batch, first)
        migrated, base = _controls(new, batch, second)
        self.assertIs(migrated["open_g"], base["open_g"])
        for name, value in legacy.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(migrated[name], value)
        grad, = torch.autograd.grad(migrated["art"][..., 7].sum(), v)
        self.assertTrue(grad[..., 28].any())
        torch.testing.assert_close(motor.smoothness_loss_v5(u, batch["frames"]),
                                   motor.smoothness_loss_v5(v, batch["frames"]))
        # A single live channel still contributes exactly 1/32 of its squared slope.
        example = torch.zeros(1, 2, 29)
        example[0, 1, -1] = 1.
        self.assertAlmostEqual(motor.smoothness_loss_v5(example, torch.tensor([2])).item(),
                               (2 * math.tanh(1.))**2 / 32, places=7)
        with self.assertRaisesRegex(ValueError, "29 controls"):
            _controls(new, batch, first)
        with self.assertRaisesRegex(ValueError, "brain schema"):
            train._load_planner_checkpoint(old, dict(ck, brain_schema=BRAIN_SCHEMA_V52), initialize=True)

    def test_adamw_next_step_and_amsgrad_for_both_group_layouts(self):
        args = train.parse_args(["--train"])
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                old, new = _small_planner(), _small_planner(BRAIN_SCHEMA_V52)
                opt = (torch.optim.AdamW(old.parameters(), lr=args.lr, amsgrad=True)
                       if legacy else train._optimizer(old, args))
                for p in old.parameters():
                    p.grad = torch.randn_like(p)
                opt.step()
                ck = dict(schema=train.SCHEMA, step=123, planner=old.state_dict(),
                          optimizer=deepcopy(opt.state_dict()))
                saved_groups = deepcopy(ck["optimizer"]["param_groups"])
                motor.migrate_v51_to_v52_state(ck)
                self.assertEqual(ck["brain_schema"], BRAIN_SCHEMA_V52)
                self.assertEqual(ck["step"], 123)
                self.assertEqual(ck["optimizer"]["param_groups"], saved_groups)
                train._load_planner_checkpoint(new, ck)
                opt2 = train._optimizer(new, args)
                train._restore_optimizer(opt2, ck["optimizer"], new)
                for name, p in old.named_parameters():
                    q = new.get_parameter(name)
                    rows = list(V52_RETAINED_FAST_ROWS) if name.startswith("brain.fast_head.") else slice(None)
                    torch.testing.assert_close(p[rows], q, rtol=0, atol=0)
                    for key, value in opt.state[p].items():
                        expected = value if key == "step" else value[rows]
                        torch.testing.assert_close(opt2.state[q][key], expected, rtol=0, atol=0)
                    p.grad = torch.randn_like(p)
                    q.grad = p.grad[rows].clone()
                opt.step()
                opt2.step()
                for name, p in old.named_parameters():
                    expected = p[list(V52_RETAINED_FAST_ROWS)] if name.startswith("brain.fast_head.") else p
                    torch.testing.assert_close(new.get_parameter(name), expected, rtol=0, atol=0)

    def test_malformed_optimizer_fails_before_state_change(self):
        planner = _small_planner()
        opt = torch.optim.AdamW(planner.parameters()).state_dict()
        ck = dict(planner=planner.state_dict(), optimizer=opt)
        opt["param_groups"][0]["params"].pop()
        with self.assertRaisesRegex(ValueError, "parameter IDs"):
            motor.migrate_v51_to_v52_state(ck)
        self.assertEqual(ck["planner"]["brain.fast_head.bias"].shape, (11,))
        self.assertNotIn("brain_schema", ck)


class MultiMetricEval(unittest.TestCase):
    def test_cli_core_aggregates_and_missing_judges(self):
        # Use real WAV decoding, flutter and bands without writing panel fixtures to disk.
        items = json.loads(PANEL.read_text())[train.PAIRED_KEY][:4]
        items[-1]["cat"] = "question"
        t = np.arange(24000) / 48000
        audio = ((.5 + .1 * np.sin(2*np.pi*4*t)) * np.sin(2*np.pi*200*t)).astype(np.float32)
        wav = io.BytesIO()
        sf.write(wav, audio, 48000, format="WAV", subtype="FLOAT")
        read = sf.read
        scorer = Mock(device="cpu", whisper_device="cpu")
        scorer.score_utmos_dir.return_value = {it["id"]: i+1 for i, it in enumerate(items)}
        scorer.score_whisper.side_effect = [dict(wer=e/n, errs=e, n_words=n, hyp="example")
                                             for e, n in ((1, 2), (1, 10), (2, 6), (0, 2))]
        panel = json.dumps({train.PAIRED_KEY: items})
        output = mock_open()
        absent = {"scoreq": None, "torchmetrics.functional.audio.nisqa": None, "audiobox_aesthetics.infer": None}
        with patch.dict("sys.modules", absent), patch.object(metrics, "Scorer", return_value=scorer), \
                patch.object(Path, "read_text", return_value=panel), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "mkdir"), patch.object(Path, "open", output), \
                patch.object(sf, "read", side_effect=lambda path, **kw: read(io.BytesIO(wav.getvalue()), **kw)):
            metrics.main(["--wav-dir", "audio", "--panel", str(PANEL), "--panel-key", train.PAIRED_KEY,
                          "--out", "unused.json"])
        result = json.loads(output().write.call_args.args[0])
        self.assertEqual(result["overall"]["wer"], 4/20)
        self.assertEqual(result["male"]["wer"], 3/8)
        self.assertEqual(result["female"]["utmosv2"], 3.)
        self.assertEqual(result["categories"]["question"]["wer"], 0.)
        self.assertEqual(result["overall"]["n_flutter"], 4)
        self.assertGreater(result["overall"]["E_lt300"], .99)
        self.assertEqual(result["clips"][1]["id"], items[1]["id"])
        for name in metrics.JUDGES:
            self.assertIn("unavailable", result["scorers"][name])
            self.assertNotIn(name, result["overall"])

    def test_optional_interfaces_and_isolated_nonfinite_failure(self):
        items = json.loads(PANEL.read_text())[train.PAIRED_KEY][:2]
        scoreq, nisqa, audiobox = Mock(), Mock(), Mock()
        scoreq.return_value.predict.side_effect = [3.1, 3.9]
        nisqa.return_value = torch.arange(5.)
        audiobox.return_value.forward.return_value = [dict(PQ=6.), dict(PQ=8.)]
        modules = {"scoreq": SimpleNamespace(Scoreq=scoreq),
                   "audiobox_aesthetics.infer": SimpleNamespace(initialize_predictor=audiobox),
                   "torchmetrics.functional.audio.nisqa": SimpleNamespace(non_intrusive_speech_quality_assessment=nisqa)}
        with patch.dict("sys.modules", modules), patch.object(Path, "is_file", return_value=True), \
                patch.object(sf, "read", return_value=(np.zeros(48000, dtype=np.float32), 48000)), \
                patch.object(metrics, "Scorer") as core:
            result = metrics.evaluate(Path("wavs"), items, metrics.JUDGES)
            scoreq.assert_called_once_with(data_domain="synthetic", mode="nr")
            self.assertEqual(result["overall"]["scoreq"], 3.5)
            self.assertEqual(result["male"]["nisqa_discontinuity"], 2.)
            self.assertEqual(result["overall"]["audiobox_pq"], 7.)
            scoreq.return_value.predict.side_effect = [3.1, float("nan")]
            result = metrics.evaluate(Path("wavs"), items, ["scoreq", "audiobox"])
            self.assertIn("unavailable", result["scorers"]["scoreq"])
            self.assertNotIn("scoreq", result["clips"][0])
            self.assertEqual(result["overall"]["audiobox_pq"], 7.)
            core.assert_not_called()


if __name__ == "__main__":
    unittest.main()
