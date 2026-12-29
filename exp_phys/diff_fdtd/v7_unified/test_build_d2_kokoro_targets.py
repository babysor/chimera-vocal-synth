"""CPU tests for D2. No model downloads, Rust process or GPU."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_phys.diff_fdtd.v7_unified import build_d2_kokoro_targets as d2


def frontend():
    segments = [dict(ipa=p, wordEnd=i in (3, 7)) for i, p in enumerate("dontstap")]
    flat = [dict(wordEnd=s["wordEnd"], isDiph=i == 1, isVowel=i in (1, 6))
            for i, s in enumerate(segments)]
    phrase = dict(words=["don't", "stop"], segments=segments, intonation="statement", pause=.35)
    return dict(phrases=[phrase], flat=flat)


class Pipeline:
    """Like 0.9.4, expose pitch to the decoder only, not on the result."""

    def __init__(self, lang_code="a", repo_id=d2.REPO_ID):
        assert (lang_code, repo_id) == ("a", "hexgrad/Kokoro-82M")
        self.model = NS(decoder=self, device="cpu")
        self.hook = None

    def register_forward_pre_hook(self, hook):
        self.hook = hook
        return NS(remove=lambda: setattr(self, "hook", None))

    def __call__(self, text, voice):
        assert voice in ("af_heart", "am_michael")
        for _ in text.splitlines():
            f0 = np.linspace(158, 215, 48)
            f0[8:12] = 0
            if self.hook:
                self.hook(self, (None, f0[None]))
            tokens = [NS(text=w, start_ts=a, end_ts=b, phonemes=w) for w, a, b in (
                ("Do", .1, .2), ("n’t", .2, .3), (",", .3, .375), ("STOP!", .375, .55))]
            yield NS(tokens=tokens, pred_dur=np.array([7, 4, 4, 3, 4, 2]),
                     audio=np.sin(np.arange(14400) * .03).astype(np.float32) * .1)


class Daemon:
    """Simulate the extra Rust onset, a vowel scale and diphthong expansion."""

    def __init__(self, **kwargs):
        self.cfg = json.loads(d2.CONFIG.read_text())

    def _call(self, req):
        cmd = req["cmd"]
        if cmd == "clear":
            return dict(ok=True)
        if cmd == "plan":
            self.item, = req["plans"]
            return dict(ok=True, n=1)
        item = self.item
        sex = item["body"]
        if cmd == "cached_plan_info":
            assert req["plan_ids"] == [item["id"]]
            t, segs = item["t0"], []
            durs = iter(item["seg_durs"])
            for ph in item["phrases"]:
                t += .03
                for s in ph["segments"]:
                    count = 2 if s["ipa"] == "o" else 1
                    dt = next(durs) * (.99 if count == 2 else 1.) / count
                    for _ in range(count):
                        segs.append(dict(t0=t, t1=t + dt, ipa=s["ipa"], kind="phone"))
                        t += dt
                t += ph["pause"]
            self.end = t
            return dict(ok=True, items=[dict(end=t, segments=segs)])
        job, = req["jobs"]
        assert job["plan_id"] == item["id"] and item["f0_hz"] == d2.wire.BASE[sex]
        assert req["disable_cavity"] and req["float"]
        bare = "profile" not in job
        if bare:
            assert cmd == "plan_features" and set(job) == {"plan_id", "stem"}
        else:
            assert job["f0_hz"] == item["f0_hz"]
            assert all(job[k] == self.cfg[f"{k}_{sex}"] for k in ("profile", "v2"))
        n = self.end + item["tail"]
        meta = dict(stem=job["stem"], base_f0=item["f0_hz"], is_female=sex == "female")
        if cmd == "plan_features":
            x = np.zeros((math.ceil(n / .01), 31))
            x[:, 0] = np.log2(np.resize(np.array(item["f0_track"])[:, 1], len(x)) / item["f0_hz"])
            x[:, 17] = .01 if bare else .9
            x[:, 30] = meta["is_female"]
            return dict(ok=True, items=[dict(**meta, n_frames=len(x), dt=.01, end=self.end,
                                             feat_dim=31, features=x.tolist())])
        assert cmd == "trace_physics"
        assert np.shape(job["motor_track_100hz"]) == (math.ceil(n / .01), 12)
        self.trace = dict(**meta, fs_out=48000, n_samples_out=round(n * 48000),
                          body_is_female=meta["is_female"])
        return dict(ok=True, n=1)

    def close(self):
        pass


class Physics(d2.Physics):
    def __init__(self, daemon, *_):
        self.daemon, self.cfg = daemon, daemon.cfg
        self.profiles = d2.VOICES
        self.fetch = lambda _, rows: {r["id"]: frontend() for r in rows}
        self.v5 = NS(SCHEMA=d2.wire.SCHEMA, read_trace_v5=lambda *_: (daemon.trace,),
                     prepare_controls=lambda *_: np.ones((120, 218)), pack_controls_v5=lambda x: x)

    def predict(self, x):
        np.testing.assert_allclose(x[:, 17], .9)
        return np.zeros((len(x), 12))


def run_cli(*args):
    modules = {"kokoro": NS(KPipeline=Pipeline),
               "exp_phys.eval_harness": NS(ChimeraDaemon=Daemon, DEFAULT_BIN=None)}
    if importlib.util.find_spec("soxr"):
        importlib.import_module("soxr")  # Load the native module before patch.dict snapshots sys.modules.
    else:
        def resample(x, src, dst, quality):
            assert (src, dst, quality) == (24000, 48000, "HQ")
            return np.repeat(x, 2)
        modules["soxr"] = NS(resample=resample)
    with patch.dict(sys.modules, modules), patch.object(d2, "Physics", Physics), redirect_stdout(io.StringIO()):
        return d2.main(list(map(str, args)))


class TestD2(unittest.TestCase):
    def test_tokens_and_chunks(self):
        pipe = Pipeline()
        audio, words, hz = d2.synthesize(pipe, "Don't stop!\nDon't stop!", "af_heart")
        self.assertIsNone(pipe.hook)
        self.assertEqual((len(audio), len(hz)), (28800, 96))
        phrases = frontend()["phrases"]
        np.testing.assert_allclose(d2.align_words(phrases * 2, words),
                                   [[.1, .3], [.375, .55], [.7, .9], [.975, 1.15]])
        for bad in [words[:2], words[:4], [("dont", .1, .4), ("stop", .3, .5)],
                    [("dont", .1, .3), ("go", .4, .5)], words[:2] + [("st", .375, .4), ("op", .4, .55)]]:
            with self.assertRaises(ValueError):
                d2.align_words(phrases, bad)

    def test_incomplete_predictions(self):
        result, = Pipeline()("Don't stop!", "af_heart")
        result.F0_pred = np.ones(48) * 130
        def pipeline(text, voice):
            return [result]

        result.tokens[0].end_ts = None
        with self.assertRaisesRegex(ValueError, "word span"):
            d2.synthesize(pipeline, "Don't stop!", "af_heart")
        result.pred_dur[0] += 1
        with self.assertRaisesRegex(ValueError, "clocks"):
            d2.synthesize(pipeline, "Don't stop!", "af_heart")

    def test_gaps_and_duration_floor(self):
        front = frontend()
        spans = np.array([[.1, .3], [.32, .342]])
        phr, durs, ends = d2.schedule(front, spans)
        self.assertEqual([p["words"] for p in phr], [["don't"], ["stop"]])
        self.assertAlmostEqual(phr[0]["pause"], .02)
        self.assertEqual(phr[-1]["pause"], 0)
        np.testing.assert_allclose(np.cumsum(durs)[ends], [.2, .222])
        self.assertGreater(min(durs), .005)
        self.assertAlmostEqual(durs[1] / durs[0], 1.5)
        spans[1] = [.31, .329]
        with self.assertRaisesRegex(ValueError, "too short"):
            d2.schedule(front, spans)

    def test_pitch(self):
        x = np.array([100, 0, 0, 0, 180, 0, 0, 500.])
        t, f = np.array(d2.pitch_track(x)).T
        np.testing.assert_allclose(t, np.arange(10) / 100)
        np.testing.assert_allclose(f[:6], np.linspace(100, 180, 6))
        self.assertTrue(np.all((f >= 50) & (f <= 450)))
        self.assertEqual(f[-1], 450)
        for bad in (np.zeros(8), [100, np.nan]):
            with self.assertRaises(ValueError):
                d2.pitch_track(bad)

    def test_tail_only(self):
        wav = np.ones(48000)
        for delta in (-480, 0, 480):
            locked = d2.lock_wave(wav, len(wav) + delta, .98)
            self.assertEqual(len(locked), len(wav) + delta)
            np.testing.assert_array_equal(locked[:47040], wav[:47040])
        for delta in (-961, 961, 481, -720):
            with self.assertRaises(ValueError):
                d2.lock_wave(wav, len(wav) + delta, .9)
        with self.assertRaises(ValueError):
            d2.lock_wave(wav, len(wav) - 480, .999)
        d2.wire.validate_lengths(48000, 101, 200)
        with self.assertRaises(ValueError):
            d2.wire.validate_lengths(47999, 101, 200)

    def test_slices_and_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            selection = root / "selection.json"
            selection.write_text(json.dumps(dict(rows=[
                dict(id=sex, body=sex, text="Don't stop!", cache="cache_v3", ordinary_samples=123)
                for sex in ("male", "female")])))
            for part in ("1:2", "0:1"):
                self.assertEqual(run_cli("--out-dir", root, "--selection-file", selection, "--slice", part), 0)
            if importlib.util.find_spec("torch"):
                import torch
                out = root / "bundle.pt"
                self.assertEqual(d2.main(["--out-dir", td, "--pack-out", str(out)]), 0)
                bundle = torch.load(out, map_location="cpu", weights_only=True, mmap=True)
            else:
                bundle = d2.bundle_arrays(root, root.glob("manifest*.json"))
            self.assertEqual(bundle["ids"], ["male", "female"])
            self.assertEqual(bundle["texts"], ["Don't stop!"] * 2)
            self.assertEqual(bundle["caches"], ["cache_v3"] * 2)
            self.assertEqual(bundle["is_female"], [False, True])
            self.assertEqual(bundle["ordinary_samples"], [28800] * 2)
            self.assertEqual(bundle["target_sr"], [24000] * 2)
            for i in range(2):
                wav, bp, plan = (np.asarray(bundle[k][i]) for k in ("wav", "base_phys", "plan"))
                self.assertEqual((wav.dtype, bp.dtype, plan.dtype), (np.int16, np.float16, np.float16))
                self.assertEqual((wav.shape, bp.shape, plan.shape[1]), ((28800,), (120, 218), 30))
                self.assertIn(len(plan), (60, 61))
                np.testing.assert_array_equal(plan[:, 17], np.float16(.01))
                np.testing.assert_allclose(bundle["plan_word_timings"][i], [[.1, .3], [.375, .55]])
            all_frames = np.concatenate(bundle["plan"]).astype(np.float64)
            np.testing.assert_allclose(bundle["meta"]["feat_mean"], all_frames.mean(0))
            np.testing.assert_allclose(bundle["meta"]["feat_std"], all_frames.std(0))
            if importlib.util.find_spec("torch"):
                canonical = dict(feat_mean=torch.arange(30) / 1000., feat_std=torch.ones(30))
                torch.save(dict(meta=canonical), root / "d1.pt")
                dest = root / "shared.pt"
                self.assertEqual(d2.main(["--out-dir", td, "--pack-out", str(dest),
                                          "--canonical-meta", str(root / "d1.pt")]), 0)
                shared = torch.load(dest, map_location="cpu", weights_only=True)
                torch.testing.assert_close(shared["meta"], canonical, rtol=0, atol=0)
                torch.testing.assert_close(shared["d2_plan_stats"], bundle["meta"], rtol=0, atol=0)

    def test_bare_plan_mismatch(self):
        job = dict(plan_id="registered", stem="d2", profile={}, v2={})
        physical = dict(stem="d2", dt=.01, n_frames=10, end=.1, feat_dim=31,
                        is_female=False, base_f0=84.5, features=np.zeros((10, 31)))
        for field, value in (("dt", .02), ("n_frames", 11), ("end", .11), ("is_female", True),
                             ("base_f0", 168.), ("F0", 0), ("sex", 30)):
            other = dict(physical, features=physical["features"].copy())
            if field in ("F0", "sex"):
                other["features"][-1, value] = 1.
            else:
                other[field] = value
            daemon = NS(_call=lambda _: dict(ok=True, items=[other]))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                d2._bare_plan(daemon, job, physical)

    def test_smoke_and_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [{"text": "Don't stop!"} for _ in range(5)]
            for path, split in ((d2.PANEL, "held16"), (d2.PHYS / "panel_v2.json", "held64"),
                                (d2.PHYS / "diff_fdtd/paired_modern_32.json", "paired_modern_32")):
                rows.append({"text": json.loads(path.read_text())[split][0]["text"].upper() + "!"})
            path = root / "text.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            with redirect_stderr(io.StringIO()) as log:
                self.assertEqual(run_cli("--selection-file", path, "--out-dir", root, "--smoke-only"), 0)
            self.assertEqual(log.getvalue().count("blocked evaluation transcript"), 3)
            report = json.loads((root / "manifest.json").read_text())
            self.assertEqual(report["stats"]["word_alignment_rate"], 1)
            self.assertEqual(report["stats"]["breakdown"], {"kokoro:male": 5, "kokoro:female": 5})
            for r in report["rows"]:
                self.assertTrue(r["finite"] and r["length_parity"])
                self.assertEqual(r["drift_ms"], 0.)
                self.assertGreater(r["rms"], 0.)
                self.assertGreater(r["voiced_f0_corr"], .99)

    def test_adaptive_unsplit_and_long_gap_reject(self):
        class OnsetDaemon(Daemon):
            onset = 0.09

            def _call(self, payload):
                if payload["cmd"] == "cached_plan_info":
                    item = self.item
                    t, segs = item["t0"], []
                    durs = iter(item["seg_durs"])
                    for i, ph in enumerate(item["phrases"]):
                        if i > 0:
                            t += self.onset
                        for seg in ph["segments"]:
                            d = next(durs)
                            segs.append(dict(ipa=seg["ipa"], kind="phone", t0=t, t1=t + d))
                            t += d
                        if ph["pause"]:
                            segs.append(dict(ipa="_", kind="pause", t0=t, t1=t + ph["pause"]))
                            t += ph["pause"]
                    self.end = t
                    return dict(ok=True, items=[dict(end=t, segments=segs)])
                if payload["cmd"] == "plan_features":
                    res = super()._call(payload)
                    res["items"][0]["end"] = self.end
                    return res
                return super()._call(payload)

        front = frontend()
        front["flat"][1]["isDiph"] = False
        cfg = json.loads(d2.CONFIG.read_text())
        row = dict(text="Don't stop!", body="male")
        track = d2.pitch_track([120., 120.])
        spans_short = np.array([[0.10, 0.30], [0.375, 0.55]])
        job, feat, tail = d2.resolve_plan(OnsetDaemon(), cfg, row, front, spans_short, track, 0.60)
        self.assertAlmostEqual(feat["end"], 0.55, places=6)
        self.assertAlmostEqual(tail, 0.05, places=6)

        class HugeOnsetDaemon(OnsetDaemon):
            onset = 0.15

        spans_long = np.array([[0.10, 0.30], [0.40, 0.55]])
        with self.assertRaisesRegex(ValueError, "gap shorter than Rust onset"):
            d2.resolve_plan(HugeOnsetDaemon(), cfg, row, front, spans_long, track, 0.60)

    def test_schedule_flattens_presplit_phrases(self):
        base = frontend()
        segs = base["phrases"][0]["segments"]
        presplit = dict(
            phrases=[
                dict(words=["don't"], segments=segs[:4], intonation="continuation", pause=.25),
                dict(words=["stop"], segments=segs[4:], intonation="statement", pause=0.),
            ],
            flat=base["flat"],
        )
        # With 0 ms Kokoro gap across the pre-split comma boundary, schedule() must merge into 1 phrase.
        phrases, durs, ends = d2.schedule(presplit, np.array([[0.10, 0.30], [0.30, 0.55]]))
        self.assertEqual(len(phrases), 1)
        self.assertEqual(phrases[0]["words"], ["don't", "stop"])
        self.assertEqual(phrases[0]["intonation"], "statement")
        self.assertEqual(phrases[0]["pause"], 0.0)
        self.assertEqual(len(durs), len(segs))
        np.testing.assert_array_equal(ends, [3, 7])

    def test_teacher_eval(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run_cli("--out-dir", td, "--eval-dev16-teacher"), 0)
            root = Path(td)
            rows = json.loads((root / "teacher_meta.json").read_text())["rows"]
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in json.loads(d2.PANEL.read_text())["dev16"]])
            for r in rows:
                info = sf.info(root / "wavs" / (r["id"] + ".wav"))
                self.assertEqual((info.samplerate, info.subtype), (48000, "PCM_16"))
                self.assertEqual(r["voice"], "af_heart" if r["body"] == "female" else "am_michael")


if __name__ == "__main__":
    unittest.main()
