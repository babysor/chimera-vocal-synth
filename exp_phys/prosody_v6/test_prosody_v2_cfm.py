"""Offline CPU contracts. All disposable Stage 5 inputs and outputs live under prosody_v6."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import dataset_prosody_v2 as data
    from . import model_prosody_v2_cfm as brain
    from . import render_prosody_v2_ab as render
    from . import text_encoder_v2 as text
    from . import train_prosody_v2_cfm as train
else:
    import dataset_prosody_v2 as data
    import model_prosody_v2_cfm as brain
    import render_prosody_v2_ab as render
    import text_encoder_v2 as text
    import train_prosody_v2_cfm as train

HERE = Path(__file__).resolve().parent
STUB = text.StubTextEncoder()


def setUpModule():
    torch.set_num_threads(1)


def fixture(i=0, enabled=True):
    row, shard, front = data.base.synthetic_example(i)
    features = STUB.encode(row["text"], text.lexical_words(front)) if enabled else None
    return data.extract_record(row, shard, front, f_ref=100.+i*80, spread_st=5.,
                               word_features=features)


def planner(**kwargs):
    return brain.ProsodyBrainV2(width=32, encoder_layers=1, duration_layers=2, contour_layers=2,
                               **kwargs)


def make_catalog(root):
    """Tiny native cache_v3, mixed gate-relaxed v5 and 44.1 kHz A2, with disjoint enrollments."""
    fronts, roots = {}, []
    for name, corpora in (("cache_v3", ["vctk"]),
                          ("cache_v5_clean", ["libritts_r_clean", "expresso"]),
                          ("cache_a2_hifitts", ["hifitts"])):
        folder = root / name
        folder.mkdir()
        roots.append(folder)
        meta = dict(version=5 if name == "cache_v5_clean" else 3, fs=48000, hop=480,
                    gate_passed=name != "cache_v5_clean", config=dict(no_cavity=True, disable_cavity=True),
                    reference_stats={}, queries={}, index={}, references={})
        for split in ("train", "val"):
            rows, queries, refs = [], [], {}
            for corpus in corpora:
                start = len(rows)
                for i in range(4):
                    row, shard, front = data.base.synthetic_example(i)
                    uid = f"{corpus}_{split}_{i}"
                    if corpus == "expresso":
                        uid = f"ex03_{'sad' if i == 0 else 'happy'}_{split}_{i}"
                    transcript = row["text"] + f" {split} {i}!"
                    row.update(id=uid, text=transcript, split=split, speaker=corpus,
                               shard=uid+".pt", dataset=corpus)
                    if name == "cache_v3":
                        del row["dataset"]  # Older VCTK manifest rows have neither dataset nor source_sr.
                    shard["ids"] = [uid]
                    front["text"] = transcript
                    fronts[uid] = front
                    if split == "train" or i == 0:
                        torch.save(shard, folder / row["shard"])
                        queries.append(len(rows))
                        refs[len(rows)] = [start+j for j in range(4) if j != i]
                    rows.append(row)
            meta["index"][split], meta["references"][split] = rows, refs
            meta["queries"][split] = queries
            stats = torch.zeros(len(rows), 162)
            stats[:, 160] = 7. + torch.arange(len(rows))*.05
            stats[:, 161] = 1
            meta["reference_stats"][split] = stats
        torch.save(meta, folder / "meta.pt")
    rows, audit = data.load_catalog(roots, allow_relaxed=True)
    for split in rows.values():
        for row in split:
            row["frontend"] = fronts[row["id"]]
    return dict(rows=rows, audit=audit), roots


class TextTests(unittest.TestCase):
    def test_ordered_spans_and_mean_fallback(self):
        s = "Well-KNOWN, 1,200! 42? Don’t go... go."
        words = ["well", "known", "1200", "forty", "two", "dont", "go", "GO"]
        spans = text.word_spans(s, words)
        self.assertEqual([s[a:b] if a is not None else None for a, b in
                          [span or (None, None) for span in spans]],
                         ["Well", "KNOWN", "1,200", None, None, "Don’t", "go", "go"])
        self.assertEqual(text.word_spans("ice-cream? 42.", ["icecream", "42"]), [(0, 9), (11, 13)])
        self.assertEqual(text.word_spans("42 cats, two dogs", ["forty", "two", "cats", "two", "dogs"]),
                         [None, None, (3, 7), (9, 12), (13, 17)])
        vec = STUB.encode(s, words)
        self.assertEqual(tuple(vec.shape), (8, 768))
        self.assertEqual(vec.dtype, torch.float32)
        torch.testing.assert_close(vec[3], STUB.encode(s, ["absent"])[0])
        torch.testing.assert_close(vec[3], vec[4])
        self.assertFalse(torch.equal(vec[-1], vec[-2]))
        owners = torch.tensor([0, 0, 1, 3, 6, 7])
        torch.testing.assert_close(text.align_to_phones(vec, owners), vec[owners])
        with self.assertRaises(ValueError):
            text.align_to_phones(vec, torch.tensor([-1, 7]))

    def test_raw_bpe_offsets_frozen_and_batched(self):
        tokenizer = Mock(is_fast=True, model_max_length=512)
        tokenizer.return_value = dict(
            input_ids=torch.tensor([[0, 1, 3, 8, 0], [0, 4, 6, 0, 0]]),
            offset_mapping=torch.tensor([[[0, 0], [0, 2], [2, 5], [5, 6], [0, 0]],
                                         [[0, 0], [0, 1], [2, 3], [0, 0], [0, 0]]]))
        class Bert(torch.nn.Module):
            config = SimpleNamespace(hidden_size=768)
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(768))

            def forward(self, input_ids):
                return SimpleNamespace(last_hidden_state=input_ids[..., None] * self.scale)
        model = Bert()
        transformers = SimpleNamespace(AutoModel=Mock(), AutoTokenizer=Mock())
        transformers.AutoModel.from_pretrained.return_value = model
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        with patch.dict(sys.modules, transformers=transformers):
            encoder = text.FrozenTextEncoder(local_files_only=True)
            raw = ["Hello!", "A 2"]
            a, b = encoder.encode_batch(raw, [["hello", "missing"], ["a", "two"]])
        self.assertFalse(model.training or model.scale.requires_grad or a.requires_grad)
        transformers.AutoModel.from_pretrained.assert_called_once_with("distilroberta-base",
                                                                         local_files_only=True)
        self.assertEqual(tokenizer.call_args.args[0], raw)
        self.assertIs(tokenizer.call_args.kwargs["truncation"], False)
        torch.testing.assert_close(a[:, 0], torch.tensor([2., 4.]))
        torch.testing.assert_close(b[:, 0], torch.tensor([4., 5.]))

    def test_bundle_and_raw_json(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="text_v2_") as tmp:
            root = Path(tmp)
            rows = [dict(id="a", text="One?", words=["one"]), dict(id="b", text="GO!", words=["go"])]
            src = root / "rows_v2.json"
            src.write_text(json.dumps(rows))
            with patch.object(text, "FrozenTextEncoder", return_value=STUB), redirect_stdout(io.StringIO()):
                text.main(["--json", str(src), "--extract-cache", tmp, "--batch-size", "2"])
            cache = text.TextCache(root / "text_v2.pt")
            torch.testing.assert_close(cache["a"], STUB.encode("One?", ["one"]))
            with self.assertRaises(FileExistsError):
                text.atomic_save(dict(), root / "text_v2.pt")
            self.assertEqual(len(list(root.iterdir())), 2)

    def test_reuse_lexical_and_only_fetch_new_corpus(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="lexical_v2_") as tmp:
            root = Path(tmp)
            known, _, old = data.base.synthetic_example(0)
            added, _, new = data.base.synthetic_example(1)
            known.update(root="cache_a2_hifitts", shard="known.pt")
            added.update(root="cache_v3", shard="added.pt")
            (root/known["root"]).mkdir()
            path = root/known["root"]/"known.pt.json"
            path.write_text(json.dumps({known["id"]: old}))
            daemon = object()
            with patch.object(data.base, "fetch_frontends", return_value={added["id"]: new}) as fetch:
                doc = dict(rows={"train": [known, added]})
                text.extract_cache(doc, STUB, root, batch_size=1, frontends=root, daemon=daemon)
                fetch.assert_called_once_with(daemon, [added])
            bundle = text.TextCache(root)
            self.assertEqual(bundle.frontend(known["id"]), old)
            self.assertEqual(bundle.frontend(added["id"]), new)


class DataTests(unittest.TestCase):
    def test_styles_and_balancing(self):
        self.assertEqual(data.STYLE_VOCAB, ("neutral", "default", "happy", "sad", "angry",
            "confused", "enunciated", "emphasis", "laughing", "whisper", "essentials",
            "audiobook_clean", "studio_read", "other"))
        for uid, expected in (("ex03_sad_00258", "sad"), ("ex03_enunciated_00148", "enunciated"),
                              ("ex01_emphasis_3", "emphasis"), ("ex04_unlisted_42", "other")):
            self.assertEqual(data.parse_style(uid), expected)
            self.assertEqual(data.corpus_name(dict(id=uid, root="cache_v5_clean")), "expresso")
        self.assertEqual(data.parse_style("foo", "cache_v5_clean"), "audiobook_clean")
        self.assertEqual(data.parse_style("a", "cache_v3"), "studio_read")
        self.assertEqual(data.parse_style("b", "cache_a2_hifitts"), "studio_read")
        rows = [dict(id=f"ex01_happy_{i}", dataset="expresso") for i in range(3365)]
        rows += [dict(id=f"neutral_{i}", root="cache_v3") for i in range(100)]
        weights = data.balanced_weights(rows)
        self.assertAlmostEqual(float(weights[:3365].sum()), .18)
        self.assertAlmostEqual(float(weights.sum()), 1.)
        with self.assertRaises(ValueError):
            data.balanced_weights(rows, {"invalid": 1})

    def test_anchor_and_sparse_voicing(self):
        for hz in (84.5, 168., 234.):
            st = torch.tensor([-4., -1., 1., 4.])
            frames = dict(f0=torch.cat([hz * torch.exp2(st/12), torch.zeros(1)]),
                          voiced=torch.tensor([True]*4 + [False]))
            anchor = data.center_pitch(frames, torch.tensor(123.))
            self.assertAlmostEqual(anchor, hz, delta=.0001)
            torch.testing.assert_close(frames["semitone"][:4], st, atol=1e-5, rtol=0)
            self.assertAlmostEqual(frames["semitone"].mean().item(), 0., delta=1e-5)
            frames["voiced"][1:] = False
            self.assertEqual(data.center_pitch(frames, 101.), 101.)
            self.assertEqual(frames["semitone"][1:].count_nonzero(), 0)
        r = fixture()
        self.assertEqual(float(r["inputs"]["f_ref"]), 100.)
        self.assertNotIn("f0_voiced_median", r["inputs"])
        y = r["frames"]
        self.assertAlmostEqual(float(y["semitone"][y["voiced"]].quantile(.5)), 0., delta=1e-5)

    def test_lexical_alignment_and_collation(self):
        r, s = fixture(), fixture(1, False)
        b = data.collate_prosody([r, s])
        x = b["inputs"]
        self.assertEqual(x["tokens"].shape, (2, 6, 10))
        self.assertEqual(x["text"].shape, (2, 6, 768))
        self.assertEqual(x["style_id"].dtype, torch.long)
        self.assertEqual(x["has_text"].tolist(), [True, False])
        self.assertEqual(x["text"][1].count_nonzero(), 0)
        self.assertEqual(x["profile"].shape, (2, 3))
        self.assertEqual(b["targets"]["timing"].shape, (2, 14))
        row, _, front = data.base.synthetic_example()
        features = STUB.encode(row["text"], text.lexical_words(front))
        torch.testing.assert_close(x["text"][0], features[x["word"][0]])
        self.assertEqual(b["corpus_name"], ["cache_a2_hifitts", "libritts_r_clean"])

    def test_four_corpora_gates_and_mmap(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="data_v2_") as tmp:
            doc, roots = make_catalog(Path(tmp))
            with self.assertRaisesRegex(ValueError, "allow-relaxed"):
                data.load_catalog(roots)
            self.assertEqual(text.extract_cache(doc, STUB, tmp, batch_size=3, source="stub"), 20)
            ds = data.Stage5ProsodyDataset(doc["rows"]["train"], text_cache=tmp)
            self.assertEqual(len(ds), 16)
            tags = {}
            for item in ds:
                m = item["metadata"]
                tags[m["corpus_name"]] = m["source_sr"]
                self.assertEqual(item["inputs"]["style_id"], data.STYLE_IDS[m["style"]])
                self.assertTrue(item["inputs"]["has_text"])
            self.assertEqual(tags, {"cache_v3": 48000, "cache_a2_hifitts": 44100,
                                    "libritts_r_clean": 24000, "expresso": 48000})


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        self.model = planner(p_drop_text=0., p_uncond=0.)
        b = data.collate_prosody([fixture(0), fixture(1)])
        self.x, self.y = b["inputs"], b["targets"]

    def test_path_mask_and_midpoint(self):
        x0, x1 = torch.randn(3, 4, 2), torch.randn(3, 4, 2)
        t = torch.tensor([0., .4, 1.])[:, None, None]
        mask = torch.rand_like(x0) > .3
        xt, u = brain.ot_path(x0, x1, t, mask)
        torch.testing.assert_close(u, (x1-(1-1.e-4)*x0)*mask)
        torch.testing.assert_close(xt, x0*mask + t*u)
        flow = self.model.stage_a
        calls = []
        def velocity(x, time, cond, valid):
            calls.append(float(time))
            return torch.full_like(x, float(time))
        with patch.object(flow, "forward", side_effect=velocity):
            z = flow.sample(torch.ones(3, 4, 32), mask.any(-1), mask, generator=None, temp=0.,
                            ode_steps=12, guidance_scale=1.)
        self.assertEqual(len(calls), 24)
        torch.testing.assert_close(torch.tensor(calls), torch.arange(24)/24.)
        torch.testing.assert_close(z, .5*mask)

    def test_forward_backward_heads_and_masks(self):
        model, x, y = self.model, self.x, self.y
        out = model(x, y)
        self.assertTrue(torch.equal(out["clock"]["intervals"], y["timing"]))
        self.assertEqual(out["pause_logit"].shape, x["mask"].shape)
        self.assertEqual(out["voicing_logit"].shape, y["voiced"].shape)
        self.assertGreater(out["terms"]["smooth"], 0)
        self.assertTrue(torch.isfinite(out["loss"]))
        for name, shape in (("stage_a", x["mask"].shape), ("stage_b", y["voiced"].shape)):
            flow = out[name]
            for k in ("v_pred", "u_t", "x1_hat"):
                self.assertEqual(flow[k].shape, (*shape, 2))
                self.assertEqual(flow[k].dtype, torch.float32)
                self.assertEqual(flow[k][~flow["support"]].count_nonzero(), 0)
        a = out["stage_a"]["support"]
        self.assertTrue(torch.equal(a[..., 0], x["mask"]))
        self.assertTrue(torch.equal(a[..., 1], x["boundary"] & y["pause_occurs"]))
        self.assertTrue(torch.equal(out["stage_b"]["support"][..., 0], y["voiced"]))
        out["loss"].backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for head in (model.encoder.text_proj[1], model.encoder.text_proj[3], model.encoder.style_emb,
                     model.stage_a.pause_head, model.stage_b.voicing_head, model.stage_b.frames):
            self.assertGreater(head.weight.grad.norm(), 0)
        for stage in (model.stage_a, model.stage_b):
            norms = stage.out[-1].weight.grad.norm(dim=1)
            self.assertTrue((norms > 0).all(), norms)
            self.assertGreater(stage.blocks[0].mod.weight.grad.norm(), 0)

    def test_predicted_mix_and_empty_support(self):
        out = self.model(self.x, self.y, predicted_mix=1.)
        self.assertFalse(torch.equal(out["clock"]["intervals"], self.y["timing"]))
        self.assertEqual(out["frame_mask"].shape, self.y["pitch_valid"].shape)
        out["loss"].backward()
        self.assertTrue(self.model.stage_b.frames.weight.grad.isfinite().all())
        sparse = dict(self.y)
        for key in ("pause_occurs", "voiced", "energy_mask"):
            sparse[key] = torch.zeros_like(sparse[key])
        out = self.model(self.x, sparse)
        self.assertTrue(torch.isfinite(out["loss"]))
        for k in ("f0", "energy", "pause", "smooth"):
            self.assertEqual(out["terms"][k].item(), 0.)
        with self.assertRaises(ValueError):
            self.model(self.x, self.y, predicted_mix=1.1)

    def test_classifier_free_dropout_and_missing_text(self):
        net = planner(p_drop_text=1., p_uncond=1.)
        x = self.x
        h, style = net.encoder(x)
        empty = dict(x, text=torch.zeros_like(x["text"]), style_id=torch.zeros_like(x["style_id"]))
        torch.testing.assert_close(net.encoder(empty)[0], h)
        torch.testing.assert_close(style[:, 0], net.encoder.style_emb.weight[data.NULL_STYLE].expand(2, -1))
        net.eval()
        missing = dict(x, has_text=torch.zeros_like(x["has_text"]))
        torch.testing.assert_close(net.encoder(missing)[0],
                                   net.encoder(dict(missing, text=x["text"]*3))[0])
        h, _ = net.encoder(x)
        self.assertFalse(torch.allclose(h, net.encoder(missing)[0]))

    def test_sampling_seed_variance_and_base(self):
        model, x = self.model, self.x
        p = model.predict(x, seed=9)
        q = model.predict(x, generator=torch.Generator().manual_seed(9))
        other = model.predict(x, seed=10)
        self.assertTrue(model.training)
        for k in ("duration", "pause", "pause_logit", "f0_hz", "semitone", "voicing_logit", "pressure"):
            mask = x["mask"] if k in ("duration", "pause", "pause_logit") else p["clock"]["frame_mask"]
            self.assertEqual(p[k].shape, mask.shape)
            self.assertTrue(torch.equal(p[k], q[k]), k)
            self.assertTrue(torch.isfinite(p[k]).all())
            self.assertEqual(p[k][~mask].count_nonzero(), 0)
        self.assertGreater(float((p["duration"]-other["duration"]).abs().max()), .001)
        self.assertTrue((p["duration"][x["mask"]] >= brain.MIN_DURATION).all())
        self.assertEqual(p["pause"][~x["boundary"]].count_nonzero(), 0)
        self.assertEqual(p["pressure"][~p["clock"]["speech"]].count_nonzero(), 0)
        self.assertTrue(torch.equal(p["clock"]["intervals"], brain.length_regulator(
            p["duration"], p["pause"], x["mask"], t0=.05, tail=.30)["intervals"]))
        expected = torch.tensor([84.5, 168.])[:, None]*torch.exp2(p["semitone"]/12)
        torch.testing.assert_close(p["f0_hz"], expected*p["clock"]["frame_mask"])

    def test_guidance_both_stages_and_teacher_clock(self):
        model, x, timing = self.model, self.x, self.y["timing"]
        p = model.predict_timing(x, seed=41, guidance_scale=1.)
        q = model.predict_timing(x, seed=41, guidance_scale=2.)
        self.assertGreater(float((p["duration"] - q["duration"]).abs().max()), .001)
        def predict(**kw):
            return model.predict_on_timing(x, timing, **kw)
        ref = predict(seed=4)
        guided = predict(seed=4, guidance_scale=2.)
        self.assertTrue(torch.equal(ref["clock"]["intervals"], timing))
        self.assertTrue(torch.equal(ref["clock"]["owner"], self.y["frame_owner"]))
        self.assertGreater((guided["semitone"] - ref["semitone"]).abs().mean(), .01)
        self.assertGreater((predict(seed=5)["semitone"] - ref["semitone"]).abs().mean(), .1)
        custom = predict(seed=4, anchor_hz=135.)
        torch.testing.assert_close(custom["f0_hz"], 135*torch.exp2(ref["semitone"]/12) *
                                   ref["clock"]["frame_mask"])
        a, b = predict(seed=2, temp=0.), predict(seed=7, temp=0.)
        torch.testing.assert_close(a["semitone"], b["semitone"])
        with self.assertRaises(ValueError):
            model.predict_on_timing(x, timing.float())
        with self.assertRaises(ValueError):
            predict(seed=4, generator=torch.Generator())
        with self.assertRaises(ValueError):
            predict(ode_steps=0)

    def test_pause_gate_and_physical_floor(self):
        stage = self.model.stage_a
        with torch.no_grad():
            stage.pause_head.weight.zero_()
            stage.pause_head.bias.fill_(-2.)
            stage.out[-1].weight.zero_()
            stage.out[-1].bias.copy_(torch.tensor([-20., 0.]))
        p = self.model.predict_timing(self.x, seed=1, temp=0.)
        self.assertEqual(p["pause"].count_nonzero(), 0)
        d = p["duration"][self.x["mask"]]
        torch.testing.assert_close(d, torch.full_like(d, .005001))
        with torch.no_grad():
            stage.pause_head.bias.fill_(2.)
        p = self.model.predict_timing(self.x, seed=2, temp=0.)
        self.assertTrue(torch.equal(p["pause"] > 0, self.x["boundary"]))


class MockDaemon:
    """Return separate pre- and post-CHCF clocks, with two children for each isDiph."""
    def __init__(self, segments):
        self.segments = segments
        self.end = segments[-1]["t1"]
        self.calls = []
        self.plans = {}

    def _call(self, payload):
        self.calls.append(json.loads(json.dumps(payload, allow_nan=False)))
        if payload["cmd"] == "plan":
            item, = payload["plans"]
            self.plans[item["id"]] = item
            return dict(ok=True, n=1)
        if payload["cmd"] == "cached_plan_info":
            scaled = [dict(s, t0=s["t0"]*2, t1=s["t1"]*2) for s in self.segments]
            return dict(ok=True, items=[dict(segments=scaled, end=self.end*2)])
        if payload["cmd"] == "plan_features":
            job, = payload["jobs"]
            body = self.plans[job["plan_id"]]["body"]
            features = [[0.]*30 + [float(body == "female")]]*80
            return dict(ok=True, items=[dict(end=self.end, features=features, n_frames=80,
                                            is_female=body == "female")])
        raise AssertionError(payload["cmd"])


class RendererTests(unittest.TestCase):
    def test_no_override_exact_rust_parent_clock_and_floor(self):
        for i, anchor in enumerate((84.5, 168.)):
            row, shard, front = data.base.synthetic_example(i)
            daemon = MockDaemon(shard["timelines"][0]["segments"])
            r = fixture(i)
            inp = data.collate_inputs([r["inputs"]])
            cfg = {"profile_"+row["body"]: {}, "v2_"+row["body"]: {}}
            model = planner()
            with torch.no_grad():
                for stage in (model.stage_a, model.stage_b):
                    stage.out[-1].weight.zero_()
                    stage.out[-1].bias.zero_()
                model.stage_a.out[-1].bias[0] = -10.
                model.stage_a.pause_head.weight.zero_()
                model.stage_a.pause_head.bias.fill_(3.)
                if i == 0:  # A high male pitch track must not change sex on the wire.
                    model.stage_b.out[-1].bias[0] = 3.
            with patch.object(model, "predict_on_timing", wraps=model.predict_on_timing) as predict:
                job, feat, diag = render.plan_one(daemon, model, row, front, inp, cfg, temp=0.,
                                                   f0_only=bool(i), dur_floor_ratio=.80 if i == 0 else 0.)
            self.assertEqual(diag["align_kind"], "phone_teacher")
            self.assertEqual(diag["pass2_clock_delta_ms"], 0)
            self.assertEqual(job["f0_hz"], anchor)
            self.assertEqual(feat["is_female"], bool(i))
            for request in daemon.calls:
                self.assertNotIn('"override"', json.dumps(request))
                self.assertNotIn('"post_override"', json.dumps(request))
                if request["cmd"] == "plan_features":
                    self.assertIs(request["disable_cavity"], True)
            for item in daemon.plans.values():
                self.assertEqual(item["f0_hz"], anchor)
                self.assertNotIn("override", item)
            expected = r["timing"].clone()
            expected[-1] = 14400
            self.assertTrue(torch.equal(predict.call_args.args[1][0], expected))
            self.assertEqual(float(predict.call_args.kwargs["anchor_hz"]), anchor)
            final = daemon.plans[job["plan_id"]]
            track = final["f0_track"]
            self.assertEqual(len(track), (expected.sum().item()+479)//480)
            self.assertEqual([t for t, _ in track], [i/100 for i in range(len(track))])
            self.assertAlmostEqual(track[0][1], 169. if i == 0 else anchor, delta=1e-4)
            if i:
                self.assertNotIn("seg_durs", final)
                self.assertEqual(final["phrases"], front["phrases"])
            else:
                self.assertEqual(diag["n_pauses"], 2)
                torch.testing.assert_close(torch.tensor(final["seg_durs"]), .8*r["phones"]["duration"])
            with self.assertRaisesRegex(ValueError, "isDiph"):
                render._rust_parent_timing(daemon.segments[:-1], front["flat"], daemon.end, .30)

    def test_dev16_cpu_motor_and_render_request(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="motor_v2_") as tmp:
            root = Path(tmp)
            motor = render.rust.p2.P2MotorNetV3(ch=32)
            path = root/"motor_v2.pt"
            torch.save(dict(arch="p2_v3_phys_lp", state_dict=motor.state_dict(), ch=32,
                            best_alpha_m=.7, best_alpha_f=.9), path)
            net, gains = render._load_motor(path)
            self.assertFalse(net.training)
            self.assertEqual(gains, dict(alpha_m=.7, alpha_f=.9))
            self.assertTrue(all(p.device.type == "cpu" for p in net.parameters()))

            class RenderDaemon(MockDaemon):
                def close(self):
                    pass

                def _call(self, payload):
                    if payload["cmd"] == "render":
                        self.request = payload
                        return dict(ok=True, n=len(payload["jobs"]))
                    return super()._call(payload)

            row, shard, front = data.base.synthetic_example()
            daemon = RenderDaemon(shard["timelines"][0]["segments"])
            rows = [dict(row, id=f"dev_{i}", split="dev16") for i in range(16)]
            panel = root/"panel_v2.json"
            panel.write_text(json.dumps(dict(dev16=rows)))
            model = planner()
            ck = root/"prosody_v2.pt"
            torch.save(dict(model_config=model.config, state_dict=model.state_dict(),
                            provenance=dict(audit=dict(body_profiles={"male": [125., 4.]}),
                                            args=dict(no_text=False))), ck)
            argv = ["--prosody-ckpt", str(ck), "--motor-ckpt", str(path), "--panel", str(panel),
                    "--bin", "mock", "--out-dir", str(root/"dev_v2"), "--ode-steps", "2",
                    "--style", "happy", "--guidance-scale", "1.5", "--temp", ".4"]
            with (patch.object(render.rust, "ChimeraDaemon", return_value=daemon) as create,
                  patch.object(data.base, "fetch_frontends", return_value={r["id"]: front for r in rows}),
                  patch.object(render, "FrozenTextEncoder", return_value=STUB),
                  patch.object(render.sf, "read", return_value=(render.np.zeros(4800), 48000)),
                  redirect_stdout(io.StringIO())):
                render.main(argv)
            self.assertTrue(create.call_args.kwargs["no_cavity"])
            self.assertTrue(daemon.request["disable_cavity"])
            self.assertNotIn("override", json.dumps(daemon.request))
            self.assertEqual(len(daemon.request["jobs"]), 16)
            for job in daemon.request["jobs"]:
                self.assertEqual(render.np.shape(job["motor_track_100hz"]), (80, 12))
                self.assertEqual(job["f0_hz"], 84.5)


def smoke_args(root):
    return ["--device", "cpu", "--text-cache", str(root), "--output", str(root/"run_v2"),
            "--workers", "0", "--width", "32", "--heads", "4", "--encoder-layers", "1",
            "--duration-layers", "1", "--contour-layers", "2", "--no-tensorboard",
            "--batch-size", "16", "--expresso-weight", ".1875", "--corpus-weights",
            "cache_v3=1,libritts_r_clean=1,cache_a2_hifitts=1", "--teacher-epochs", "1"]


class TrainerTests(unittest.TestCase):
    def test_global_sampling(self):
        rows = [dict(id=f"{k}_{i}", dataset=k, root=k, shard=i//4)
                for k in ("libritts_r_clean", "expresso") for i in range(64)]
        samplers = [train.BalancedBatches(rows, 8, r, 4, 42, None, .1875) for r in range(4)]
        self.assertEqual(list(samplers[0]), list(samplers[0]))
        for parts in zip(*samplers):
            ids = sum(parts, [])
            self.assertEqual(len(ids), 32)
            self.assertEqual(sum(rows[i]["dataset"] == "expresso" for i in ids), 6)
        self.assertEqual(len(set(sum([next(iter(s)) for s in samplers], []))), 32)

    def test_one_step_eval_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="trainer_v2_") as tmp:
            root = Path(tmp)
            doc, _ = make_catalog(root)
            text.extract_cache(doc, STUB, root, source="stub")
            args = smoke_args(root)
            with self.assertRaisesRegex(ValueError, "allow-relaxed"):
                train.main(args + ["--epochs", "1"])
            args.append("--allow-relaxed")
            with redirect_stdout(io.StringIO()), patch.dict(os.environ, {
                    "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor_v2")}):
                out = train.main(args+["--epochs", "1"])
                ck = torch.load(out, weights_only=True, map_location="cpu")
                self.assertEqual((ck["epoch"], ck["step"]), (1, 1))
                self.assertFalse((out.parent/"tensorboard_v2").exists())
                self.assertEqual(ck["metrics"]["all"]["utterances"], 4)
                self.assertEqual(ck["metrics"]["expresso/sad"]["utterances"], 1)
                self.assertEqual(ck["metrics"]["expresso/happy"]["utterances"], 0)
                self.assertEqual(ck["metrics"]["expresso/happy"]["f0_rmse_st"], None)
                expected = {"duration_mae_s", "duration_corr", "pause_f1", "pause_mae_s",
                            "vuv_f1", "f0_rmse_st", "f0_corr", "pred_f0_std_st", "target_f0_std_st",
                            "f0_std_ratio", "pred_f0_p10_p50_p90", "target_f0_p10_p50_p90",
                            "pred_f0_median_bias_st", "pause_rate_pred", "pause_rate_ref"}
                for group in ("all", "expresso/sad", "corpus/expresso", "corpus/cache_v3",
                              "corpus/cache_a2_hifitts", "corpus/libritts_r_clean"):
                    self.assertTrue(expected <= ck["metrics"][group].keys())
                self.assertEqual(len(ck["metrics"]["all"]["pred_f0_p10_p50_p90"]), 3)
                self.assertTrue(math.isfinite(ck["metrics"]["all"]["f0_std_ratio"]))
                resume = args + ["--resume", str(out), "--epochs", "2"]
                out2 = train.main(resume)
                self.assertEqual(torch.load(out2, weights_only=True, map_location="cpu")["step"], 2)
                self.assertEqual(set(root.joinpath("run_v2").iterdir()), {out, out2})
                with self.assertRaises(FileExistsError):
                    train.main(resume)

    def test_clean_gated_failure(self):
        with tempfile.TemporaryDirectory(dir=HERE, prefix="ddp_v2_") as tmp:
            root = Path(tmp)
            with (redirect_stdout(io.StringIO()),
                  patch.dict(os.environ, WORLD_SIZE="2", RANK="0", LOCAL_RANK="0"),
                  patch.object(train.dist, "init_process_group"),
                  patch.object(train.dist, "destroy_process_group") as destroy,
                  patch.object(train.dist, "barrier") as barrier,
                  patch.object(train, "DistributedDataParallel", side_effect=RuntimeError("early")),
                  patch.object(train, "_data", return_value=(None, None, SimpleNamespace(masses={}),
                                                              dict(styles={}, counts={})))):
                with self.assertRaisesRegex(RuntimeError, "early"):
                    train.main(smoke_args(root))
                destroy.assert_not_called()
                barrier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
