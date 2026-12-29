"""CPU contract tests for pre-phonation planning. No binary or existing cache required."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

if __package__:
    from . import daemon_prosody_adapter as wire
    from . import dataset_prosody as data
    from . import model_prosody_v1 as brain
    from . import train_prosody_v1 as train
else:
    import daemon_prosody_adapter as wire
    import dataset_prosody as data
    import model_prosody_v1 as brain
    import train_prosody_v1 as train

HERE = Path(__file__).resolve().parent


def setUpModule():
    torch.set_num_threads(1)


def _payload(**updates):
    row, _, frontend = data.synthetic_example()
    args = dict(utterance_id="original_7", text=row["text"], body="male", phrases=frontend["phrases"],
                seg_durs=[.08]*6, t0=.05, tail=.3, f0_track=[[0, 160], [.01, 190], [.02, 175]],
                breath_mul_spans=[[.1, .11, .5], [.11, .13, 1.52]])
    return wire.build_plan_payload(**dict(args, **updates))


class MockDaemon:
    def __init__(self):
        self.calls = []

    def _call(self, payload):
        self.calls.append(json.loads(json.dumps(payload, allow_nan=False)))
        if payload["cmd"] == "plan_features":
            job, = payload["jobs"]
            return dict(ok=True, items=[dict(stem=job["stem"], base_f0=job["f0_hz"],
                                            is_female=job["f0_hz"] > 145, n_frames=80, end=.5,
                                            dt=.01, feat_dim=31, features=[[0.]*31]*80)])
        return dict(ok=True, n=1)


class WireTests(unittest.TestCase):
    def test_metadata_anchors(self):
        for body, anchor in (("male", 84.5), ("female", 168.)):
            payload = _payload(body=body)
            item, = payload["plans"]
            self.assertEqual(payload["cmd"], "plan")
            self.assertEqual(set(item), set("id text body english_speech phrases seg_durs rate t0 tail "
                                             "f0_hz f0_track override".split()))
            self.assertEqual(item["f0_hz"], anchor)
            self.assertEqual(item["f0_hz"] > 145, body == "female")
            self.assertEqual([f for t, f in item["f0_track"]], [160, 190, 175])
            self.assertEqual(item["override"], {"breathMulSpans": [[.1, .11, .5], [.11, .13, 1.52]]})
            self.assertEqual(item["rate"], 1.)
            self.assertIs(item["english_speech"], True)
        self.assertEqual(wire.pitch_track([40, 160, 460]), [[0., 50.], [.01, 160.], [.02, 450.]])

    def test_invalid_schedules(self):
        for durations in ([.1]*8, [.1]*5, *([.1]*5+[d] for d in (.005, -.1, math.nan, math.inf, True))):
            with self.subTest(durations=durations), self.assertRaises(ValueError):
                _payload(seg_durs=durations)
        for track in ([], [[.01, 180], [0, 190]], [[0, 70], [0, 80]], [[0, 99], [.004, 90]],
                      [[0, 99], [.02, 91]], [[-.01, 80]], [[0, 0]], [[0, math.nan]], [[math.inf, 90]]):
            with self.subTest(track=track), self.assertRaises(ValueError):
                _payload(f0_track=track)
        for span in ([0, .008, 1], [0, .02, .499], [0, .1, 1.521], [-1, 0, 1],
                     [.1, .2, math.nan], [.1, math.inf, 1], [.2, .1, 1]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                _payload(breath_mul_spans=[span])
        phrases = _payload()["plans"][0]["phrases"]
        split = wire.schedule_phrases(phrases, [0, .12, 0, 0, 0, 0])
        self.assertEqual([p["pause"] for p in split], [.12, 0])
        self.assertEqual(split[0]["words"], ["pie"])
        self.assertEqual(split[1]["intonation"], "question")
        for i, gap in ((0, -.1), (0, math.nan), (1, .3)):
            bad = copy.deepcopy(split)
            bad[i]["pause"] = gap
            with self.assertRaises(ValueError):
                _payload(phrases=bad)

    def test_dual_registration(self):
        a, b = MockDaemon(), MockDaemon()
        adapter = wire.ProsodyAdapter(a, b)
        opts = dict(profile={"base": "male"}, v2={"v8ConsTiming": 1.0},
                    frontend_revision="en-1", model_revision="model-2")
        payload = _payload()
        plan = adapter.register(payload, **opts)
        self.assertEqual(plan, adapter.register(payload, **opts))
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(a.calls, b.calls)
        payload["plans"][0]["id"] = plan.plan_id
        self.assertEqual(a.calls[0], payload)
        feature = adapter.plan_features(plan)
        motor = adapter.trace_physics(plan, [[9., .123456]+[0.]*10]*80, HERE)
        self.assertEqual(motor[0][:2], [2.5, .1235])
        job1, job2 = (d.calls[1]["jobs"][0] for d in (a, b))
        self.assertEqual(job2, dict(job1, motor_track_100hz=motor))
        self.assertEqual(job1["stem"], "original_7")
        self.assertEqual(job1["plan_id"], plan.plan_id)
        self.assertEqual(feature["base_f0"], 84.5)
        self.assertNotIn("f0_track", job2)
        self.assertTrue(b.calls[1]["disable_cavity"] and b.calls[1]["float"])
        for changes in ({"model_revision": "other"}, {"frontend_revision": "new"}, {"v2": {}}):
            self.assertNotEqual(adapter.register(_payload(), **dict(opts, **changes)).plan_id, plan.plan_id)
        self.assertNotEqual(plan.plan_id, adapter.register(_payload(tail=.31), **opts).plan_id)
        with self.assertRaises(ValueError):
            adapter.register(_payload(), **dict(opts, profile={"base": "female"}))
        with self.assertRaises(ValueError):
            adapter.trace_physics(plan, [[0]*12]*79, HERE)

    def test_exclusive_endpoint_and_schema(self):
        self.assertEqual((wire.HZ, wire.HOP_OUT, wire.BASE_PHYS_V5_DIM), (200, 240, 218))
        self.assertEqual(wire.SCHEMA["slices"]["sheen_ctrl"], (215, 218))
        wire.validate_lengths(960, 2, 4)
        wire.validate_lengths(960, 3, 4)
        wire.validate_lengths(961, 3, 5)
        for args in ((960, 1, 4), (961, 4, 5), (960, 2, 5), (959, 3, 4)):
            with self.assertRaises(ValueError):
                wire.validate_lengths(*args)
        with self.assertRaises(ValueError):
            wire.validate_lengths(960, 3, 4, ordinary=False)
        feat = dict(stem="a", base_f0=84.5, is_female=False, dt=.01, end=.02,
                    feat_dim=31, n_frames=2, features=[[0.]*31]*2)
        trace = dict(stem="a", base_f0=84.5, is_female=False, body_is_female=False,
                     fs_out=48000, n_samples_out=960)
        wire.validate_matched(feat, trace, torch.zeros(4, 218), tail=0., schema=wire.SCHEMA)
        with self.assertRaises(ValueError):
            wire.validate_matched(feat, trace, torch.zeros(4, 217), tail=0., schema=wire.SCHEMA)


class DataTests(unittest.TestCase):
    def test_hifi_rate(self):
        for name, sr in (("Hi-Fi TTS", 44100), ("libritts_r_clean", 24000), ("expresso", 48000)):
            self.assertEqual(data.source_rate(dict(id="x", dataset=name)), sr)
        self.assertEqual(data.source_rate(dict(id="a", target_sr=48000),
                                          cache_name="cache_a2_hifitts"), 44100)
        with self.assertRaises(ValueError):
            data.source_rate(dict(id="a", source_sr=24000), cache_name="cache_a2_hifitts")
        row, shard, front = data.synthetic_example()
        r = data.extract_record(row, shard, front, f_ref=145, spread_st=4)
        self.assertEqual(r["metadata"]["source_sr"], 44100)
        self.assertAlmostEqual(r["phones"]["duration"][0].item(), 2160/48000)

    def test_parent_phases_and_gaps(self):
        batch = data.synthetic_batch()
        target, info = batch["targets"], batch["metadata"][0]
        self.assertEqual(info["children"][1], [1, 2])
        self.assertEqual(info["phase_indices"][0], [1, 2])
        self.assertEqual(info["phase"][1:3], ["closure", "release"])
        self.assertEqual(info["phone"][1:3], [0, 0])
        self.assertAlmostEqual(target["duration"][0, 1].item(), .125)
        torch.testing.assert_close(target["child_proportions"][0, 1], torch.tensor([.4, .6]))
        self.assertEqual(info["recording_lead"], .03)
        self.assertAlmostEqual(info["renderer_tail"], .3)
        self.assertEqual(info["recording_tail"], 1587/48000)
        self.assertEqual(target["pause_occurs"].sum().item(), 1)
        self.assertAlmostEqual(target["log_pause"][0, 1].item(), math.log(.08), places=6)
        self.assertTrue(batch["inputs"]["boundary"][0, 3])
        self.assertFalse(target["pause_occurs"][0, 3])
        self.assertFalse(batch["metadata"][1]["mms_aligned"])
        self.assertFalse(batch["inputs"]["mask"][1, 4:].any())
        self.assertEqual(target["timing"][1, -1].item(), 1587)

    def test_window_centers_and_missing_pitch(self):
        row, shard, front = data.synthetic_example()
        shard["voiced"][2] = True
        shard["f0"][2] = 200.
        shard["voiced"][12] = False
        shard["pitch_valid"][12] = False
        shard["f0"][12] = 0.
        f = data.extract_record(row, shard, front, f_ref=100, spread_st=4)["frames"]
        self.assertFalse(f["pitch_valid"][:2].any())
        self.assertEqual(f["semitone"][2], 12.)
        self.assertAlmostEqual(f["log_rms"][2].item(), shard["pcm"][:1920].square().mean().sqrt().log().item(), places=5)
        self.assertFalse(f["semitone"][~f["voiced"]].any())
        self.assertFalse(f["delta_mask"][12:14].any())
        self.assertTrue(torch.isfinite(f["semitone"]).all())
        shard["pitch_valid"][1] = True
        with self.assertRaises(ValueError):
            data.extract_record(row, shard, front, f_ref=100, spread_st=4)

    def test_stage5_index_profiles_and_offsets(self):
        row, shard, front = data.synthetic_example()
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)/"cache_a2_hifitts"
            root.mkdir()
            index, stats, refs = {}, {}, {}
            for split in ("train", "val"):
                index[split] = [dict(row, id=split+str(i), text=split+str(i), speaker=split,
                                     split=split, shard=split+".pt", local=i) for i in range(4)]
                stats[split] = torch.zeros(4, 162)
                stats[split][:, 160] = torch.tensor([6., 7., 8., 9.]) if split == "train" else 12.
                stats[split][:, 161] = 1.
            refs["train"] = {i: [[j] for j in range(4) if j != i] for i in range(4)}
            refs["val"] = {3: [0, 1, 2]}
            meta = dict(version=3, fs=48000, hop=480, gate_passed=True, index=index, references=refs,
                        reference_stats=stats, queries=dict(train=[2, 0, 3, 1], val=[3]),
                        config=dict(disable_cavity=True, no_cavity=True))
            torch.save(meta, root/"meta.pt")
            (root/"source_meta.json").write_text(json.dumps({"train2": {"split": "val"}}))
            records, audit = data.load_catalog([root], unseen="train_body", panels=set())
            self.assertEqual([r["id"] for r in records["train"]], ["train2", "train0", "train3", "train1"])
            self.assertEqual(audit["caches"][0]["splits"]["train"]["source_split_conflicts"], ["train2"])
            self.assertEqual(records["train"][0]["f_ref"], 128.)
            self.assertEqual([r["id"] for r in records["val"]], ["val3"])
            self.assertAlmostEqual(records["val"][0]["f_ref"], 2**7.5)
            self.assertEqual(records["val"][0]["source_sr"], 44100)
            with self.assertRaises(ValueError):
                data.load_catalog([root], unseen="train_body", panels={"train1"})
            # Nonzero PCM and pitch offsets, including a sentinel outside the row.
            r = records["val"][0]
            r["offsets"] = dict(pcm=3, plan=2)
            shard.update(ids=["a", "b", "c", "val3"], offsets=[{}, {}, {}, r["offsets"]],
                         timelines=[None]*3+shard["timelines"])
            for k in ("pcm", *data.PITCH):
                size = 3 if k == "pcm" else 2
                shard[k] = torch.cat([shard[k].new_zeros(size), shard[k]])
            torch.save(shard, root/"val.pt")
            ds = data.Stage5ProsodyDataset([r], {"val3": dict(front, text="val3")})
            self.assertEqual(ds[0]["metadata"]["id"], "val3")
            self.assertTrue(ds[0]["frames"]["pitch_valid"][2])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = brain.ProsodyBrainV1()
        self.batch = data.synthetic_batch()

    def test_all_head_gradients_and_mixing(self):
        self.assertEqual(len(self.model.encoder), 4)
        self.assertEqual(self.model.norm.normalized_shape, (192,))
        for mix in (0., .5, 1.):
            self.model.zero_grad(set_to_none=True)
            t = self.batch["targets"]
            out = self.model(self.batch["inputs"], teacher=t["timing"], predicted_mix=mix)
            if not mix:
                torch.testing.assert_close(out["clock"]["intervals"], t["timing"])
            loss, stats = brain.prosody_loss(out, self.batch)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(n > 0 for n in stats["support"].values()))
            loss.backward()
            for name, param in self.model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                if "_head." in name:
                    self.assertTrue((param.grad.reshape(param.size(0), -1).abs().sum(1) > 0).all(), name)

    def test_zero_support(self):
        t = self.batch["targets"]
        for k in ("voiced", "pitch_valid", "prominence_mask", "energy_mask", "pause_occurs"):
            t[k].zero_()
        out = self.model(self.batch["inputs"], teacher=t["timing"])
        loss, stats = brain.prosody_loss(out, self.batch)
        for key in ("pitch", "delta", "voicing", "prominence", "rank", "energy", "pause_duration"):
            self.assertEqual(stats["support"][key], 0)
            self.assertEqual(stats["terms"][key], 0)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))

    def test_predict_text_only_and_wire(self):
        row, _, frontend = data.synthetic_example()
        features = data.collate_inputs([data.lexical_inputs(row["text"], row["body"], frontend, 150, 5)])
        first = self.model.predict(features)
        for v in self.batch["targets"].values():
            v.zero_()
        second = self.model.predict(self.batch["inputs"])
        torch.testing.assert_close(first["duration"][0], second["duration"][0])
        torch.testing.assert_close(first["f0_hz"][0], second["f0_hz"][0, :first["f0_hz"].size(1)],
                                   atol=1e-4, rtol=1e-5)
        with self.assertRaises(TypeError):
            self.model.predict(features, teacher=torch.zeros(1))
        payload = brain.prediction_payload(first, 0, utterance_id=row["id"], body=row["body"],
                                           text=row["text"], phrases=frontend["phrases"], t0=.05, tail=.3)
        plan = payload["plans"][0]
        self.assertEqual(plan["f0_hz"], 84.5)
        self.assertEqual(len(plan["seg_durs"]), 6)
        self.assertEqual(len(plan["f0_track"]), math.ceil(first["clock"]["samples"][0].item()/480))

    def test_integer_clock_and_pause_separation(self):
        d = torch.tensor([[.01001, .01001, .01001]], dtype=torch.double)
        g = torch.tensor([[0., .02001, 0.]], dtype=torch.double)
        c = brain.length_regulator(d, g, torch.ones_like(d, dtype=torch.bool))
        self.assertEqual(c["endpoints"].tolist(), [[0, 480, 480, 961, 1921, 2402, 2402, 2402]])
        self.assertEqual(c["owner"].tolist(), [[0, 1, 1, -1, -1, 2]])
        self.assertFalse((c["pause_mask"] & c["speech"]).any())
        self.assertEqual(int(c["pause_mask"].sum()), 2)
        self.assertTrue((c["endpoints"].diff() >= 0).all())
        self.assertEqual(int(c["frame_mask"].sum()), 6)
        with self.assertRaises(ValueError):
            brain.length_regulator(d, g+.01, torch.ones_like(d, dtype=torch.bool))

    def test_relative_contours_no_gap_fill(self):
        t = self.batch["targets"]
        shorter = t["timing"].clone()
        shorter[0, 3] *= 2
        shorter[0, 4] = 0
        out = self.model(self.batch["inputs"], teacher=shorter)
        clock = out["clock"]
        out["semitone"] = clock["fraction"]
        curves, supported = brain.matched_contours(out, t)
        ref = self.model(self.batch["inputs"], teacher=t["timing"])["clock"]
        self.assertFalse(supported[ref["pause_mask"]].any())
        within = (ref["owner"] == 1) & (ref["fraction"] > .1) & (ref["fraction"] < .8)
        torch.testing.assert_close(curves["semitone"][within], ref["fraction"][within])

    def test_pressure_respects_rests_and_predicted_clock(self):
        row, _, front = data.synthetic_example()
        kwargs = dict(utterance_id=row["id"], text=row["text"], body=row["body"],
                      phrases=front["phrases"], t0=.05, tail=.3)
        with torch.no_grad():
            self.model.pause_head.weight.zero_()
            self.model.pause_head.bias[0] = 1.
        target = self.batch["targets"]
        teacher = self.model(self.batch["inputs"], teacher=target["timing"])
        with self.assertRaises(ValueError):
            brain.prediction_payload(teacher, 0, **kwargs)
        curves, supported = brain.matched_contours(teacher, target)
        torch.testing.assert_close(curves["semitone"][supported], teacher["semitone"][supported],
                                   rtol=0, atol=0)
        pred = self.model.predict(self.batch["inputs"])
        plan = brain.prediction_payload(pred, 0, **kwargs)["plans"][0]
        spans = plan["override"]["breathMulSpans"]
        self.assertTrue(spans)
        ends = pred["clock"]["endpoints"][0].tolist()
        rests = [(0, ends[0]), (ends[-2], ends[-1])]
        rests.extend((ends[i], ends[i+1]) for i in range(1, len(ends)-1, 2) if ends[i+1] > ends[i])
        for b, e, _ in spans:
            for left, right in rests:
                self.assertTrue(round(e*48000) <= left or round(b*48000) >= right)

    def test_training_evaluator_and_checkpoint(self):
        self.assertEqual([train.mixing_probability(i, 1, 2) for i in range(4)], [0., .5, 1., 1.])
        rows = [dict(root="root", shard=i//4) for i in range(17)]
        batches = [train.epoch_batches(rows, 2, 4, i, 11) for i in range(4)]
        self.assertEqual(len(set(map(len, batches))), 1)
        self.assertEqual(sorted(i for shard in batches for batch in shard for i in batch), list(range(17)))
        metrics = train.evaluate(self.model, [self.batch], "cpu")
        self.assertEqual(metrics["all"]["phones"], 10)
        for key in ("duration_mae_s", "duration_corr", "pause_f1", "pause_mae_s",
                    "f0_rmse_hz", "f0_corr", "vuv_f1"):
            self.assertTrue(math.isfinite(metrics["all"][key]), key)
        self.assertEqual(len(metrics["all"]["f0_p10_p50_p90_hz"]), 3)
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            dest = Path(temp)/"epoch.pt"
            kwargs = dict(model=self.model, optimizer=torch.optim.AdamW(self.model.parameters()),
                          epoch=1, step=5, metrics=metrics, provenance={"test": True}, rng_states=[])
            train.save_checkpoint(dest, **kwargs)
            state = torch.load(dest, weights_only=True, map_location="cpu")
            self.assertEqual(state["step"], 5)
            self.assertEqual(state["provenance"], {"test": True})
            with self.assertRaises(FileExistsError):
                train.save_checkpoint(dest, **kwargs)
            self.assertEqual(list(dest.parent.iterdir()), [dest])


if __name__ == "__main__":
    unittest.main()
