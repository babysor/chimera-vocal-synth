"""CPU checks for the D1 probe using the generated V7 solver and a tiny WavLM stub."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torch import nn

from . import pack_d1_teacher_bundle as pack
from . import teacher_enc_v7 as teacher
from .test_v7_unified import mixed


class TinyWavLM(nn.Module):
    """Match the 16 kHz convolution clock and keep a live waveform derivative."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(.2, 1.2, 768))
        self.calls = []

    def forward(self, x, *, output_hidden_states, attention_mask=None):
        assert output_hidden_states and not self.training
        self.calls.append((torch.is_grad_enabled(), x.requires_grad))
        w = x.unfold(1, 400, 320)
        h = w[..., :1] * self.scale + w[..., 1:2] * self.scale.flip(0)
        return SimpleNamespace(hidden_states=tuple((h + i / 13).tanh() for i in range(13)))


def fixture():
    batch = mixed(18)
    del batch["text_features"]
    batch["pcm"] = torch.randn(2, max(batch["sizes"])) * .03
    return batch


def _options(root, *extra):
    return teacher.parse_args(["--bundle", "training.pt", "--dev16-trace-dir", "traces",
                               "--dev16-teacher-wav-dir", str(root), "--out-dir", str(root),
                               "--steps", "3", "--batch-size", "2", "--warmup-steps", "1",
                               "--balanced-epochs", "--profile-mode", "full", "--dyn6-mode", "wide",
                               "--phys-mode", "balanced", *extra])


def _ddp_worker(rank, root, store, raw, batch):
    """Use PyTorch's in-memory CPU process group on network-isolated hosts."""
    from torch.testing._internal.distributed.multi_threaded_pg import ProcessLocalGroup
    dist = teacher.dist
    device, world = torch.device("cpu"), 2
    dist.init_process_group("threaded", rank=rank, world_size=world, store=store)
    try:
        args = _options(root)
        model = teacher._wrap(raw, device, world)
        assert isinstance(model, teacher.DDP)
        torch.testing.assert_close(raw.initial_proj.state_dict(), raw.audio_proj.state_dict(), rtol=0, atol=0)
        # Each local mean exceeds the bound. The valid global panel is centered.
        meta = dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30))
        x = torch.full((10, 30), 6. if rank else -6.)
        teacher.train.guard_panel([(str(rank), x)], meta, "distributed", rank=rank, world=world)
        criterion = teacher.LossTeacherD1(TinyWavLM())
        opt = teacher.train.optimizer_for(raw.planner, args.lr, args.profile_lr_scale, args.weight_decay)
        scheduler = teacher.scheduler_for(opt, args)
        for step in (1, 2):
            terms = teacher.train_step(model, criterion, batch, opt, first=step == 1, phys_mode=args.phys_mode)
            scheduler.step()
        assert terms["audio_proj_grad"] > 0
        log = io.StringIO()
        teacher._report(log, None, raw, args, 2, args.lr, [terms], 1. + rank, device, rank, world)
        if rank == 0:
            assert json.loads(log.getvalue())["steps_s"] == .5
        else:
            assert not log.getvalue()
        peers = [None] * world
        dist.all_gather_object(peers, raw.audio_proj[0].bias.tolist())
        assert peers[0] == peers[1]

        panel = teacher.Dev16.__new__(teacher.Dev16)
        panel.rank, panel.world, panel.device = rank, world, device
        panel.items = [dict(id=uid) for uid in "abc"]

        def render(unwrapped, _):
            assert unwrapped is raw and not raw.training
            uids = "abc"[rank::world]
            return {uid: np.ones(5) for uid in uids}, {uid: {} for uid in uids}

        def score(waves, scores, *_):
            assert rank == 0 and list(waves) == list("abc") and waves.keys() == scores.keys()
            random.random(), np.random.rand(), torch.rand(1)
            return {"count": len(waves)}

        panel.render, panel._score = render, score
        rng = teacher.train._rng(device)

        def check_rng():
            now = teacher.train._rng(device)
            assert torch.equal(now["torch"], rng["torch"])
            assert now["python"] == rng["python"] and now["numpy"] == rng["numpy"]

        assert panel.evaluate(model, criterion, 2, root) == {"count": 3} and raw.training
        dist.barrier()
        check_rng()
        teacher.save_checkpoint(args, model, opt, scheduler, 2, {}, teacher.WEIGHTS, rank, world)
        torch.rand(1), random.random(), np.random.rand()
        dist.barrier()
        frozen = raw.initial_proj[0].weight.clone()
        trained = raw.audio_proj[0].bias.clone()
        with torch.no_grad():
            raw.initial_proj[0].weight.zero_()
            raw.audio_proj[0].bias.zero_()
        opt.state.clear()
        scheduler.step()
        resume = _options(root, "--resume") if rank == 0 else _options(
            root, "--resume-from", str(root / "teacher_step2.pt"))
        assert teacher.resume_checkpoint(resume, model, opt, scheduler, rank, world) == 2
        assert scheduler.last_epoch == 2 and opt.state[raw.audio_proj[0].bias]["step"] == 2
        assert torch.equal(frozen, raw.initial_proj[0].weight) and torch.equal(trained, raw.audio_proj[0].bias)
        dist.barrier()
        check_rng()
        if rank == 1:
            panel.render = lambda *_: (_ for _ in ()).throw(ValueError("bad clip"))
        try:
            panel.evaluate(model, criterion, 2, root)
        except RuntimeError as exc:
            assert "rank1" in str(exc) and "bad clip" in str(exc)
        else:
            raise AssertionError("rank 1 render failure lost")
    except BaseException as exc:
        ProcessLocalGroup.exception_handle(exc)
        raise
    finally:
        dist.destroy_process_group()


class TestTeacherEncV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        torch.manual_seed(231)

    def test_groupnorm_native_lengths_and_gradients(self):
        class TemporalNorm(TinyWavLM):
            def forward(self, x, **kwargs):
                assert "attention_mask" not in kwargs
                h = torch.nn.functional.group_norm(x[:, None].square(), 1)[:, 0]
                return super().forward(h, **kwargs)

        criterion = teacher.LossTeacherD1(TemporalNorm())
        sizes = [3359, 4320, 3359, 3360]
        x = torch.randn(4, max(sizes), requires_grad=True)
        result = criterion._features(x, sizes)
        self.assertEqual(len(criterion.wavlm.calls), len(set(sizes)))
        self.assertEqual(result.lengths, (3, 4, 3, 3))
        refs = [criterion._features(x[i:i + 1, :n], [n]) for i, n in enumerate(sizes)]
        weights = torch.randn(4, 4, 768) / 768
        objective, reference = 0., 0.
        for layer, h in enumerate(result.states):
            objective = objective + (h * weights).sum()
            for i, n in enumerate(result.lengths):
                ref = refs[i].states[layer][0]
                self.assertLess(float((h[i, :n] - ref).abs().max().detach()), 1e-5)
                self.assertFalse(h[i, n:].any())
                reference = reference + (ref * weights[i, :n]).sum()
        grad, = torch.autograd.grad(objective, x)
        expected, = torch.autograd.grad(reference, x)
        self.assertLess(float((grad - expected).abs().max()), 1e-5)
        for i, n in enumerate(sizes):
            self.assertGreater(grad[i, :n].norm(), 0.)
            self.assertFalse(grad[i, n:].any())

    def test_disjoint_epochs_and_cursor(self):
        args = SimpleNamespace(batch_size=8, steps=10, seed=72, balanced_epochs=True)
        data = dict(is_female=[True, False] * 6 + [False])
        def batches(rank, step):
            return list(teacher.batch_indices(data, args, rank, 4, step, unique_batches=True))
        for balanced in (True, False):
            args.balanced_epochs = balanced
            shards = [batches(rank, 0) for rank in range(4)]
            order = []
            for step in zip(*shards):
                ids = [i for row in zip(*step) for i in row]
                self.assertEqual(len(set(ids)), 8)
                order.extend(ids)
            for i in range(0, len(order) - 12, 13):
                self.assertEqual(sorted(order[i:i + 13]), list(range(13)))
            for rank in range(4):
                self.assertEqual(batches(rank, 7), shards[rank][7:])

    def test_torchrun_gloo_setup(self):
        with patch.dict(os.environ, RANK="1", LOCAL_RANK="1", WORLD_SIZE="2"), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(teacher.dist, "init_process_group") as init:
            self.assertEqual(teacher._distributed(), (torch.device("cpu"), 1, 2))
            self.assertEqual(init.call_args.kwargs["backend"], "gloo")

    def test_ddp_checkpoint_and_evaluation(self):
        from torch.testing._internal.distributed import multi_threaded_pg as pg
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = teacher.dist.HashStore()
            with patch.object(teacher.v7, "PlannerV7", partial(teacher.v7.PlannerV7, n_layers=1)):
                models = [teacher.AudioTeacherPlannerV7(profile_mode="full", dyn6_mode="wide")
                          for _ in range(2)]
            inputs = [fixture() for _ in models]
            torch._C._distributed_c10d._set_thread_isolation_mode(True)
            pg._install_threaded_pg()
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    workers = [pool.submit(_ddp_worker, i, root, store, m, inputs[i])
                               for i, m in enumerate(models)]
                    for worker in workers:
                        worker.result()
            finally:
                pg.ProcessLocalGroup.reset()
                pg._uninstall_threaded_pg()
                torch._C._distributed_c10d._set_thread_isolation_mode(False)
            self.assertTrue((root / "latest.pt").samefile(root / "teacher_step2.pt"))
            self.assertFalse(list(root.glob("*.tmp")))

    def test_step_0_rust_identity(self):
        model = teacher.AudioTeacherPlannerV7()
        criterion = teacher.LossTeacherD1(TinyWavLM())
        batch = fixture()
        # Exercise different 50 Hz endpoints and a partial final 200 Hz knot.
        batch["sizes"][1] = 3359
        batch["lengths"][1], batch["frames"][1], batch["plan_lengths"][1] = 3359, 14, 7
        wav = batch["pcm"]
        features = criterion.target_features(wav, batch["sizes"])
        self.assertEqual(features.lengths, (4, 3))
        values = []
        hook = model.audio_proj.register_forward_hook(lambda m, args, out: values.append(out.detach()))
        with torch.no_grad():
            u = model.motor(batch, wav, features.conditioning())
        hook.remove()
        self.assertEqual(values[0].shape, (2, 18, 256))
        self.assertGreater(values[0].abs().max().item(), 0.)
        self.assertEqual(u.abs().max().item(), 0.)
        for mod in teacher.train._profiles(model.brain).values():
            self.assertTrue(torch.equal(mod.profiles(), mod.anchors))

    def test_step_1_backward(self):
        model = teacher.AudioTeacherPlannerV7()
        criterion = teacher.LossTeacherD1(TinyWavLM()).train()
        batch = fixture()
        feat = criterion.target_features(batch["pcm"], batch["sizes"])
        y, controls, base, u = model(batch, batch["pcm"], feat.conditioning())
        self.assertEqual(u.abs().max().item(), 0.)
        self.assertTrue(controls["f0_hz"].requires_grad)
        self.assertIsNone(torch.autograd.grad(
            y.sum(), controls["f0_hz"], allow_unused=True, retain_graph=True)[0])
        u.retain_grad()
        profiles = teacher.train._profiles(model.brain)
        terms, _ = criterion(y, batch, controls, base, u, feat, profiles.values())
        self.assertTrue(torch.isfinite(terms["loss"]))
        self.assertEqual(criterion.wavlm.calls, [(False, False), (True, True)])
        terms["loss"].backward()
        self.assertIsNone(criterion.wavlm.scale.grad)
        self.assertEqual(u.grad[..., 21].abs().max().item(), 0.)
        modules = {"audio_proj": model.audio_proj, **profiles}
        for name in ("slow", "fast", "source", "event", "dyn6"):
            modules[name] = getattr(model.brain, name + "_head")
        for name, module in modules.items():
            for key, p in module.named_parameters():
                with self.subTest(module=name, parameter=key):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for p in model.initial_proj.parameters()))

    def test_r3_audio_inversion(self):
        model = teacher.AudioTeacherPlannerV7(
            profile_mode="full", dropout=.15, audio_dropout=.15, audio_noise_std=.02,
            include_energy=True, native_wavlm_interp=True, shortcut_gain=.1)
        self.assertEqual(model.audio_proj[0].in_features, 849)
        batch = fixture()
        batch["target_sr"] = torch.tensor([48000, 24000])
        criterion = teacher.LossTeacherD1(TinyWavLM())
        optimizer = teacher.train.optimizer_for(model.planner, 3e-4)
        weights = dict(teacher.WEIGHTS, L_utt_band=.12)
        commands = []
        hook = model.register_forward_hook(lambda m, inputs, outputs: commands.append(outputs[-1].detach()))
        terms = teacher.train_step(model, criterion, batch, optimizer, first=True,
                                   phys_mode="relaxed", weights=weights)
        hook.remove()
        self.assertEqual(commands[0].count_nonzero(), 0)
        self.assertLess(terms["nu"], 1.)
        self.assertTrue(torch.isfinite(terms["loss"]) and terms["L_utt_band"] > 0)
        self.assertEqual(terms["loss"], sum(terms[k] * w for k, w in weights.items()))
        b = model.brain
        for p in (*model.audio_proj.parameters(), b.glot_profile.raw, b.body_profile.raw,
                  b.prop_profile.raw, b.oq_offset_bias, b.sharp_offset_bias):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
        self.assertTrue(all(p.grad is None for p in model.initial_proj.parameters()))

    def test_native_wavlm_centers(self):
        hidden = torch.tensor([[[0.], [1.], [2.]], [[0.], [1.], [99.]]])
        aligned = teacher._interpolate(hidden, (3, 2), (15, 11), native=True)
        pos = (torch.arange(15) * 80 - 199.5) / 320
        torch.testing.assert_close(aligned[0, :, 0], pos.clamp(0., 2.))
        torch.testing.assert_close(aligned[1, :11, 0], pos[:11].clamp(0., 1.))
        self.assertEqual(aligned[1, 11:].count_nonzero(), 0)

    def test_dev16_batched_native_metrics_and_train_guard(self):
        batch = fixture()
        sizes = [4320, 3359]
        clips = [(str(i), sex, n, batch["base_phys"][i:i+1, :(n+239)//240],
                  batch["plan"][i:i+1, :(n+479)//480], None)
                 for i, (sex, n) in enumerate(zip(("male", "female"), sizes))]
        panel = SimpleNamespace(items=[dict(id=str(i), text=f"clip {i}") for i in range(2)], clips=clips)
        data = dict(ids=["x", "y"], texts=["train x", "train y"], is_female=[False, True],
                    meta=dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30)))
        model = teacher.AudioTeacherPlannerV7().eval()
        criterion = teacher.LossTeacherD1(TinyWavLM())
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp, patch.object(teacher.train, "UnifiedPanel", return_value=panel):
            root = Path(tmp)
            args = _options(root)
            for i, n in enumerate(sizes):
                sf.write(root / f"{i}.wav", batch["pcm"][i, :n].numpy(), 48000)
            batched = teacher.Dev16(args, {}, device, data)
            singles = teacher.Dev16(args, {}, device, data, batch_size=1)
            self.assertEqual(len(batched.batches), 1)
            with patch.object(teacher.train, "_coherent_failure", side_effect=AssertionError("eval sync")):
                waves, scores = batched.render(model, criterion)
                refs, values = singles.render(model, criterion)
            for uid in refs:
                np.testing.assert_allclose(waves[uid], refs[uid], atol=1e-5, rtol=0)
                for key in ("abs_mel", "abs_wavlm"):
                    self.assertAlmostEqual(scores[uid][key], values[uid][key], places=4)
            batch["plan"][..., 17] = 167.
            with self.assertRaisesRegex(ValueError, "dev16 col=17"):
                teacher.Dev16(args, {}, device, data)
            batch["ids"] = ["x", "y"]
            with patch.object(teacher, "_host_batch", return_value=batch), \
                    patch.object(teacher, "to_device", return_value=batch), \
                    self.assertRaisesRegex(ValueError, "teacher train col=17"):
                teacher._train(args, data, model, criterion, batched, device, io.StringIO(), None)

    def test_pack_meta_and_sidecar_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = []
            for i, uid in enumerate(("z", "a")):
                dest = root / uid
                (dest / pack.SIDECAR).mkdir(parents=True)
                row = dict(cache=uid, id=uid, text=uid, body="male", ordinary_samples=2880,
                           ordinary_frames=6, shard="train.pt", local=0, offsets={"ordinary": 0})
                meta = dict(feat_mean=torch.full((30,), .01 * (i+1)), feat_std=torch.ones(30))
                torch.save(dict(meta, index=dict(train=[row])), dest / "meta.pt")
                torch.save(dict(ids=[uid], ordinary=torch.zeros(6, 30)), dest / "train.pt")
                sc = dict(teacher.train.t.SCHEMA, config=json.loads(teacher.train.v5.CONFIG.read_text()),
                          ids=[uid], sex=["male"], offsets=[(0, 0, 12)], ordinary_samples=[2880],
                          base_phys=torch.zeros(12, teacher.v7.v5.BASE_PHYS_V5_DIM))
                torch.save(sc, dest / pack.SIDECAR / "train.pt")
                sf.write(dest / "x.wav", np.ones(2880), 48000)
                selected.append((i, row, dest / "x.wav"))
            result = pack._pack(selected, root)
            self.assertEqual(result["ids"], ["z", "a"])
            self.assertAlmostEqual(float(result["meta"]["feat_mean"][17]), .02)
            chosen = pack._pack(selected, root, norm_meta=root / "z" / "meta.pt")
            self.assertAlmostEqual(float(chosen["meta"]["feat_mean"][17]), .01)
            meta["feat_mean"][17] = .05
            torch.save(meta, root / "bad.pt")
            with self.assertRaisesRegex(ValueError, "epilarynx"):
                pack._pack(selected, root, norm_meta=root / "bad.pt")
            torch.save(dict(sc, config={}), dest / pack.SIDECAR / "train.pt")
            with self.assertRaisesRegex(ValueError, "incompatible base_phys"):
                pack._pack(selected, root)

    def test_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = "cache_a2_hifitts"
            dest = root / cache
            (dest / pack.SIDECAR).mkdir(parents=True)
            wavs = root / "d1" / "wavs" / cache
            wavs.mkdir(parents=True)
            n = 12 * 240
            pcm = torch.arange(n, dtype=torch.int16) - 1000
            rows, index, offsets = [], [], []
            for uid, rate, size in (("missing", 0, n), ("short", 48000, n - 1), ("low", 24000, n)):
                rows.append(dict(id=uid, cache=cache, ordinary_samples=n, body="female"))
                if rate:
                    sf.write(wavs / f"{uid}.wav", pcm[:size].numpy(), rate, subtype="PCM_16")
            for j, (uid, sex) in enumerate((("m/one", "male"), ("m2", "male"), ("f\\one", "female"))):
                row = dict(id=uid, body=sex, text="test " + uid, shard="train.pt",
                           cache=cache, ordinary_samples=n, ordinary_frames=7)
                rows.append(row)
                index.append(dict(row, local=j, offsets={"ordinary": 3 + j * 7}))
                offsets.append((17 * j, 17 * j + 5, 17 * j + 17))
                stem = uid.replace("/", "_").replace("\\", "_")
                sf.write(wavs / f"{stem}.wav", (pcm + j).numpy(), 48000, subtype="PCM_16")
            ids = [r["id"] for r in index]
            ordinary = torch.randn(30, 36)
            bp = torch.randn(51, teacher.v7.v5.BASE_PHYS_V5_DIM)
            meta = dict(feat_mean=torch.zeros(30), feat_std=torch.ones(30))
            torch.save(dict(meta, index={"train": index}), dest / "meta.pt")
            torch.save(dict(ids=ids, ordinary=ordinary), dest / "train.pt")
            torch.save(dict(teacher.train.t.SCHEMA, config=json.loads(teacher.train.v5.CONFIG.read_text()),
                            ids=ids, sex=[r["body"] for r in index], base_phys=bp,
                            offsets=offsets, ordinary_samples=[n] * 3), dest / pack.SIDECAR / "train.pt")
            selection, out = root / "rows.json", root / "bundle.pt"
            selection.write_text(json.dumps({"rows": rows}))
            pack.main(["--selection-file", str(selection), "--d1-dir", str(root / "d1"),
                       "--cache-root", str(root), "--out", str(out), "--max-clips", "2"])
            result = teacher.load_bundle(out)
            self.assertEqual(result["ids"], [ids[0], ids[2]])
            self.assertEqual(result["is_female"], [False, True])
            self.assertEqual(result["caches"], [cache, cache])
            self.assertEqual(result["texts"], [index[j]["text"] for j in (0, 2)])
            for k, v in meta.items():
                self.assertTrue(torch.equal(result["meta"][k], v))
            self.assertTrue(torch.equal(result["plan"][1], ordinary[17:24, :30].half()))
            self.assertTrue(torch.equal(result["base_phys"][1], bp[39:51].half()))
            self.assertTrue(torch.equal(result["wav"][1], pcm + 2))
            host = teacher.crop_batch(result, [0, 1], 400, random.Random(42))
            batch = teacher.to_device(host, torch.device("cpu"), 42)
            self.assertEqual(batch["sizes"], [n, n])
            self.assertEqual(batch["plan_lengths"].tolist(), [7, 7])
            self.assertTrue(torch.equal(batch["pcm"][0], pcm.float() / 32768))
            self.assertEqual(batch["target_sr"].tolist(), [48000, 48000])
            result["target_sr"] = [24000, 48000]
            torch.save(result, root / "mixed.pt")
            mixed_rates = teacher.load_bundle(root / "mixed.pt")
            crop = teacher.crop_batch(mixed_rates, [1, 0], 400, random.Random(42))
            self.assertEqual(crop["target_sr"].tolist(), [48000, 24000])
            self.assertFalse(list(root.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
