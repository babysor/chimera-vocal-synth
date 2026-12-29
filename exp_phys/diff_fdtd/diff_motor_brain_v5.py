"""200 Hz residual planner for the r7.3b closed-loop Route A tract."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if sys.path[0] != str(HERE):
    sys.path.insert(0, str(HERE))
from build_base_phys_sidecar_v5 import (BASE_PHYS_V5_DIM, BASE_PHYS_V5_SLICES, CONFIG, DIAG,
    HZ, TARGET, diag_traces, pack_controls_v5, prepare_controls, unpack_controls_v5, w)
from conformer_backbone_v4 import ConformerMotorBackboneV4
from diff_motor_brain_v4 import (ANATOMY, TRACT_KEYS, _convex_residual, _hold, bspline_basis_v4,
                                 bspline_basis_female_v4, make_noise_v4)
from speaker_encoder_v4 import PhysicalSpeakerEncoderV4

FS, HOP = w.FS, w.FS // HZ
SPK_DIM = len(ANATOMY) + 5
AUX = ("A_vol", "A_min", "sheen_ctrl", "sublingual_area")
SOURCE = ("effort_pressure", "d_asym", "d_gap", "closure", "contact", "tail",
          "s_oq", "s_asym", "s_asp", "oq", "skew", "abduction")
SEXES = ("male", "female")
BRAIN_SCHEMA_V51 = "brain_v51_32d"
BRAIN_SCHEMA_V52 = "brain_v52_29d"
V52_RETAINED_FAST_ROWS = (0, 1, 2, 3, 4, 8, 9, 10)


def validate_retarget_f0_clamp(bounds):
    lo, hi = bounds
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
        raise ValueError("retarget_f0_clamp requires finite 0 < lo <= hi")
    return lo, hi


class SpeakerAnatomyEncoderV5(nn.Module):
    """The sidecar selects a profile. Only anatomy, folds and F0 have speaker deltas."""

    def __init__(self, ref_mean=None, ref_std=None, cfg=None, z_bound: float = 0.10):
        super().__init__()
        self.z_bound = z_bound
        self.freeze_deltas = False
        self.encoder = PhysicalSpeakerEncoderV4(ref_mean, ref_std, out_dim=SPK_DIM)
        cfg = cfg or json.loads(CONFIG.read_text())
        bodies, props, glots = [], [], []
        for sex in SEXES:
            bodies.append(w.body_from_route_a_config_v4(cfg, sex))
            prop = w.propagation_from_route_a_config(cfg, sex)
            glot = w.glot_v6_from_route_a_config(cfg, sex)
            props.append([prop[k] for k in w.PROP_NAMES])
            glots.append([glot[k] for k in w.GLOT_V6_NAMES])
        # Reconstruct immutable anchors from the config, never from learned weights.
        self.register_buffer("body", torch.tensor(np.stack(bodies), dtype=torch.float32), persistent=False)
        self.register_buffer("prop", torch.tensor(props, dtype=torch.float64), persistent=False)
        self.register_buffer("glot", torch.tensor(glots, dtype=torch.float32), persistent=False)
        self.register_buffer("level", torch.tensor([.62, .875 * .60]), persistent=False)

    def profile_anchors(self, sex):
        i = SEXES.index(sex)
        return self.body[i], self.prop[i], self.glot[i], self.level[i]

    def set_encoder_frozen(self, frozen: bool):
        self.freeze_deltas = frozen

    def forward(self, mel, mel_mask, ref_stats, clip_mask=None, *, is_female):
        enc = self.encoder(mel, mel_mask, ref_stats, clip_mask)
        z = enc["z_mean"]
        if self.freeze_deltas:
            # Keep every encoder parameter in DDP's backward graph.
            z = z * 0.0
        d = self.z_bound * z.tanh()
        i = is_female.long()
        body = list(self.body[i].unbind(1))
        scale = 1 + self.z_bound * self.encoder.bounded_l_cm_delta(z[:, 0])
        body[0] = body[0] * scale
        body[1] = (body[1] + .025 * d[:, 1]).clamp(.44, .56)
        for j, name in enumerate(ANATOMY[2:], 2):
            col = w.BODY_NAMES.index(name)
            body[col] = body[col] * (.25 * d[:, j]).exp()

        glot = dict(zip(w.GLOT_V6_NAMES, self.glot[i].unbind(1)))
        amp, gap, tension, bright, pitch = d[:, len(ANATOMY):].unbind(1)
        glot["amplitude"] = glot["amplitude"] * (.25 * amp).exp()
        glot["posteriorGap"] = (glot["posteriorGap"] + .01 * gap).clamp(0., .10)
        glot["tension"] = (glot["tension"] + .08 * tension).clamp(.05, .95)
        glot["brightness"] = (glot["brightness"] + .08 * bright).clamp(0., .95)
        valid = mel_mask.any(-1)
        if clip_mask is not None:
            valid = valid & clip_mask
        hz = ref_stats[..., 160].masked_fill(~valid, -torch.inf).exp2()
        self.enrolled_f0 = (hz.sum(1) / valid.sum(1).clamp_min(1)).clamp(75., 280.)
        f0 = self.enrolled_f0 * (.12 * pitch).exp2()
        return (torch.stack(body, 1), self.prop.detach()[i], torch.stack(list(glot.values()), 1),
                f0, scale, self.level[i], z, enc["z_per_clip"],
                z.new_zeros(()) if self.freeze_deltas else enc["l_cm_penalty"])


def _jet_site(jet):
    level = jet.sum(-1)
    pos = (jet * torch.arange(35, device=jet.device)).sum(-1) / level.clamp_min(1e-12)
    return pos, level


def _move_jet(base, female, legacy, shift, gain):
    p = base["jet_pos"]
    ph_max = torch.where(female, 13., 16.)
    oral_max = torch.where(female, 32., 34.)
    site = p + 2.5 * shift
    site = torch.where(p < 18, site.clamp_min(0).minimum(ph_max), site.clamp_min(18).minimum(oral_max))
    site = torch.where(legacy, (site + .5).floor(), site)
    level = _convex_residual(base["jet_level"], .45 * gain) * (base["jet_level"] > 0)
    lo = site.floor().long().clamp_max(33)
    right = level * (site - lo)
    jet = torch.zeros_like(base["jet"]).scatter(
        -1, torch.stack((lo, lo + 1), -1), torch.stack((level - right, right), -1))
    return site, level, jet


def upsample_plan(plan, frames, frame_lengths=None, plan_lengths=None):
    """Even 5 ms knots coincide with the original plan. Hold its last available knot."""
    t = torch.arange(frames, device=plan.device)
    last = plan.size(1) - 1
    if plan_lengths is not None:
        last = plan_lengths[:, None] - 1
    elif frame_lengths is not None:
        last = ((frame_lengths[:, None] - 1) // 2).clamp_max(last)
    def take(k):
        idx = k.clamp_max(last).expand(plan.size(0), -1)
        return plan.gather(1, idx[..., None].expand(-1, -1, plan.size(2)))
    return torch.lerp(take(t // 2), take(t // 2 + 1), (.5 * (t % 2)).to(plan.dtype)[:, None])


class DiffMotorBrainV5(nn.Module):
    def __init__(self, d_model=256, n_layers=6, n_heads=4, kernel_size=7, grad_checkpoint=True,
                 spk_dim=SPK_DIM, cfg=None, brain_schema: str = BRAIN_SCHEMA_V51):
        super().__init__()
        if brain_schema not in (BRAIN_SCHEMA_V51, BRAIN_SCHEMA_V52):
            raise ValueError(f"unknown brain schema {brain_schema!r}")
        self.brain_schema = brain_schema
        self.fast_dim = 11 if brain_schema == BRAIN_SCHEMA_V51 else len(V52_RETAINED_FAST_ROWS)
        self.out_dim = 21 + self.fast_dim
        self.backbone = ConformerMotorBackboneV4(
            in_dim=78, out_dim=None, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            kernel_size=kernel_size, spk_dim=spk_dim, grad_checkpoint=grad_checkpoint)
        self.slow_head, self.fast_head = nn.Linear(d_model, 21), nn.Linear(d_model, self.fast_dim)
        live_mask = torch.ones(self.out_dim)
        live_mask[26:-1] = 0.  # Legacy gates (v5.1 only) and jet position/level. Keep burst live.
        self.register_buffer("live_mask", live_mask, persistent=False)
        for head in (self.slow_head, self.fast_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("feat_mean", torch.zeros(30))
        self.register_buffer("feat_std", torch.ones(30))
        self.register_buffer("basis", torch.stack((bspline_basis_v4(), bspline_basis_female_v4())))
        self.register_buffer("faces", torch.tensor([17, 27, 32]), persistent=False)
        kernel = torch.exp(-.5 * (torch.arange(-6, 7) / 2.).square())
        self.register_buffer("gaussian", (kernel / kernel.sum()).view(1, 1, -1))
        cfg = cfg or json.loads(CONFIG.read_text())
        self.register_buffer("creak", torch.tensor(
            [cfg["profile_" + s].get("tailCreak", .06) for s in SEXES]), persistent=False)
        self.register_buffer("phi", torch.tensor(
            [w.body_from_route_a_config_v4(cfg, s)[1] for s in SEXES], dtype=torch.float32), persistent=False)

    def set_norm(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean)[:30])
        self.feat_std.copy_(torch.as_tensor(std)[:30].clamp_min(1e-4))

    def _base_summary(self, x):
        c = unpack_controls_v5(x)
        pos, level = _jet_site(c["jet"])
        rest = torch.stack((c["Av"], c["Psub"] / 8000., (c["f0"].clamp_min(1e-6) / 150.).log2(),
                            c["voicing"], (c["oq"] - .55) * 4., (c["skew"] - .65) * 5.,
                            (pos - 17.) / 17., level, c["art"][..., 7]), -1)
        return torch.cat((c["A"].clamp_min(1e-6).log(), c["open_g"].index_select(-1, self.faces), rest), -1)

    def forward(self, plan, base_phys_v5, z, frame_lengths=None, plan_lengths=None):
        b, f = base_phys_v5.shape[:2]
        mask = None if frame_lengths is None else torch.arange(f, device=plan.device) < frame_lengths[:, None]
        x = upsample_plan(plan[..., :30], f, frame_lengths, plan_lengths)
        x = torch.cat(((x - self.feat_mean) / self.feat_std, self._base_summary(base_phys_v5)), -1)
        h = self.backbone(x, mask=mask, cond=z)
        slow = self.slow_head(h)
        if mask is not None:
            slow = _hold(slow, frame_lengths)
        s = slow.transpose(1, 2).reshape(b * 21, 1, f)
        s = F.conv1d(F.pad(s, (6, 6), mode="replicate"), self.gaussian)
        u = torch.cat((s.view(b, 21, f).transpose(1, 2), self.fast_head(h)), -1)
        u = u * self.live_mask
        return u if mask is None else _hold(u, frame_lengths)

    def physical_controls(self, u, base_phys_v5, body, prop, glot, samples, noise, frame_lengths=None,
                          *, f0_target=None, l_scale=None, retarget_f0=True, is_female=None,
                          base_f0_ref=None, enrolled_f0=None, detach_f0_waveform=False,
                          retarget_f0_clamp=(0.65, 1.55)):
        """samples is the longest 48 kHz clip. Return positional and named solver inputs,
        realized controls and the matching enrolled, zero-residual trust reference.
        """
        lo, hi = validate_retarget_f0_clamp(retarget_f0_clamp)
        n, f, dim = u.shape
        if dim != self.out_dim:
            raise ValueError(f"{self.brain_schema} expects {self.out_dim} controls, got {dim}")
        if (base_phys_v5.shape != (n, f, BASE_PHYS_V5_DIM) or f != (2 * samples + HOP - 1) // HOP
                or noise.shape != (n, 2 * samples, 5)):
            raise ValueError("inconsistent 200 Hz knots and 96 kHz samples")
        if frame_lengths is not None:
            base_phys_v5, u = _hold(base_phys_v5, frame_lengths), _hold(u, frame_lengths)
        female = (body[:, 2] < .95) if is_female is None else is_female
        i = female.long()
        b = unpack_controls_v5(base_phys_v5)
        b["is_female"] = female
        b["jet_pos"], b["jet_level"] = _jet_site(b["jet"])
        b["f0_hz"] = b.pop("f0")
        # Anchor trust to the sidecar lengths and pre-delta enrollment pitch.
        b_ref = dict(b)
        if retarget_f0 and f0_target is not None:
            if base_f0_ref is None:
                voiced = b["voicing"] > .5
                if frame_lengths is not None:
                    voiced &= torch.arange(f, device=u.device) < frame_lengths[:, None]
                count = voiced.sum(1)
                avg = (b["f0_hz"] * voiced).sum(1) / count.clamp_min(1)
                base_f0_ref = torch.where(count > 0, avg, 150.)
            ref = base_f0_ref.clamp_min(1e-6)
            raw_f0 = b["f0_hz"]
            b["f0_hz"] = raw_f0 * (f0_target / ref).clamp(lo, hi)[:, None]
            b_ref["f0_hz"] = (b["f0_hz"] if enrolled_f0 is None else
                              raw_f0 * (enrolled_f0 / ref).clamp(lo, hi)[:, None])
        c = dict(b)
        gain = (.45 * torch.bmm(u[..., :16], self.basis[i].transpose(1, 2)).tanh()).exp()
        for key in ("A", "A_min", "A_vol"):
            a = b[key]
            c[key] = torch.where(a < w.CLOSED, a, (a * gain).clamp_min(w.CLOSED))
        (ph, oral, oq, skew, sharp, f0, voice, abd, av, pressure, *gates,
         shift, level, burst) = u[..., 16:].tanh().unbind(-1)
        for key, delta, cells in (("ph_len", ph, 15), ("or_len", oral, 16)):
            minimum = torch.where(female[:, None], float(cells), 18.) * (w.C * w.H / .97)
            if l_scale is not None:
                # Dynamic lengths override static L and phi in the solver.
                phi, anchor = body[:, 1], self.phi[i]
                ratio = phi / anchor if key == "ph_len" else (1 - phi) / (1 - anchor)
                b[key] = (b[key] * (l_scale * ratio)[:, None]).maximum(minimum)
            c[key] = (b[key] * (.03 * delta).exp()).maximum(minimum)
        c["oq"] = b["oq"] + .06 * oq
        c["skew"] = b["skew"] + .05 * skew
        for key in ("sharp", "closure_sharp"):
            c[key] = b[key] + .1 * sharp
        c["f0_hz"] = b["f0_hz"] * (.25 * f0).exp2()
        c["voicing"] = _convex_residual(b["voicing"], .45 * voice)
        c["v_logit"] = torch.logit(c["voicing"], eps=1e-4)
        c["abduction"] = (b["abduction"] * (.45 * abd).exp()).minimum(b["abduction"].clamp_min(.5))
        opened = (b["A"][..., 18:].amin(-1) > .35) * b["voicing"]
        c["Av"] = b["Av"] * (.5 * av).exp() + .03 * opened * F.relu(av)
        p = (.25 * pressure).exp()
        for key in ("Psub", "dp", "effort_pressure"):
            c[key] = b[key] * p
        if gates:  # v5.2 inherits the immutable open_g from dict(b).
            selected = _convex_residual(b["open_g"].index_select(-1, self.faces),
                                        .45 * torch.stack(gates, -1))
            c["open_g"] = b["open_g"].index_copy(-1, self.faces, selected)
        c["art"] = b["art"].clone()
        c["art"][..., 3] = c["voicing"]
        c["art"][..., 4] = c["abduction"]
        c["art"][..., 7] = _convex_residual(b["art"][..., 7], .35 * burst)
        legacy = body[:, w.BODY_NAMES.index("mix"), None] <= 0
        c["jet_pos"], c["jet_level"], c["jet"] = _move_jet(b, female[:, None], legacy, shift, level)

        # Default voicing command is 1.0. The native feedback pole realizes voicing.
        frame = {key: c[key] for key in SOURCE}
        frame.update(f0_hz=c["f0_hz"].detach() if detach_f0_waveform else c["f0_hz"],
                     sharp=c["closure_sharp"], sonorant=c["son"],
                     vowel_gate=c["vowel"], tail_creak=self.creak[i, None])
        c.update(Ag=None, body=body, xi=noise, prop=prop.detach())
        aux = {k: c[k] for k in AUX}
        aux.update(glot_ctrl=frame, glot_params=glot)
        return tuple(c[k] for k in TRACT_KEYS), aux, c, b_ref


def propagate(q, prop, level):
    return w.radiate_and_propagate_48k(q, prop.detach(), causal_fir=True, dc_block=True,
                                       rust_gain=True, spoken_level=level, use_limiter=True)


class Planner(nn.Module):
    def __init__(self, meta=None, cfg=None, z_bound: float = 0.10, brain_schema: str = BRAIN_SCHEMA_V51):
        super().__init__()
        meta = meta or {}
        self.freeze_deltas = False
        self.encoder = SpeakerAnatomyEncoderV5(meta.get("ref_mean"), meta.get("ref_std"), cfg, z_bound)
        self.brain = DiffMotorBrainV5(cfg=cfg, brain_schema=brain_schema)
        if meta:
            self.brain.set_norm(meta["feat_mean"], meta["feat_std"])

    def set_encoder_frozen(self, frozen: bool):
        self.freeze_deltas = frozen
        self.encoder.set_encoder_frozen(frozen)

    def forward(self, batch):
        voice = self.encoder(batch["ref_mel"], batch["mel_mask"], batch["refs"],
                             is_female=batch["is_female"])
        self.last_z, self.last_l_cm_penalty = voice[6], voice[8]
        u = self.brain(batch["plan"], batch["base_phys"], self.last_z, batch["frames"], batch["plan_lengths"])
        return u, *voice[:6]


def _v51_parameter_ids(planner, optimizer):
    # state_dict follows named_parameters order once persistent buffers are removed.
    buffers = {"encoder.encoder.ref_mean", "encoder.encoder.ref_std",
               "brain.feat_mean", "brain.feat_std", "brain.basis", "brain.gaussian"}
    names = [k for k in planner if k not in buffers]
    groups = optimizer["param_groups"]
    if len(groups) == 1:  # Legacy Planner.parameters(), encoder first.
        order = [names]
    elif len(groups) == 2:
        parts = [g.get("name", default) for g, default in zip(groups, ("brain", "encoder"))]
        if set(parts) != {"brain", "encoder"}:
            raise ValueError("cannot resolve brain/encoder optimizer parameter groups")
        order = [[k for k in names if k.startswith(part + ".")] for part in parts]
    else:
        raise ValueError("expected one legacy or two brain/encoder optimizer groups")
    ids = {}
    for group, keys in zip(groups, order):
        keys = group.get("param_names", keys)
        if len(keys) != len(group["params"]):
            raise ValueError("cannot resolve v5.1 optimizer parameter IDs from planner order")
        ids.update(zip(keys, group["params"]))
    if set(ids) != set(names) or len(set(ids.values())) != len(names):
        raise ValueError("missing or duplicate v5.1 optimizer parameter IDs")
    return ids


def migrate_v51_to_v52_state(state):
    """Replace only the two fast-head tensors and their AdamW moments, preserving step and groups."""
    if state.get("brain_schema", BRAIN_SCHEMA_V51) != BRAIN_SCHEMA_V51:
        raise ValueError("migration requires a brain_v51_32d checkpoint")
    planner = state["planner"].copy()
    keys = ("brain.fast_head.weight", "brain.fast_head.bias")
    weight, bias = (planner[k] for k in keys)
    if weight.ndim != 2 or weight.size(0) != 11 or bias.shape != (11,):
        raise ValueError("expected an 11-row v5.1 fast head")
    rows = list(V52_RETAINED_FAST_ROWS)
    if "optimizer" in state:
        opt = state["optimizer"]
        ids = _v51_parameter_ids(planner, opt)
        slots = opt["state"].copy()
        for key in keys:
            if not slots:  # AdamW initializes lazily at the first update.
                break
            pid = ids[key]
            if pid not in slots:
                raise ValueError(f"cannot resolve optimizer state for {key} (ID {pid})")
            slot = slots[pid].copy()
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in slot:
                    if slot[name].shape != planner[key].shape:
                        raise ValueError(f"incompatible {name} for {key} (ID {pid})")
                    slot[name] = slot[name][rows]
            slots[pid] = slot
        state["optimizer"] = dict(opt, state=slots)
    for key in keys:
        planner[key] = planner[key][rows]
    state.update(planner=planner, brain_schema=BRAIN_SCHEMA_V52)
    return state


def smoothness_loss_v5(u, frame_lengths):
    """First differences of bounded residuals per 10 ms, averaged per utterance."""
    cost = (u.tanh().diff(dim=1) * (HZ / 100)).square().sum(-1) / 32.0
    mask = torch.arange(cost.size(1), device=u.device) < frame_lengths[:, None] - 1
    return ((cost * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()


def parity_test(directory=DIAG, brain_schema=BRAIN_SCHEMA_V51):
    """Compare actual solver arguments (including the packed source) to rung2c."""
    encoder = SpeakerAnatomyEncoderV5()
    brain = DiffMotorBrainV5(brain_schema=brain_schema)
    cases = []
    for row, profile, trace in diag_traces(directory):
        c = prepare_controls(trace, profile)
        bp = torch.from_numpy(pack_controls_v5(c))[None]
        n = len(trace[3])
        body, prop, glot, _ = encoder.profile_anchors(row["body"])
        noise = make_noise_v4([row["id"]], [n], 42, "cpu")
        def inputs(u):
            return brain.physical_controls(u, bp, body[None], prop[None], glot[None], n, noise)
        u = torch.zeros(1, bp.size(1), brain.out_dim)
        args, aux, pred, base = inputs(u)
        assert args[4] is None and args[7] is noise
        got = {**pred, **dict(zip(TRACT_KEYS, args)), **aux}
        frame = {k: c[k] for k in SOURCE}
        frame.update(f0_hz=c["f0"], sharp=c["closure_sharp"], sonorant=c["son"],
                     vowel_gate=c["vowel"], tail_creak=profile["tail_creak"])
        gc, gp = w._glot_inputs(c["A"][None], None, frame, profile["glottis"])
        actual = w._glot_inputs(args[0], None, aux["glot_ctrl"], aux["glot_params"])
        pairs = [(got["f0_hz" if k == "f0" else k][0], torch.as_tensor(a).float()) for k, a in c.items()]
        pairs += [(v, torch.tensor(x.copy(), dtype=torch.float32)) for v, x in zip(actual, (gc, gp))]
        pairs += [(args[5][0], torch.tensor([profile["body"][k] for k in w.BODY_NAMES]))]
        err = max((v - ref).abs().max().item() for v, ref in pairs)
        assert err <= 1e-6 and torch.all(actual[0][..., w.GLOT_FRAME_NAMES.index("voicing")] == 1)
        moved = inputs(torch.full_like(u, 2.))[2]
        seals = 0
        for key in ("A", "A_min", "A_vol"):
            mask = base[key] < w.CLOSED
            assert torch.equal(moved[key][mask], base[key][mask])
            seals += int(mask.sum())
        assert seals and not moved["jet"][..., 17].any()
        print(f"{row['id']} rung2c u=0 max_abs={err:g} seals={seals} PASS")
        cases.append((row, bp[0], trace[3]))
    # Exercise non-neutral learned codes and the actual propagation graph.
    with torch.no_grad():
        encoder.encoder.head.bias.fill_(.5)
    sex = torch.tensor([False, True])
    mel = torch.zeros(2, 3, 8, 80)
    body, prop, _, _, _, level, *_ = encoder(mel, torch.ones(2, 3, 8, dtype=torch.bool),
                                             torch.zeros(2, 3, 162), is_female=sex)
    assert torch.equal(prop, encoder.prop) and not prop.requires_grad and body.requires_grad
    probe = prop.clone().requires_grad_()
    q = torch.randn(2, 4096, requires_grad=True)
    propagate(q, probe, level).square().mean().backward()
    assert probe.grad is None and encoder.prop.grad is None and torch.isfinite(q.grad).all() and q.grad.abs().sum()
    print("frozen Route A EQ PASS dL/dprop=0 (disconnected), dL/dQ finite and nonzero")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=DIAG)
    parser.add_argument("--test", "--self-test", action="store_true")
    torch.set_num_threads(2)
    parity_test(parser.parse_args().trace_dir)
