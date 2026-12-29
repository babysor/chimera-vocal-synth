#!/usr/bin/env python3
"""D1 audio-conditioned ceiling probe for the 200 Hz Route A planner.

The target WavLM pass supplies both conditioning and the frozen loss reference.
Only the subsequent render pass needs a waveform Jacobian. All trainable
modules terminate at the motor or static profile controls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import datetime
import inspect
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import NamedTuple
import warnings

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pad_sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from . import brain_v7 as v7
from . import loss_v7 as guards
from . import pack_gt_realf0_ref_bundle as gt
from . import train_v7 as train
from .pack_d1_teacher_bundle import atomic_save

v4 = guards.v4
SR, HOP = guards.FS, guards.HOP
WEIGHTS = dict(abs_mel=.60, abs_mrstft=.35, abs_wavlm=4., L_4band=.40,
               L_hb=.40, L_low=.15, silence=1., sub50=.05, phys=.03, smooth=.005)
EXTRA_LOSSES = dict(voiced_period="voiced_period_weight", L_vowel="vowel_weight",
                    L_event="event_weight", pitch="pitch_weight")
MOTOR_DEFAULTS = dict(tract_len_radius=.03, contact_bias=6.5, enable_ref_encoder=False,
                      ref_static_mode="none")
PITCH_KEYS = ("f0", "voiced", "pitch_valid")


def add_motor_args(p):
    p.add_argument("--tract-len-radius", type=float)
    p.add_argument("--contact-bias", type=float)
    p.add_argument("--enable-ref-encoder", action="store_true")
    p.add_argument("--ref-static-mode", choices=("none", "bounded"))
    p.add_argument("--eval-ref-bundle", type=Path, help="disjoint enrollment bank for panel queries")
    p.set_defaults(**MOTOR_DEFAULTS)


def motor_options(args):
    return {k: getattr(args, k, v) for k, v in MOTOR_DEFAULTS.items()}


def motor_bounds(options, profile_mode):
    bounds = v7.BOUNDS_FULL if profile_mode == "full" else v7.BOUNDS
    if options == MOTOR_DEFAULTS:
        return bounds
    return dict(bounds, tract_len_radius=options["tract_len_radius"],
                contact_bias=options["contact_bias"], centered_seals=options["contact_bias"] < 6.5)


def _mel_bank(n):
    """V7's unit-sum HTK triangles from 50 to 16000 Hz at each FFT size."""
    edges = 700 * (np.geomspace(1 + 50 / 700, 1 + 16000 / 700, 82) - 1)
    freq = np.fft.rfftfreq(n, 1 / SR)[:, None]
    ramp = (freq - edges[:-1]) / np.diff(edges)
    bank = np.minimum(ramp[:, :-1], 1 - ramp[:, 1:]).clip(min=0)
    # At 512 points some low-frequency triangles contain no bin centers.
    return torch.tensor(bank / np.maximum(bank.sum(0), 1e-12), dtype=torch.float32)


class SpeechFeatures(NamedTuple):
    states: tuple[torch.Tensor, ...]
    lengths: tuple[int, ...]

    def conditioning(self):
        return tuple(self.states[i] for i in (3, 6, 9))


def _wavlm_lengths(sizes, width):
    if min(sizes) == max(sizes):
        return (width,) * len(sizes)
    # WavLM-base-plus has a 400-sample receptive field, stride 320 at 16 kHz.
    lengths = tuple(((n + 2) // 3 - 400) // 320 + 1 for n in sizes)
    if min(lengths) < 1 or max(lengths) != width:
        raise ValueError("WavLM frame count disagrees with native sample lengths")
    return lengths


def _interpolate(features, lengths, frames, *, native=False):
    """Interpolate native 50 Hz frames, keeping batch padding out of the time map."""
    if native:
        # WavLM centers are 199.5 + 320*j at 16 kHz. Knot k is sample 80*k.
        device = features.device
        k = torch.arange(max(frames), device=device)
        pos = ((80 * k - 199.5) / 320).clamp_min(0.)
        row = torch.arange(len(frames), device=device)[:, None]
        last = torch.as_tensor(lengths, device=device)[:, None] - 1
        left = pos.long().minimum(last)
        right = (left + 1).minimum(last)
        out = torch.lerp(features[row, left], features[row, right], pos.frac().to(features)[..., None])
        valid = k < torch.as_tensor(frames, device=device)[:, None]
        return out.masked_fill(~valid[..., None], 0.)

    def resize(x, n):
        return F.interpolate(x.transpose(1, 2), size=n, mode="linear",
                             align_corners=False).transpose(1, 2)

    if len(set(frames)) == len(set(lengths)) == 1:
        return resize(features[:, :lengths[0]], frames[0])
    rows = [resize(x[None, :t], f)[0] for x, t, f in zip(features, lengths, frames, strict=True)]
    return pad_sequence(rows, batch_first=True)


class AudioTeacherPlannerV7(nn.Module):
    """Condition a fresh stage-2 motor brain on the target, before phonation."""

    def __init__(self, meta=None, *, ckpt_every=64, profile_mode="legacy", dyn6_mode="legacy", dropout=0.,
                 audio_dropout=0., audio_noise_std=0., include_energy=False, shortcut_gain=1.,
                 native_wavlm_interp=False, tract_len_radius=.03, contact_bias=6.5,
                 enable_ref_encoder=False, ref_static_mode="none"):
        super().__init__()
        self.planner = v7.PlannerV7(meta=meta, stage=2, grad_checkpoint=False,
                                    profile_mode=profile_mode, dyn6_mode=dyn6_mode, dropout=dropout,
                                    tract_len_radius=tract_len_radius, contact_bias=contact_bias,
                                    enable_ref_encoder=enable_ref_encoder, ref_static_mode=ref_static_mode)
        self.audio_dropout, self.audio_noise_std = audio_dropout, audio_noise_std
        self.include_energy, self.shortcut_gain = include_energy, shortcut_gain
        self.native_wavlm_interp = native_wavlm_interp
        if self.planner.cfg.get("disable_cavity") is not True:
            raise ValueError("TeacherEnc requires Route A with disable_cavity=true")
        self.tract = v7.UnifiedTract(tile=ckpt_every, noise_scale=1.732)
        self.register_buffer("mel_bank", _mel_bank(1024), persistent=False)
        self.register_buffer("window", torch.hann_window(1024), persistent=False)
        self.mel_ln = nn.LayerNorm(80, elementwise_affine=False)
        self.wavlm_ln = nn.LayerNorm(768, elementwise_affine=False)
        # The private planner's modality slot is added to motor_proj before the
        # Conformer. V7 detaches the slot input, so put the trainable projection
        # *inside* it. This also includes both linears in V7's motor optimizer.
        self.brain.text_norm = nn.Identity()
        self.brain.text_proj = nn.Sequential(nn.Linear(848 + int(include_energy), 256),
                                             nn.SiLU(), nn.Linear(256, 256))
        for layer in self.audio_proj:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=.02)
                nn.init.zeros_(layer.bias)
        self.initial_proj = copy.deepcopy(self.audio_proj).requires_grad_(False)

    @property
    def brain(self):
        return self.planner.brain

    @property
    def audio_proj(self):
        return self.brain.text_proj

    @torch.no_grad()
    def audio_input(self, target_wav, layers, sizes, lengths):
        if target_wav.shape != (len(sizes), max(sizes)) or len(layers) != 3:
            raise ValueError("expected 48 kHz [B,T] targets and WavLM layers 3, 6, 9")
        frames = [(n + HOP - 1) // HOP for n in sizes]
        x = target_wav
        if min(sizes) != max(sizes):
            x = x.masked_fill(~guards._knots(lengths, x.size(1)), 0.)
        # Center windows at 0, 240, ... strictly before the acoustic endpoint.
        # The asymmetric right boundary avoids an extra frame when T % 240 == 0.
        mag = v4.v2._stft(F.pad(x, (512, 511)), self.window, HOP)
        power = mag.square()
        mel = self.mel_ln((power @ self.mel_bank + 1e-5).log())
        hidden = (layers[0] + layers[1] + layers[2]) / 3
        counts = _wavlm_lengths(sizes, hidden.size(1))
        speech = self.wavlm_ln(_interpolate(hidden, counts, frames, native=self.native_wavlm_interp))
        if self.include_energy:
            energy = ((power.sum(-1, keepdim=True) + 1e-8).log() + 4.) / 4.
            return torch.cat((mel, speech, energy.clamp(-4., 4.)), -1)
        return torch.cat((mel, speech), -1)

    def motor(self, batch, target_wav, layers, *, z=None):
        """Consume just the shared target (L3, L6, L9) tuple."""
        bp, frames = batch["base_phys"], batch["frames"]
        audio = self.audio_input(target_wav, layers, batch["sizes"], batch["lengths"])
        if self.training and self.audio_noise_std > 0:
            audio = audio + torch.randn_like(audio) * self.audio_noise_std
        if self.training and self.audio_dropout > 0:
            audio = F.dropout(audio, p=self.audio_dropout, training=True)
        if z is None:
            z = self.brain.speaker_code(batch)
        # Subtract the identical frozen pool before scaling or holding the
        # shortcut. This preserves bit-exact cancellation at any gain.
        anchor = F.adaptive_avg_pool1d(self.initial_proj(audio), len(v7.SOURCE_EVENTS))
        return self.brain(batch["plan"], bp, z, frames, batch["plan_lengths"],
                          is_female=batch["is_female"], text=audio,
                          source_anchor=anchor, shortcut_gain=self.shortcut_gain)

    def forward(self, batch, target_wav, layers):
        z = self.brain.speaker_code(batch)
        u = self.motor(batch, target_wav, layers, z=z)
        female = batch["is_female"]
        idx = female.long()
        inputs, _, controls, base = self.brain.physical_controls(
            u, batch["base_phys"], self.brain.body_profile.anchors[idx], None, None,
            max(batch["sizes"]), batch["noise"], batch["frames"], is_female=female,
            detach_f0_waveform=True, jet_eligible=batch.get("jet_eligible"), z=z)
        q, ag, _, stats = self.tract(*inputs)
        controls.update(q=q, ag=ag, stats=stats)
        y = v7.propagate(q, controls["prop"], self.planner.level[idx])
        valid = guards._knots(batch["lengths"], y.shape[1])
        return y.masked_fill(~valid, 0.), controls, base, u


def _score_mean(cost, valid, per_clip):
    if per_clip:
        return cost.masked_fill(~valid, 0.).sum(1) / valid.sum(1).clamp_min(1)
    return guards._mean(cost, valid)


def _wavlm_active_mask(batch, base, width):
    """True for WavLM frames not fully inside a quiet (Psub==0, rms<=2e-3) pause."""
    pcm = batch["pcm"].detach()
    bsz, f_len = base["Psub"].shape
    j = torch.arange(width, device=pcm.device)
    k0 = (4 * j).clamp_max(f_len - 1)
    k1 = (4 * j + 5).clamp_max(f_len - 1)
    quiet_psub = ~v4._any_knots(
        base["Psub"].detach() != 0,
        k0[None].expand(bsz, -1),
        (k1 + 1)[None].expand(bsz, -1),
    )
    need = (width - 1) * 960 + 1200
    padded = F.pad(pcm, (0, need - pcm.size(1))) if pcm.size(1) < need else pcm
    win = padded.unfold(1, 1200, 960)[:, :width]
    quiet_target = win.square().mean(-1) <= (2e-3) ** 2
    return ~(quiet_psub & quiet_target)


def _voiced_period(clean_x, clean_y, batch, controls, base, counts, rms):
    """40 ms complete windows, centered at j+2 on the 100 Hz label clock."""
    win, hop = v4.v2.WINDOW, v4.v2.HOP
    wx = clean_x.detach().float().unfold(1, win, hop)
    wy = clean_y.float().unfold(1, win, hop)
    span = slice(2, 2 + wy.size(1))
    fx = batch.get("f0", base["f0_hz"][:, ::2])[:, span].detach().float()
    fy = controls["f0_hz"][:, ::2][:, span].detach().float()
    def lag(f):
        return (SR / f.clamp(55., 420.)).round().long().clamp(115, 872)

    rho = v4.v2._periodicity(wx, lag(fx)).detach()
    predicted = v4.v2._periodicity(wy, lag(fy))
    complete = guards._knots((batch["lengths"] - win) // hop + 1, wy.size(1))
    fields = dict(base_phys=base, frames=batch["frames"], control_hz=200)
    quiet = v4._silence(fields, complete, win, hop, counts, rms)
    voiced = (fx > 55.) & torch.isfinite(fx)
    if "voiced" in batch:
        voiced &= batch["voiced"][:, span] & batch["pitch_valid"][:, span]
    else:
        voiced &= base["voicing"][:, ::2][:, span] > .5
    support = v4.v3._grain_mask(voiced, rho, counts) & torch.isfinite(rho)
    support &= complete & ~quiet & (fy > 55.) & torch.isfinite(fy)
    support &= base["voicing"][:, ::2][:, span] > .5
    return v4.v2._mean(F.relu(rho - predicted - .05), support)


class LossTeacherD1(nn.Module):
    """Absolute D1 reconstruction. No temporal centering of any acoustic features."""

    def __init__(self, wavlm=None):
        super().__init__()
        if wavlm is None:
            os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[3] / ".cache/hf"))
            from transformers import AutoModel
            wavlm = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
        self.wavlm = wavlm.requires_grad_(False).eval()
        self.register_buffer("sinc", v4.v2._kaiser(), persistent=False)
        for n in v4.v2.FFTS:
            self.register_buffer(f"hann{n}", torch.hann_window(n), persistent=False)
            self.register_buffer(f"freq{n}", torch.arange(n // 2 + 1) * (SR / n), persistent=False)
            if n >= 512:
                self.register_buffer(f"mel{n}", _mel_bank(n), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()
        return self

    def _features(self, wav, sizes):
        lo, hi = min(sizes), max(sizes)
        if lo < 2048 or wav.shape != (len(sizes), hi):
            raise ValueError("expected [B,T] 48 kHz waveforms with complete 2048-sample windows")
        if lo == hi:
            states = self._native_states(wav)
            return SpeechFeatures(states, (states[0].size(1),) * len(sizes))

        # The CNN's temporal GroupNorm runs before WavLM sees an attention
        # mask. Group before decimation and pad only the resulting states.
        groups = {}
        for i, n in enumerate(sizes):
            groups.setdefault(n, []).append(i)
        rows = [None] * len(sizes)
        for n, indices in groups.items():
            states = self._native_states(wav[indices, :n])
            for i, features in zip(indices, zip(*states), strict=True):
                rows[i] = features
        lengths = tuple(len(row[0]) for row in rows)
        return SpeechFeatures(tuple(pad_sequence(layer, batch_first=True) for layer in zip(*rows)), lengths)

    def _native_states(self, wav):
        # Match the project WavLM input convention: delay-compensated Kaiser
        # decimation, then normalize each native 16 kHz waveform before the CNN.
        x = F.conv1d(wav[:, None], self.sinc, stride=3, padding=127).squeeze(1)
        std, mean = torch.std_mean(x, dim=1, keepdim=True)
        x = (x - mean) / std.clamp_min(1e-6)
        states = self.wavlm(x, output_hidden_states=True).hidden_states
        if states is None or len(states) != 13 or states[0].shape[-1] != 768:
            raise ValueError("expected WavLM-base-plus embedding and all 12 hidden layers")
        return tuple(states)

    @torch.no_grad()
    def target_features(self, target_wav, sizes):
        return self._features(target_wav, sizes)

    def abs_wavlm(self, y, sizes, target, *, per_clip=False, active_mask=None):
        # Parameters stay frozen, but the render needs gradients through WavLM.
        pred = self._features(y, sizes)
        if target.lengths != pred.lengths or target.states[0].shape != pred.states[0].shape:
            raise ValueError("WavLM reconstruction must be frame-locked")
        valid = guards._knots(torch.as_tensor(pred.lengths, device=y.device), pred.states[0].size(1))
        if active_mask is not None:
            valid = valid & active_mask
        total = y.new_zeros(())
        for start, weight in ((1, .30), (5, .40), (9, .30)):
            errors = []
            for i in range(start, start + 4):
                p, t = pred.states[i], target.states[i].detach()
                errors.append(1 - F.cosine_similarity(p, t, dim=-1) + (p - t).abs().mean(-1))
            total = total + weight * _score_mean(torch.stack(errors).mean(0), valid, per_clip)
        return total

    def _spectral(self, y, batch, base, *, mel_only=False, target_sr=None, per_clip=False,
                  weights=WEIGHTS, controls=None, mask_quiet_losses=False):
        x, sizes, lengths = batch["pcm"].detach(), batch["sizes"], batch["lengths"]
        if y.shape != x.shape or y.shape != (len(sizes), max(sizes)) or min(sizes) < 2048:
            raise ValueError("inconsistent 48 kHz D1 pair or incomplete analysis windows")
        fields = dict(base_phys=base, frames=batch["frames"], control_hz=200)
        counts = (lengths - 2048) // 512 + 1
        # Storage and all analysis clocks stay at 48 kHz. Only the supported
        # frequency bins depend on the synthesis source.
        if target_sr is None and not batch.get("full_band", False):
            target_sr = batch.get("target_sr")
        cutoff = (lengths.new_full((len(y),), SR // 2) if target_sr is None
                  else v4._rates(target_sr, len(y), y.device))
        events = []
        if not mel_only:
            clean_y, clean_x, low = v4._clean_pair(y, x, sizes, cutoff)
            terms = dict(sub50=.5 * torch.log1p(low / 1e-6).mean())
            if weights.get("L_event", 0.):
                _, _, stop, release = guards._event_labels(fields, base)
            if weights.get("L_vowel", 0.):
                vowel = F.max_pool1d((base["vowel"] > .5).float()[:, None], 9,
                                     stride=1, padding=4).squeeze(1).bool()
        mel, mr, high = [], [], []
        for n in reversed(v4.v2.FFTS):
            if mel_only and n == 256:
                break
            hop, win = n // 4, getattr(self, f"hann{n}")
            my, mx = (v4.v2._stft(z, win, hop) for z in (y, x))
            keep = v4._bins(n, cutoff)
            if target_sr is not None:
                my, mx = (m.masked_fill(~keep[:, None], 0.) for m in (my, mx))
            if n == 2048:
                raw = mx.square()
                k150 = math.ceil(150 * n / SR)
                rms = ((2 * raw[..., k150:-1].sum(-1) + raw[..., -1]) / (n * 768)).sqrt()
            valid = guards._knots((lengths - n) // hop + 1, my.size(1))
            window = v4._knot_window(fields, valid, n, hop)
            active = valid & ~v4._silence(fields, valid, n, hop, counts, rms, window)
            if n >= 512:
                bank = getattr(self, f"mel{n}")
                ly, lx = ((m.square() @ bank + 1e-5).log() for m in (my, mx))
                diff = ly - lx
                cost = diff.abs() + .25 * diff.square()
                if target_sr is None:
                    cost = cost.mean(-1)
                else:
                    supported = (keep.to(bank.dtype) @ bank > 0) | keep[:, -1:]
                    cost = v4._mean_bins(cost, supported)
                mel.append(_score_mean(cost, active, per_clip))
            if mel_only:
                continue
            log_err = ((my + 1e-5).log() - (mx + 1e-5).log()).abs()
            cost = log_err + (my - mx).abs()
            mr.append(guards._mean(cost.mean(-1) if target_sr is None else v4._mean_bins(cost, keep),
                                   active if mask_quiet_losses else valid))

            # Only the V7 guards see the original zero-phase analysis filter.
            if n == 1024 and not weights.get("L_vowel", 0.):
                continue
            py, px = (v4.v2._stft(z, win, hop).square() for z in (clean_y, clean_x))
            freq = getattr(self, f"freq{n}")
            if n >= 1024 or weights.get("L_event", 0.):
                centers = window[0] + n // 2
                knots = ((centers + HOP // 2) // HOP).clamp_max(base["voicing"].size(1) - 1)
            if n in (256, 512):
                high.append(guards._high_band(py, px, keep, active, freq)[0])
                if weights.get("L_event", 0.):
                    around = guards._release_window(release, centers)
                    py, px = (p.masked_fill(~keep[:, None], 0.) for p in (py, px))
                    events.append(guards._event_loss(py, px, freq, valid, stop[:, knots], around))
            elif n == 1024:
                terms["L_vowel"] = guards._vowel_loss(py, px, freq, active & vowel[:, knots])
            else:
                terms["L_4band"], energy = guards._four_band(py, px, keep, active, freq)
                terms.update(energy)
                # Ordinary rows have Rust voicing, no recorded pitch annotations.
                voiced = active & (base["voicing"][:, knots] > .5)
                py_low = py.masked_fill(~keep[:, None], 0.) if target_sr is not None else py
                px_low = px.masked_fill(~keep[:, None], 0.) if target_sr is not None else px
                ey, ex = (guards._log_power(p[..., :math.ceil(300 * n / SR)].sum(-1))
                          for p in (py_low, px_low))
                ry, rx = ey - guards._log_power(py_low.sum(-1)), ex - guards._log_power(px_low.sum(-1))
                terms["L_low"] = guards._mean((ry - rx).abs() + .25 * (ey - ex).abs(), voiced)
        if mel_only:
            return {"abs_mel": torch.stack(mel).mean(0) if per_clip else torch.stack(mel).mean()}
        if events:
            terms["L_event"] = torch.stack(events).mean()
        if weights.get("voiced_period", 0.):
            terms["voiced_period"] = _voiced_period(clean_x, clean_y, batch, controls, base, counts, rms)
        terms.update(abs_mel=torch.stack(mel).mean(), abs_mrstft=torch.stack(mr).mean(),
                     L_hb=torch.stack(high).mean())
        return terms

    def forward(self, y, batch, controls, base, u, target, profiles=(), *, target_sr=None,
                phys_mode="legacy", static_biases=(), utt_band_weight=0., weights=WEIGHTS,
                silence_floor=1e-10, mask_quiet_losses=False):
        terms = self._spectral(y, batch, base, target_sr=target_sr, weights=weights,
                               controls=controls, mask_quiet_losses=mask_quiet_losses)
        if weights.get("pitch", 0.):
            if not all(k in batch for k in PITCH_KEYS):
                raise ValueError("--pitch-weight requires measured 100 Hz f0, voiced and pitch_valid")
            labels = {k: batch[k].detach() for k in (*PITCH_KEYS, "frames")}
            terms["pitch"], _ = guards._source_terms(labels, controls, base)
        wavlm_active = (_wavlm_active_mask(batch, base, target.states[0].size(1))
                        if mask_quiet_losses else None)
        terms["abs_wavlm"] = self.abs_wavlm(y, batch["sizes"], target, active_mask=wavlm_active)
        quiet = guards.settled_silence(y, base["Psub"], batch["lengths"], target=batch["pcm"],
                                       floor=silence_floor)
        terms["silence"] = quiet["loss"]
        terms["phys"] = guards.physical_trust_region_loss(controls, base, batch["frames"], profiles,
                                                         phys_mode=phys_mode, static_biases=static_biases)
        terms["smooth"] = guards.smoothness_loss_v7(
            u, batch["frames"], is_female=batch["is_female"], controls=controls)
        terms["loss"] = sum(terms[key] * weights[key] for key in WEIGHTS)
        for key in EXTRA_LOSSES:
            if weights.get(key, 0.):
                terms["loss"] = terms["loss"] + weights[key] * terms[key]
        if utt_band_weight > 0:
            if target_sr is None:
                target_sr = batch.get("target_sr", SR)
            terms["L_utt_band"] = guards.utterance_band_ratio_loss(
                y, batch["pcm"], batch["sizes"], target_sr)
            terms["loss"] = terms["loss"] + utt_band_weight * terms["L_utt_band"]
        return terms, quiet


def _validate_ref_bank(data):
    count = len(data["ids"])
    for key in ("caches", "speaker_ids", "texts", "is_female", "ref_mel"):
        if not count or len(data.get(key, ())) != count:
            raise ValueError(f"enrollment requires one {key} entry per clip")
    for key in ("ref_stats", "ref_f0_hz", "recording_keys"):
        if key in data and len(data[key]) != count:
            raise ValueError(f"inconsistent {key} count")
    for i, mel in enumerate(data["ref_mel"]):
        if (not torch.is_tensor(mel) or mel.ndim != 2 or mel.shape[1] != 80 or not len(mel)
                or ("ref_stats" in data and getattr(data["ref_stats"][i], "shape", None) != (162,))):
            raise ValueError(f"{data['ids'][i]}: empty or malformed reference clip or statistics")


def _ref_batch(data, groups):
    """Exactly three whole, unaugmented clips in manifest order for each query."""
    mel, mask = train.t.pad_mels([[data["ref_mel"][j] for j in group] for group in groups])
    batch = dict(ref_mel=mel, ref_mel_mask=mask,
                 ref_ids=[tuple(data["ids"][j] for j in group) for group in groups])
    if "ref_stats" in data:
        stats = [data["ref_stats"][j] for g in groups for j in g]
        batch["ref_stats"] = torch.stack(stats).view(len(groups), 3, 162).float()
    return batch


def load_bundle(path, *, enable_ref_encoder=False, seed=42):
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    count = len(data["ids"])
    keys = ("caches", "texts", "is_female", "ordinary_samples", "plan", "base_phys", "wav")
    if not count or any(len(data[k]) != count for k in keys):
        raise ValueError("empty or inconsistent D1 bundle")
    has_pitch = any(k + "_100hz" in data for k in PITCH_KEYS)
    if has_pitch and any(len(data.get(k + "_100hz", ())) != count for k in PITCH_KEYS):
        raise ValueError("expected aligned f0_100hz, voiced_100hz and pitch_valid_100hz")
    for key in ("speaker_ids", "ref_f0_hz"):
        if key in data and len(data[key]) != count:
            raise ValueError(f"inconsistent {key} count")
    if enable_ref_encoder:
        _validate_ref_bank(data)
        data["_ref_indices"] = gt.enrollment_indices(data, seed)
    else:
        data.pop("_ref_indices", None)
    aligned = data.get("bundle_schema") == gt.SCHEMA
    if aligned and not has_pitch:
        raise ValueError("real-F0 bundles require the original 100 Hz labels")
    input_dtype = torch.float32 if aligned else torch.half
    pcm_dtypes = (torch.int16, torch.float32) if aligned else (torch.int16,)
    if "target_sr" in data:
        rates = torch.as_tensor(data["target_sr"])
        if rates.shape != (count,):
            raise ValueError("expected one target_sr per bundle clip")
        v4._rates(rates, count, "cpu")
        data["target_sr"] = rates
    else:
        data["target_sr"] = torch.full((count,), SR)
    for i, n in enumerate(data["ordinary_samples"]):
        plan, bp, wav = (data[k][i] for k in ("plan", "base_phys", "wav"))
        expected = (n + 479) // 480
        if (n < 2048 or wav.shape != (n,) or wav.dtype not in pcm_dtypes
                or bp.shape != ((n + HOP - 1) // HOP, v7.v5.BASE_PHYS_V5_DIM)
                or plan.shape[1:] != (30,) or plan.dtype != input_dtype or bp.dtype != input_dtype
                or not (len(plan) == expected or (not aligned and n % 480 == 0 and len(plan) == expected + 1))):
            raise ValueError(f"invalid D1 clip or incomplete analysis window for {data['ids'][i]}")
        if has_pitch:
            f0, voiced, valid = (data[k + "_100hz"][i] for k in PITCH_KEYS)
            if (any(x.shape != (expected,) for x in (f0, voiced, valid))
                    or voiced.dtype != torch.bool or valid.dtype != torch.bool):
                raise ValueError(f"{data['ids'][i]}: invalid pitch labels")
    return data


def training_bundle(args):
    enabled = getattr(args, "enable_ref_encoder", False)
    seed = getattr(args, "seed", 42)
    data = load_bundle(args.bundle, enable_ref_encoder=enabled, seed=seed)
    if data.get("bundle_schema") == gt.SCHEMA:
        args.bundle_schema, args.bundle_id = gt.SCHEMA, data["bundle_id"]
    if getattr(args, "pitch_weight", 0.) and "f0_100hz" not in data and not getattr(args, "pitch_sidecar", None):
        raise ValueError("--pitch-weight requires measured 100 Hz labels in --bundle")
    if enabled:
        # Persist the actual query -> reference IDs, including the corpus namespace.
        ids = data["ids"]
        args.enrollment = dict(seed=seed, bundle_id=data.get("bundle_id", str(args.bundle)),
                               size=Path(args.bundle).stat().st_size,
                               rows=tuple((data["caches"][i], str(data["speaker_ids"][i]), ids[i],
                                           *(ids[j] for j in group))
                                          for i, group in enumerate(data["_ref_indices"])))
    target_m = float(getattr(args, "target_rms_male", 0.))
    target_f = float(getattr(args, "target_rms_female", 0.))
    if target_m > 0. or target_f > 0.:
        scales = []
        for wav, female in zip(data["wav"], data["is_female"]):
            target = target_f if female else target_m
            if target > 0.:
                w = wav.float() / 32768. if wav.dtype == torch.int16 else wav.float()
                rms = max(float(w.square().mean().sqrt()), 1e-6)
                scales.append(target / rms)
            else:
                scales.append(1.0)
        data["_wav_scale"] = scales
    return data


def _crop_rates(data, indices):
    if "target_sr" not in data:
        return torch.full((len(indices),), SR)
    return torch.as_tensor(data["target_sr"])[list(indices)]


def crop_batch(data, indices, crop_frames, rng, *, with_text=False, text_cache=None, ref_seed=None):
    """Sample 100 Hz boundaries, preserving partial last knots and interpolation endpoints."""
    plans, sidecars, waves, words = [], [], [], []
    pitch = {k: [] for k in PITCH_KEYS} if "f0_100hz" in data else {}
    if with_text:
        from . import text_features
        timings = data.get("plan_word_timings")
    for i in indices:
        bp = data["base_phys"][i]
        left = 2 * rng.randint(0, max(0, len(bp) - crop_frames) // 2)
        bp = bp[left:left + crop_frames]
        start = left // 2
        # The last odd 200 Hz knot can use the next 100 Hz endpoint.
        plans.append(data["plan"][i][start:start + len(bp) // 2 + 1])
        sidecars.append(bp)
        waves.append(data["wav"][i][left * HOP:(left + len(bp)) * HOP])
        for k, rows in pitch.items():
            rows.append(data[k + "_100hz"][i][start:start + (len(bp) + 1) // 2])
        if with_text:
            uid = data["ids"][i]
            spans = timings[i] if timings is not None else None
            features = (text_cache[uid] if spans is not None and text_cache is not None
                        and uid in text_cache.features else None)
            words.append(text_features.align_words(features, spans, len(bp), start=left, clock=1))
    sizes = [len(w) for w in waves]
    lengths = torch.tensor(sizes)
    batch = dict(ids=[data["ids"][i] for i in indices], sizes=sizes, lengths=lengths,
                target_sr=_crop_rates(data, indices),
                frames=(lengths + HOP - 1) // HOP,
                is_female=torch.tensor([data["is_female"][i] for i in indices]),
                plan_lengths=torch.tensor([len(x) for x in plans]),
                plan=pad_sequence(plans, batch_first=True),
                base_phys=pad_sequence(sidecars, batch_first=True),
                pcm=pad_sequence(waves, batch_first=True))
    for k, rows in pitch.items():
        batch[k] = pad_sequence(rows, batch_first=True)
    if with_text:
        batch["text_features"] = pad_sequence(words, batch_first=True).detach().float()
    if "speaker_ids" in data:
        batch["speaker_ids"] = [data["speaker_ids"][i] for i in indices]
    if "ref_f0_hz" in data:
        batch["ref_f0_hz"] = torch.tensor([data["ref_f0_hz"][i] for i in indices])
    if "_wav_scale" in data:
        batch["wav_scale"] = torch.tensor([data["_wav_scale"][i] for i in indices], dtype=torch.float32)
    groups = data.get("_ref_indices")
    if ref_seed is not None:
        # Direct in-memory callers can opt in without a serialized bundle.
        _validate_ref_bank(data)
        groups = gt.enrollment_indices(data, ref_seed)
    if groups is not None:
        batch.update(_ref_batch(data, [groups[i] for i in indices]))
    return batch


def to_device(host, device, seed):
    batch = train.t.to_device(host, device, seed)
    # Keep full-band D1 on its original reductions without synchronizing CUDA.
    if "target_sr" in host:
        batch["full_band"] = bool((torch.as_tensor(host["target_sr"]) == SR).all())
    return float_inputs(batch)


def float_inputs(batch):
    for k in ("plan", "base_phys"):
        batch[k] = batch[k].float()
    if "ref_mel" in batch:
        batch["ref_mel"] = batch["ref_mel"].float()
    if batch["pcm"].dtype == torch.int16:
        batch["pcm"] = batch["pcm"].float().div_(32768.)
    if "wav_scale" in batch:
        batch["pcm"] = batch["pcm"] * batch["wav_scale"][:, None].to(batch["pcm"].dtype)
    return batch


def _raw(model):
    return model.module if isinstance(model, DDP) else model


def eval_enrollment(args, data, items):
    """Read a separate flat bank, keyed by query ID or body, never by training index."""
    if not getattr(args, "enable_ref_encoder", False):
        return None
    path = getattr(args, "eval_ref_bundle", None)
    if not path or not Path(path).is_file():
        raise ValueError("--enable-ref-encoder requires a disjoint --eval-ref-bundle for evaluation")
    bank = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    _validate_ref_bank(bank)
    by_id = {uid: j for j, uid in enumerate(bank["ids"])}
    if len(by_id) != len(bank["ids"]):
        raise ValueError("duplicate eval enrollment IDs")
    blocked = gt.blocked_panel_rows() + items
    texts = {gt.text_key(r["text"]) for r in blocked}
    texts.update(map(gt.text_key, data["texts"]))
    recordings = set().union(*(gt.recording_keys(r) for r in blocked))
    for i in range(len(data["ids"])):
        recordings.update(gt.source_keys(data, i))
    mapping, groups = bank.get("query_ref_ids", {}), {}
    for row in items:
        uid, body = row["id"], row["body"]
        selected = mapping.get(uid, mapping.get(body))
        if selected is None:
            selected = [key for key, j in by_id.items() if bank["is_female"][j] == (body == "female")]
        if len(selected) != 3 or any(key not in by_id for key in selected):
            raise ValueError(f"{uid}: supply 3 explicit reference IDs in --eval-ref-bundle query_ref_ids")
        group = tuple(by_id[key] for key in selected)
        speakers = {(bank["caches"][j], str(bank["speaker_ids"][j])) for j in group}
        if (len(speakers) != 1 or any(bank["is_female"][j] != (body == "female") for j in group)
                or ("speaker" in row and str(row["speaker"]) != str(bank["speaker_ids"][group[0]]))):
            raise ValueError(f"{uid}: expected one matching eval speaker")
        prompts, sources = set(), set()
        for j in group:
            prompt, src = gt.text_key(bank["texts"][j]), gt.source_keys(bank, j)
            if prompt in texts or prompt in prompts or src & recordings or src & sources:
                raise ValueError(f"{uid}: eval references must be disjoint from training, panels and each other")
            prompts.add(prompt)
            sources.update(src)
        groups[uid] = group
    return bank, groups


def eval_ref_batch(enrollment, ids, device):
    bank, groups = enrollment
    refs = _ref_batch(bank, [groups[uid] for uid in ids])
    return {k: x.to(device) if torch.is_tensor(x) else x for k, x in refs.items()}


class Dev16:
    """Shard before loading audio. Keep native noise and target features per ID."""

    @torch.no_grad()
    def __init__(self, args, cfg, device, data, rank=0, world=1, batch_size=8):
        if getattr(args, "enable_ref_encoder", False) and not getattr(args, "eval_ref_bundle", None):
            raise ValueError("Dev16 requires a disjoint --eval-ref-bundle with --enable-ref-encoder")
        opts = argparse.Namespace(panel=train.t.PANEL, trace_dir=args.dev16_trace_dir, bin=args.bin)
        panel = train.UnifiedPanel(opts, cfg, device, "dev16", rank=rank, world=world)
        self.rank, self.world, self.device = rank, world, device
        self.items = panel.items
        enrollment = eval_enrollment(args, data, self.items)
        self.teacher_dir = args.dev16_teacher_wav_dir
        ids = set(data["ids"])
        texts = {train.t.text_key(s) for s in data["texts"]}
        if any(r["id"] in ids or train.t.text_key(r["text"]) in texts for r in self.items):
            raise ValueError("dev16 ID or transcript leaked into the training bundle")
        train.guard_panel([(uid, x[0]) for uid, _, _, _, x, _ in panel.clips], data["meta"],
                          "dev16", rank=rank, world=world)
        self.batches, self.features = [], {}
        for start in range(0, len(panel.clips), batch_size):
            clips = panel.clips[start:start + batch_size]
            uids, sexes, sizes, sidecars, plans, _ = zip(*clips)
            waves, noises = [], []
            for uid, n, bp in zip(uids, sizes, sidecars):
                path = self.teacher_dir / f"{uid}.wav"
                wav, rate = sf.read(path, dtype="float32")
                if (rate != SR or wav.shape != (n,) or not np.isfinite(wav).all() or not wav.any()
                        or bp.size(1) != (n + HOP - 1) // HOP):
                    raise ValueError(f"{path}: expected finite mono B_ref_chcv0008 at 48 kHz, {n} samples")
                waves.append(torch.from_numpy(wav))
                noises.append(train.t.gate._make_noise_v4(uid, 2 * n, device)[0])
            lengths = torch.tensor(sizes, device=device)
            self.batches.append(dict(
                ids=uids, sizes=sizes, lengths=lengths, frames=(lengths + HOP - 1) // HOP,
                plan_lengths=torch.tensor([x.size(1) for x in plans], device=device),
                plan=pad_sequence([x[0] for x in plans], batch_first=True),
                base_phys=pad_sequence([x[0] for x in sidecars], batch_first=True),
                is_female=torch.tensor([s == "female" for s in sexes], device=device),
                noise=pad_sequence(noises, batch_first=True),
                pcm=pad_sequence(waves, batch_first=True).to(device)))
            if enrollment is not None:
                self.batches[-1].update(eval_ref_batch(enrollment, uids, device))

    @torch.no_grad()
    def render(self, model, criterion):
        waves, scores = {}, {}
        for batch in self.batches:
            ids = batch["ids"]
            if ids not in self.features:
                self.features[ids] = criterion.target_features(batch["pcm"], batch["sizes"])
            target = self.features[ids]
            y, c, base, _ = model(batch, batch["pcm"], target.conditioning())
            mel = criterion._spectral(y, batch, base, mel_only=True, per_clip=True)["abs_mel"]
            ssl = criterion.abs_wavlm(y, batch["sizes"], target, per_clip=True)
            values = torch.stack((mel, ssl), dim=1)
            # Retain the per-clip silence gate. Shards need not have equal lengths.
            for i, (uid, n) in enumerate(zip(ids, batch["sizes"])):
                row = slice(i, i + 1)
                pcm = y[row, :n]
                quiet = guards.settled_silence(pcm, base["Psub"][row, :(n + HOP - 1) // HOP],
                                               batch["lengths"][row], target=batch["pcm"][row, :n])
                controls = {k: c[k][row] for k in ("stats", "f0_hz")}
                nu, _, flags = train.check_waveform(pcm, controls, quiet, defer_sync=True)
                if torch.stack(flags).any() or not pcm.any() or not torch.isfinite(values[i]).all():
                    raise FloatingPointError(f"{uid}: invalid render or D1 scores")
                guards.silence_guard(quiet)
                waves[uid] = pcm[0].cpu().numpy()
                scores[uid] = dict(abs_mel=float(mel[i]), abs_wavlm=float(ssl[i]), nu=float(nu))
        return waves, scores

    @torch.no_grad()
    def evaluate(self, model, criterion, step, out_dir):
        raw = _raw(model)
        rng, training = train._rng(self.device), raw.training
        raw.eval()
        try:
            try:
                payload = (None, *self.render(raw, criterion))
            except Exception as exc:
                payload = (f"rank{self.rank}: {type(exc).__name__}: {exc}", {}, {})
            shards = train.gather_to_root(payload, self.rank, self.world)

            def score():
                waves, scores = {}, {}
                for error, audio, values in shards:
                    if error:
                        raise RuntimeError(error)
                    if waves.keys() & audio.keys():
                        raise ValueError("duplicate dev16 ID across ranks")
                    waves.update(audio)
                    scores.update(values)
                ids = [r["id"] for r in self.items]
                if len(waves) != len(ids) or set(waves) != set(ids) or scores.keys() != waves.keys():
                    raise ValueError("incomplete dev16 render")
                return self._score({uid: waves[uid] for uid in ids}, scores, step, out_dir)

            return train.rank_zero(score, self.rank, self.world)
        finally:
            train._restore_rng(rng, self.device)
            raw.train(training)
            if self.device.type == "cuda":
                torch.backends.cuda.cufft_plan_cache.clear()

    def _score(self, waves, scores, step, out_dir):
        from exp_phys.diff_fdtd import eval_multi_metrics as metrics

        name = f"dev16_step{step}"
        _, audio = train.t.gate._write(out_dir, name + "_wavs", waves, None, train.t.step0)
        scorer = train.t.Scorer(need_whisper=True, device=self.device.type, whisper_device=self.device.type, num_workers=0)
        result = train.t.gate._score("dev16", audio, self.items, scorer, train.t.step0)
        del scorer
        clips = result["clips"]
        for clip in clips:
            clip.update(scores[clip["id"]])
        paths = [audio[0] / (row["id"] + ".wav") for row in clips]
        samples = [(waves[row["id"]], SR) for row in clips]
        result["judges"] = {}
        for key, info in metrics.JUDGES.items():
            status = result["judges"][key] = metrics._provenance(*info)
            try:
                rows = metrics._optional_scores(key, paths, samples)
                if len(rows) != len(clips) or not all(math.isfinite(v) for r in rows for v in r.values()):
                    raise ValueError("incomplete or nonfinite judge panel")
            except Exception as exc:
                status["unavailable"] = f"{type(exc).__name__}: {exc}"
                print(f"{key} unavailable: {exc}", flush=True)
                continue
            for clip, row in zip(clips, rows, strict=True):
                clip.update(row)
        for group in ("overall", "male", "female"):
            rows = [r for r in clips if group == "overall" or r["body"] == group]
            result[group].update(metrics._aggregate(rows))
            for key in ("abs_mel", "abs_wavlm"):
                result[group][key] = sum(r[key] for r in rows) / len(rows)
            result[group]["nu"] = max(r["nu"] for r in rows)
        result.update(step=step, teacher_dir=str(self.teacher_dir), disable_cavity=True,
                      core_alloc=0, control_hz=200, blind_audit="pending AB+BA", absolute_gain=True)
        with (out_dir / f"{name}.json").open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        print(json.dumps(dict(step=step, dev16=result["overall"]), allow_nan=False), flush=True)
        return result["overall"]


def batch_indices(data, args, rank, world, start_step=0, *, unique_batches=False):
    """Deal one shuffled epoch across ranks, optionally alternating each sex."""
    if not 0 <= rank < world or args.batch_size % world:
        raise ValueError("global --batch-size must be divisible by WORLD_SIZE")
    female = data["is_female"]
    if not len(female) or (unique_batches and len(female) < args.batch_size):
        raise ValueError("a disjoint global batch requires at least --batch-size clips")
    balanced = getattr(args, "balanced_epochs", True)
    groups = [[i for i, f in enumerate(female) if f == sex] for sex in (False, True)] if balanced else None
    epoch, skip = divmod(start_step * args.batch_size, len(female))
    if unique_batches:
        # Resume from the last common batch/epoch boundary. Only indices are
        # replayed, never a crop, waveform or model forward.
        back = epoch % (args.batch_size // math.gcd(args.batch_size, len(female)))
        epoch, skip = epoch - back, skip + back * len(female)

    def stream():
        e = epoch
        tail = set()
        while True:
            rng = random.Random(args.seed + e)
            if balanced:
                pools = [pool.copy() for pool in groups]
                for pool in pools:
                    rng.shuffle(pool)
                order = []
                for i in range(len(female)):
                    # Alternate both across ranks and down each rank's column.
                    row, col = divmod(e * len(female) + i, world)
                    sex = (row + col) % 2
                    order.append((pools[sex] or pools[1 - sex]).pop())
            else:
                order = list(range(len(female)))
                rng.shuffle(order)
            if unique_batches:
                # Carry every epoch tail into the next global batch. Move any
                # repeats out of that batch, keeping same-sex slots if possible.
                if tail:
                    split = args.batch_size - len(tail)
                    available = [[], []]
                    for j in range(split, len(order)):
                        if order[j] not in tail:
                            available[int(balanced and female[order[j]])].append(j)
                    for i in range(split):
                        if order[i] in tail:
                            sex = int(balanced and female[order[i]])
                            j = (available[sex] or available[1 - sex]).pop()
                            order[i], order[j] = order[j], order[i]
                remainder = (e + 1) * len(order) % args.batch_size
                tail = set(order[-remainder:]) if remainder else set()
            yield from order
            e += 1

    order = islice(stream(), skip, None)
    for _ in range(start_step, args.steps):
        yield list(islice(order, args.batch_size))[rank::world]


def scheduler_for(optimizer, args):
    def multiplier(completed):
        step = min(completed + 1, args.steps)
        if step <= args.warmup_steps:
            return step / args.warmup_steps
        progress = (step - args.warmup_steps) / (args.steps - args.warmup_steps)
        cosine = .5 * (1 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def clip_group(group, u):
    # clip_grad_norm_ returns a CPU scalar for groups without gradients.
    if not any(p.requires_grad for p in group["params"]):
        return u.new_zeros(())
    return nn.utils.clip_grad_norm_(group["params"], 1.)


def train_step(model, criterion, batch, optimizer, *, first=False, phys_mode="legacy", weights=WEIGHTS,
               silence_max=guards.SILENCE_MAX, silence_floor=1e-10, mask_quiet_losses=False):
    raw = _raw(model)
    optimizer.zero_grad(set_to_none=True)
    target = criterion.target_features(batch["pcm"], batch["sizes"])
    y, controls, base, u = model(batch, batch["pcm"], target.conditioning())
    profiles = train._profiles(raw.brain)
    terms, quiet = criterion(y, batch, controls, base, u, target, profiles.values(), weights=weights,
                             static_biases=raw.brain.static_biases,
                             phys_mode=phys_mode, utt_band_weight=weights.get("L_utt_band", 0.),
                             silence_floor=silence_floor, mask_quiet_losses=mask_quiet_losses)
    nu, over, failures = train.check_waveform(y, controls, quiet, defer_sync=True)
    if silence_max != guards.SILENCE_MAX:
        failures[4] = (~(quiet["p95"] <= silence_max) if quiet["count"]
                       else nu.new_tensor(False, dtype=torch.bool))
    failures.append(~torch.isfinite(terms["loss"]))
    if first:
        failures.append(u.detach().ne(0).any())
    train._coherent_failure(failures, "physical flags, nonfinite PCM, clipping, CFL, silence, "
                                    "F0, objective, initial identity")
    if silence_max != guards.SILENCE_MAX:
        if quiet["count"]:
            p95 = quiet["p95"]
            if not (p95 <= silence_max):
                raise FloatingPointError(f"true silence p95={float(p95):g} exceeds {silence_max:g}")
            if 1e-5 < p95 <= silence_max:
                warnings.warn(f"settled silence p95={float(p95):g} exceeds 1e-5", RuntimeWarning)
    else:
        guards.silence_guard(quiet)
    terms["loss"].backward()
    # Record the true norm before clipping the whole motor parameter group.
    audio_norm = torch.stack([p.grad.norm() for p in raw.audio_proj.parameters()]).norm()
    terms.update(audio_proj_grad=audio_norm, nu=nu, n_over_1=over)
    failed = [audio_norm <= 0] if first else []
    for group in optimizer.param_groups:
        norm = clip_group(group, u)
        terms[group["name"] + "_grad"] = norm
        failed.append(~torch.isfinite(norm))
    train._coherent_failure(failed, "missing initial audio gradient or nonfinite optimizer gradients")
    optimizer.step()
    raw.brain.project_profiles()
    return {key: val.detach() for key, val in terms.items()}


def _host_batch(data, args, step, indices=None, rank=0, world=1, device=None):
    rng = random.Random(args.seed + step)
    if indices is None:
        count = len(data["ids"])
        indices = []
        while len(indices) < args.batch_size:
            indices.extend(rng.sample(range(count), min(count, args.batch_size - len(indices))))
    frames = args.crop_frames
    if args.min_crop_frames:
        frames = 2 * rng.randint((args.min_crop_frames + 1) // 2, frames // 2)
    if world > 1:
        rng = random.Random(args.seed + step * world + rank)
    batch = crop_batch(data, indices, frames, rng)
    if device is None or device.type == "cpu":
        return batch
    torch.cuda.set_device(device)
    return {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in batch.items()}


def _report(log, writer, model, args, step, lr, window, elapsed, device, rank, world):
    values = {}
    for key in window[0]:
        history = torch.stack([entry[key] for entry in window])
        if key == "nu":
            values[key] = history.max()
        elif key == "n_over_1":
            values[key] = history.sum()
        else:
            values[key] = history.mean()
    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
    if world > 1:
        maxima = torch.cat((torch.tensor([elapsed, peak_mb], dtype=torch.float64, device=device),
                            values["nu"].double().reshape(1)))
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        keys = [k for k in values if k != "nu"]
        sums = torch.stack([values[k] for k in keys])
        dist.all_reduce(sums)
        if rank:
            return
        elapsed, peak_mb, _ = maxima.tolist()
        values["nu"] = maxima[2].to(values["nu"])
        for k, val in zip(keys, sums):
            values[k] = val if k == "n_over_1" else val / world
    record = dict(zip(values, torch.stack(list(values.values())).tolist()))
    record["n_over_1"] = int(record["n_over_1"])
    record.update(step=step, lr=lr, clips_s=len(window) * args.batch_size / elapsed,
                  steps_s=len(window) / elapsed, eta_s=(args.steps - step) * elapsed / len(window),
                  peak_mb=peak_mb, world=world,
                  **train._profile_telemetry(model.planner))
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    print(line, file=log, flush=True)
    if writer is not None:
        for key, value in record.items():
            if isinstance(value, dict):
                for sub, number in value.items():
                    writer.add_scalar(f"{key}/{sub}", number, step)
            else:
                writer.add_scalar(f"train/{key}", value, step)
        writer.flush()


def _distributed():
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if not 0 <= rank < world or local < 0:
        raise ValueError("invalid torchrun rank or world size")
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.cufft_plan_cache.max_size = 16
    if world > 1:
        opts = dict(backend="nccl", device_id=device) if device.type == "cuda" else dict(backend="gloo")
        dist.init_process_group(**opts, rank=rank, world_size=world, timeout=datetime.timedelta(minutes=30))
    return device, rank, world


def _wrap(model, device, world):
    if world == 1:
        return model
    # DDP's initial broadcast includes all parameters, even the frozen
    # initial_proj. Older versions need a separate one-time buffer broadcast.
    if "forward_sync_buffers" in inspect.signature(DDP).parameters:
        sync = dict(forward_sync_buffers=False)
    else:
        sync = dict(broadcast_buffers=False)
        for tensor in model.buffers():
            dist.broadcast(tensor, src=0)
    return DDP(model, device_ids=[device.index] if device.type == "cuda" else None, **sync)


def check_ref_norm(brain, state, prefix):
    if brain.enable_ref_encoder:
        for key in ("ref_mean", "ref_std"):
            saved = state.get(prefix + "ref_encoder." + key)
            if saved is None or not torch.equal(getattr(brain.ref_encoder, key).cpu(), saved):
                raise ValueError(f"changed reference normalization: {key}")


def _options(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def save_checkpoint(args, model, optimizer, scheduler, step, meta, weights, rank=0, world=1):
    raw = _raw(model)
    rngs = train.gather_to_root(train._rng(raw.window.device), rank, world)

    def publish():
        state = dict(step=step, world=world, args=_options(args), meta=meta, weights=weights,
                     brain_schema=v7.BRAIN_SCHEMA, config=raw.planner.cfg, model=raw.state_dict(),
                     optimizer=optimizer.state_dict(), rng=rngs[0], rank_rngs=rngs,
                     scheduler=scheduler.state_dict() if scheduler is not None else None)
        options = motor_options(args)
        if options != MOTOR_DEFAULTS:
            state["bounds"] = motor_bounds(options, raw.brain.profile_mode)
        path = args.out_dir / f"teacher_step{step}.pt"
        if path.exists():
            raise FileExistsError(path)
        atomic_save(state, path)
        # Publish the latest pointer without writing a second optimizer copy.
        tmp = path.with_name(f".latest_{os.getpid()}.tmp")
        try:
            os.link(path, tmp)
            os.replace(tmp, args.out_dir / "latest.pt")
        finally:
            tmp.unlink(missing_ok=True)

    train.rank_zero(publish, rank, world)


def resume_checkpoint(args, model, optimizer, scheduler, rank=0, world=1):
    path = args.resume_from or args.out_dir / "latest.pt"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    raw = _raw(model)
    step = state["step"]
    saved = {**MOTOR_DEFAULTS, **dict.fromkeys(EXTRA_LOSSES.values(), 0.), **state["args"]}
    options = motor_options(args)
    if options != MOTOR_DEFAULTS and state.get("bounds") != motor_bounds(options, raw.brain.profile_mode):
        raise ValueError("changed teacher physical bounds")
    if "dyn6_mode" not in saved and saved.get("profile_mode") == "full" and args.dyn6_mode != "wide":
        raise ValueError("pre-r4 full checkpoint requires --dyn6-mode wide")
    saved.setdefault("dyn6_mode", "wide" if saved.get("profile_mode") == "full" else "legacy")
    saved.setdefault("target_rms_male", 0.)
    saved.setdefault("target_rms_female", 0.)
    saved.setdefault("silence_max", guards.SILENCE_MAX)
    saved.setdefault("silence_weight", WEIGHTS["silence"])
    saved.setdefault("silence_floor", 1e-10)
    saved.setdefault("mask_quiet_losses", False)
    runtime = {"resume", "resume_from", "out_dir", "bin", "save_every", "val_every",
               "dev16_trace_dir", "dev16_teacher_wav_dir"}
    if scheduler is None:
        runtime.add("steps")  # Constant LR has no horizon-dependent state.
    changed = [k for k, v in _options(args).items() if k not in runtime and saved.get(k) != v]
    if changed:
        raise ValueError(f"changed teacher training contract: {changed}")
    rngs = state.get("rank_rngs", [state["rng"]])
    schedule = state.get("scheduler")
    if (state["brain_schema"] != v7.BRAIN_SCHEMA or state["config"] != raw.planner.cfg
            or state.get("world", 1) != world or len(rngs) != world or not 0 <= step <= args.steps
            or (schedule is None) != (scheduler is None)
            or (schedule is not None and schedule["last_epoch"] != step)):
        raise ValueError("incompatible teacher checkpoint, world size or scheduler cursor")
    for key in ("feat_mean", "feat_std"):
        if not torch.equal(getattr(raw.brain, key).cpu(), state["model"][f"planner.brain.{key}"]):
            raise ValueError(f"changed teacher normalization: {key}")
    check_ref_norm(raw.brain, state["model"], "planner.brain.")
    raw.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(schedule)
    train._restore_rng(rngs[rank], raw.window.device)
    return step


def _train(args, data, model, criterion, panel, device, log, writer, rank=0, world=1):
    raw = _raw(model)
    if args.batch_size % world or (world > 1 and len(data["ids"]) < args.batch_size):
        raise ValueError("global --batch-size must fit the dataset and be divisible by WORLD_SIZE")
    optimizer = train.optimizer_for(raw.planner, args.lr, args.profile_lr_scale, args.weight_decay)
    scheduler = scheduler_for(optimizer, args) if args.warmup_steps else None
    weights = dict(WEIGHTS, phys=args.phys_weight, smooth=args.smooth_weight,
                   silence=args.silence_weight)
    weights.update({name: getattr(args, key) for name, key in EXTRA_LOSSES.items() if getattr(args, key)})
    if args.utt_band_weight:
        weights["L_utt_band"] = args.utt_band_weight
    cursor = (resume_checkpoint(args, model, optimizer, scheduler, rank, world)
              if args.resume or args.resume_from else 0)
    if cursor == 0 and getattr(args, "init_weights_from", None):
        st = torch.load(args.init_weights_from, map_location="cpu", weights_only=True)
        raw.load_state_dict(st["model"], strict=True)
        if rank == 0:
            print(f"[warm-start] Loaded model weights from {args.init_weights_from} (step={st.get('step')})", flush=True)
    if cursor == args.steps:
        return
    batches = (batch_indices(data, args, rank, world, cursor, unique_batches=world > 1)
               if args.balanced_epochs or world > 1 else None)
    window = []
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    # One pinned batch ahead. The crop and sample order are functions of seed
    # and step, independent of the eval scorers' RNGs and prefetch timing.
    with ThreadPoolExecutor(max_workers=1) as pool:
        def prefetch(step):
            indices = next(batches) if batches is not None else None
            return pool.submit(_host_batch, data, args, step, indices, rank, world, device)

        pending = prefetch(cursor + 1)
        start = time.monotonic()
        for step in range(cursor + 1, args.steps + 1):
            host = pending.result()
            if step == cursor + 1:
                plans = [(uid, x[:n]) for uid, x, n in zip(host["ids"], host["plan"], host["plan_lengths"])]
                train.guard_panel(plans, data["meta"], "teacher train", rank=rank, world=world)
            batch = to_device(host, device, args.seed)
            if step < args.steps:
                pending = prefetch(step + 1)
            lr = optimizer.param_groups[0]["lr"]
            window.append(train_step(model, criterion, batch, optimizer,
                                     first=(step == 1 and not getattr(args, "init_weights_from", None)),
                                     phys_mode=args.phys_mode, weights=weights,
                                     silence_max=args.silence_max,
                                     silence_floor=args.silence_floor,
                                     mask_quiet_losses=args.mask_quiet_losses))
            if scheduler is not None:
                scheduler.step()
            due = step % args.val_every == 0 or step == args.steps
            report = step % 5 == 0 or due
            if report:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                _report(log, writer, raw, args, step, lr, window, time.monotonic() - start, device, rank, world)
                window.clear()
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(args, model, optimizer, scheduler, step, data["meta"], weights, rank, world)
            if due:
                scores = panel.evaluate(model, criterion, step, args.out_dir)
                if writer is not None:
                    for key, value in scores.items():
                        if value is not None:
                            writer.add_scalar(f"dev16/{key}", value, step)
                    writer.flush()
            if report:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                start = time.monotonic()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_motor_args(p)
    for key in EXTRA_LOSSES.values():
        p.add_argument("--" + key.replace("_", "-"), type=float, default=0.)
    p.add_argument("--bundle", type=Path, required=True, help="packed D1 training set")
    p.add_argument("--dev16-trace-dir", type=Path, required=True, help="existing Route A v2 traces")
    p.add_argument("--dev16-teacher-wav-dir", type=Path, required=True, help="B_ref_chcv0008/dev16")
    p.add_argument("--out-dir", type=Path, required=True, help="new probe output directory")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true", help="resume out-dir/latest.pt")
    start.add_argument("--resume-from", type=Path, help="resume an explicit teacher checkpoint")
    p.add_argument("--bin", type=Path, default=train.t.BIN, help="Rust plan_features daemon binary")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16, help="global clips per optimizer step")
    p.add_argument("--crop-frames", type=int, default=400, help="200 Hz frames per crop")
    p.add_argument("--min-crop-frames", type=int, default=0, help="draw even crop lengths, 0 for fixed")
    p.add_argument("--balanced-epochs", action="store_true",
                   help="alternate sexes in shuffled epochs (DDP always shards whole epochs)")
    p.add_argument("--profile-mode", choices=("legacy", "full"), default="legacy")
    p.add_argument("--dyn6-mode", choices=("legacy", "wide"), default="legacy")
    p.add_argument("--phys-mode", choices=("legacy", "balanced", "relaxed"), default="legacy")
    p.add_argument("--dropout", type=float, default=0.)
    p.add_argument("--audio-dropout", type=float, default=0.)
    p.add_argument("--audio-noise-std", type=float, default=0.)
    p.add_argument("--include-energy", action="store_true")
    p.add_argument("--native-wavlm-interp", action="store_true")
    p.add_argument("--shortcut-gain", type=float, default=1.)
    p.add_argument("--phys-weight", type=float, default=WEIGHTS["phys"])
    p.add_argument("--smooth-weight", type=float, default=WEIGHTS["smooth"])
    p.add_argument("--utt-band-weight", type=float, default=0.)
    p.add_argument("--target-rms-male", type=float, default=0.,
                   help="optional full-utterance target RMS scaling for male training clips (0 disables)")
    p.add_argument("--target-rms-female", type=float, default=0.,
                   help="optional full-utterance target RMS scaling for female training clips (0 disables)")
    p.add_argument("--silence-max", type=float, default=guards.SILENCE_MAX,
                   help="settled silence p95 hard guard threshold")
    p.add_argument("--silence-weight", type=float, default=WEIGHTS["silence"],
                   help="weight on settled_silence penalty")
    p.add_argument("--silence-floor", type=float, default=1e-10,
                   help="power denominator in settled_silence log1p(power / floor)")
    p.add_argument("--mask-quiet-losses", action="store_true",
                   help="exclude quiet (Psub==0, rms<=2e-3) frames from abs_mrstft and abs_wavlm")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--min-lr-ratio", type=float, default=.05)
    p.add_argument("--profile-lr-scale", type=float, default=10.)
    p.add_argument("--val-every", type=int, default=50, help="dev16 scoring and WAV interval")
    p.add_argument("--ckpt-every", type=int, default=64, help="UnifiedTract checkpoint tile in 96 kHz ticks")
    p.add_argument("--save-every", type=int, default=50, help="optimizer and planner checkpoint interval")
    p.add_argument("--init-weights-from", type=Path, default=None,
                   help="warm-start model weights from an existing teacher_step*.pt with fresh optimizer/losses")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--detach-f0-waveform", nargs="?", const="true", type=str.lower,
                   default="true", choices=("true",), help="always true for Route A")
    args = p.parse_args(argv)
    args.detach_f0_waveform = True
    if not all(math.isfinite(getattr(args, k)) and getattr(args, k) >= 0 for k in EXTRA_LOSSES.values()):
        p.error("expected finite, nonnegative guard weights")
    if min(args.steps, args.batch_size, args.val_every, args.ckpt_every, args.save_every) < 1:
        p.error("step counts, cadences and batch size must be positive")
    if args.crop_frames * HOP < 2048 or args.seed < 0:
        p.error("crops need at least 2048 samples and the seed must be nonnegative")
    if args.min_crop_frames:
        first = 2 * ((args.min_crop_frames + 1) // 2)
        if first * HOP < 2048 or first > args.crop_frames:
            p.error("random crops need an even length with at least 2048 samples")
    if args.warmup_steps < 0 or not 0 <= args.min_lr_ratio <= 1:
        p.error("invalid warmup or minimum LR ratio")
    if not (0 <= args.dropout <= 1 and 0 <= args.audio_dropout <= 1):
        p.error("dropout probabilities must be in [0, 1]")
    if not all(math.isfinite(x) and x >= 0 for x in (args.audio_noise_std, args.weight_decay,
               args.phys_weight, args.smooth_weight, args.utt_band_weight, args.shortcut_gain,
               args.target_rms_male, args.target_rms_female, args.silence_weight)):
        p.error("expected finite, nonnegative noise, weights, target RMS and shortcut gain")
    if not (math.isfinite(args.silence_max) and args.silence_max > 0
            and math.isfinite(args.silence_floor) and args.silence_floor > 0):
        p.error("expected finite, positive --silence-max and --silence-floor")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.profile_lr_scale)):
        p.error("expected finite, positive learning rates")
    return args


def main(argv=None):
    args = parse_args(argv)
    device, rank, world = _distributed()
    try:
        if device.type != "cuda":
            raise RuntimeError("TeacherEnc training requires CUDA (Gloo is for local CPU tests)")
        if args.batch_size % world:
            raise ValueError("global --batch-size must be divisible by WORLD_SIZE")
        torch.manual_seed(args.seed + rank)
        np.random.seed((args.seed + rank) % 2**32)
        random.seed(args.seed + rank)
        resume = args.resume or args.resume_from is not None

        def prepare_output():
            args.out_dir.mkdir(exist_ok=True, parents=True)
            latest = args.out_dir / "latest.pt"
            if args.resume_from and latest.exists() and not latest.samefile(args.resume_from):
                raise FileExistsError("resume an older or different checkpoint into a fresh --out-dir")
            if not resume and (any(args.out_dir.glob("teacher_step*.pt"))
                               or any(args.out_dir.glob("dev16_step*"))
                               or latest.exists()):
                raise FileExistsError(f"existing probe artifacts in {args.out_dir}")

        train.rank_zero(prepare_output, rank, world)
        data = training_bundle(args)
        model = AudioTeacherPlannerV7(
            data["meta"], **motor_options(args), ckpt_every=args.ckpt_every, profile_mode=args.profile_mode,
            dyn6_mode=args.dyn6_mode, dropout=args.dropout, audio_dropout=args.audio_dropout,
            audio_noise_std=args.audio_noise_std, include_energy=args.include_energy,
            native_wavlm_interp=args.native_wavlm_interp, shortcut_gain=args.shortcut_gain).to(device)
        panel = Dev16(args, model.planner.cfg, device, data, rank, world)
        model = _wrap(model, device, world)
        criterion = LossTeacherD1().to(device).eval()
        with ExitStack() as stack:
            log = writer = None
            if rank == 0:
                log = stack.enter_context((args.out_dir / "train.jsonl").open("a" if resume else "x"))
                try:
                    from torch.utils.tensorboard import SummaryWriter
                except ImportError as exc:
                    print(f"TensorBoard unavailable ({exc}), logging train.jsonl", flush=True)
                else:
                    writer = stack.enter_context(SummaryWriter(log_dir=str(args.out_dir / "tb" / "teacher_d1")))
            _train(args, data, model, criterion, panel, device, log, writer, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
