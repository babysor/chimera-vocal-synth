"""48 kHz reconstruction with three WavLM bands and a live MPD + MRD."""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from . import loss_v2 as v2
else:
    import loss_v2 as v2


FFTS_V3 = (512, 1024, 2048)
WEIGHTS_V3 = dict(mrstft=.30, mel=.30, hf_cons=.35, pitch=.50, bce_v=.20, ssl=3.0,
                  level=.12, grain=.05, smooth=.02, prior=.01)
SSL_BAND_WEIGHTS = (.25, .35, .40)


def normalize_band_weights(weights):
    weights = tuple(float(w) for w in weights)
    total = sum(weights)
    if len(weights) != 3 or not 0 < total < math.inf or any(w < 0 for w in weights):
        raise ValueError("expected three finite, nonnegative WavLM weights with positive sum")
    return tuple(w / total for w in weights)


def _cmn_pair(pred, target, valid):
    """Center each [B,T,C] tensor independently on the same per-clip frames."""
    mask = valid[..., None]
    count = mask.sum(1, keepdim=True).clamp_min(1)

    def center(x):
        x = x.masked_fill(~mask, 0.)
        return x - x.sum(1, keepdim=True) / count

    return center(pred), center(target)


class WavLM12Match(nn.Module):
    """Frozen full WavLM with a differentiable path from predicted audio."""

    def __init__(self, device, band_weights=SSL_BAND_WEIGHTS, cmn="off"):
        super().__init__()
        self.band_weights = normalize_band_weights(band_weights)
        if cmn not in ("off", "mid", "all"):
            raise ValueError("WavLM cmn must be off, mid or all")
        self.cmn = cmn
        os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache/hf"))
        from transformers import AutoModel

        model = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
        if len(model.encoder.layers) != 12:
            raise ValueError("WavLM-base-plus must have all 12 encoder layers")
        self.wavlm = model.to(device).requires_grad_(False).eval()
        self.register_buffer("sinc", v2._kaiser().to(device))
        self.targets = {}

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()
        return self

    def features(self, wav, sizes):
        # Cancel the symmetric FIR's group delay, then run temporal GroupNorm
        # on each native utterance before padding the transformer inputs.
        down = F.conv1d(wav[:, None], self.sinc, stride=3, padding=127).squeeze(1)
        conv = []
        for row, size in zip(down, sizes):
            w = row[:(size + 2) // 3]
            w = (w - w.mean()) / w.std().clamp_min(1e-6)
            conv.append(self.wavlm.feature_extractor(w[None])[0].transpose(0, 1))
        lengths = [len(t) for t in conv]
        padded = pad_sequence(conv, batch_first=True)
        mask = v2._mask(torch.tensor(lengths, device=wav.device), padded.size(1))
        h, _ = self.wavlm.feature_projection(padded)
        h = h.masked_fill(~mask.unsqueeze(-1), 0.)
        enc = self.wavlm.encoder
        h = enc.layer_norm(h + enc.pos_conv_embed(h))
        # Direct encoder calls in transformers 5.x omit the intermediate states.
        hs = [h]
        position_bias = None
        for i, layer in enumerate(enc.layers):
            h, position_bias = layer(h, attention_mask=mask, position_bias=position_bias, index=i)
            hs.append(h)
        lo = (hs[1].float() + hs[2].float() + hs[3].float()) / 3
        mid = (hs[5].float() + hs[6].float() + hs[7].float()) / 3
        hi = (hs[9].float() + hs[10].float() + hs[11].float()) / 3
        return torch.stack((lo, mid, hi), dim=2), mask, lengths

    @torch.no_grad()
    def _targets(self, x, sizes, ids, use_cache):
        if not use_cache:
            return self.features(x, sizes)[0]
        missing = [i for i, uid in enumerate(ids) if uid not in self.targets]
        if missing:
            feat, _, counts = self.features(x[missing], [sizes[i] for i in missing])
            for i, row, n in zip(missing, feat, counts):
                self.targets[ids[i]] = row[:n].clone()
        return pad_sequence([self.targets[uid] for uid in ids], batch_first=True)

    def forward(self, y, x, sizes, ids, use_cache=True):
        target = self._targets(x, sizes, ids, use_cache)
        pred, valid, lengths = self.features(y, sizes)
        if pred.shape != target.shape or (use_cache and any(
                len(self.targets[uid]) != n for uid, n in zip(ids, lengths))):
            raise ValueError("inconsistent target SSL cache")
        if self.cmn == "off" and all(self.band_weights):
            # Preserve the single batched cosine and reduction order of v3.
            lo, mid, hi = (1. - F.cosine_similarity(pred, target, dim=-1)).unbind(-1)
            wl, wm, wh = self.band_weights
            return v2._mean(wl * lo + wm * mid + wh * hi, valid)

        errors = []
        for i, weight in enumerate(self.band_weights):
            if not weight:
                continue  # Never evaluate a disabled cosine, even for nonfinite features.
            p, t = pred[:, :, i], target[:, :, i]
            if self.cmn == "all" or (self.cmn == "mid" and i == 1):
                # Cached targets always stay in their original feature coordinates.
                p, t = _cmn_pair(p, t, valid)
            errors.append(weight * (1. - F.cosine_similarity(p, t, dim=-1)))
        return v2._mean(sum(errors), valid)


def _hf_cons(py, px, valid, q=None, py_clean=None):
    """Compare smoothed mid/high energies on the complete 1024-point frames.

    When silence mask q is provided, active and silence frames pool only over
    same-class 5-frame neighbors and silence applies a prediction-only floor
    penalty on floor-subtracted power py_clean.
    """
    def band(power, low, high):
        start = math.ceil(low * 1024 / v2.FS)
        stop = math.floor(high * 1024 / v2.FS) + 1
        return power[..., start:stop].sum(-1)

    if q is None:
        energies = torch.stack((band(py, 1000, 4000), band(py, 2000, 12000),
                                band(px, 1000, 4000), band(px, 2000, 12000),
                                band(px, 50, 12000)), dim=1)
        mask = valid[:, None]
        pooled = F.avg_pool1d(energies.masked_fill(~mask, 0.), kernel_size=5, stride=1, padding=2)
        support = F.avg_pool1d(mask.to(energies.dtype), kernel_size=5, stride=1, padding=2)
        mid_y, hi_y, mid_x, hi_x, tot_x = (pooled / support.clamp_min(1e-6)).unbind(1)
        error = .5 * (((mid_y + 1e-6).log() - (mid_x + 1e-6).log()).abs()
                      + ((hi_y + 1e-6).log() - (hi_x + 1e-6).log()).abs())
        weights = torch.where(hi_x / (tot_x + 1e-8) > .12, 2.5, 1.).masked_fill(~valid, 0.)
        return ((weights * error).sum(1) / weights.sum(1).clamp_min(1.)).mean()

    sil = valid & q
    act = valid & ~q
    mask_a = act[:, None]
    energies_a = torch.stack((band(py, 1000, 4000), band(py, 2000, 12000),
                              band(px, 1000, 4000), band(px, 2000, 12000),
                              band(px, 50, 12000)), dim=1)
    pooled_a = F.avg_pool1d(energies_a.masked_fill(~mask_a, 0.), kernel_size=5, stride=1, padding=2)
    support_a = F.avg_pool1d(mask_a.to(energies_a.dtype), kernel_size=5, stride=1, padding=2)
    mid_y, hi_y, mid_x, hi_x, tot_x = (pooled_a / support_a.clamp_min(1e-6)).unbind(1)
    err_a = .5 * (((mid_y + 1e-6).log() - (mid_x + 1e-6).log()).abs()
                  + ((hi_y + 1e-6).log() - (hi_x + 1e-6).log()).abs())
    w_a = torch.where(hi_x / (tot_x + 1e-8) > .12, 2.5, 1.).masked_fill(~act, 0.)

    pyc = py if py_clean is None else py_clean
    mask_s = sil[:, None]
    energies_s = torch.stack((band(pyc, 1000, 4000), band(pyc, 2000, 12000)), dim=1)
    pooled_s = F.avg_pool1d(energies_s.masked_fill(~mask_s, 0.), kernel_size=5, stride=1, padding=2)
    support_s = F.avg_pool1d(mask_s.to(energies_s.dtype), kernel_size=5, stride=1, padding=2)
    mid_ys, hi_ys = (pooled_s / support_s.clamp_min(1e-6)).unbind(1)
    err_s = .5 * (torch.log1p(mid_ys / 1e-3) + torch.log1p(hi_ys / 1e-3))
    w_s = sil.to(err_s.dtype)
    return ((w_a * err_a + w_s * err_s).sum(1) / (w_a + w_s).sum(1).clamp_min(1.)).mean()


def _silence_mask(batch, n_win, hop, valid, counts2048, rms_hi150):
    """Fixed silence class Q from immutable Psub==0 and target >=150 Hz RMS <= 2e-3."""
    if "base_phys" not in batch or "frames" not in batch:
        return torch.zeros_like(valid)
    ps = batch["base_phys"][..., 72]
    fl = batch["frames"]
    f_max = ps.size(1)
    f_valid = torch.arange(f_max, device=valid.device)[None] < fl[:, None]
    nz = ((ps > 0.) & f_valid).to(torch.int32)
    cs = F.pad(nz.cumsum(1), (1, 0))
    w = torch.arange(valid.size(1), device=valid.device)
    s = w * hop
    last_f = (fl - 1).clamp_min(0)[:, None]
    k0 = (s // v2.HOP)[None].clamp_max(last_f)
    k1 = ((s + n_win + v2.HOP - 1) // v2.HOP)[None].clamp_max(last_f)
    all_zero_ps = (cs.gather(1, k1 + 1) - cs.gather(1, k0)) == 0
    c = s + n_win // 2
    idx2048 = ((c - 1024 + 256) // 512).clamp_min(0)[None]
    idx2048 = torch.minimum(idx2048, (counts2048[:, None] - 1).clamp_min(0))
    target_quiet = (counts2048[:, None] > 0) & (rms_hi150.gather(1, idx2048) <= 2e-3)
    return valid & all_zero_ps & target_quiet


def _grain_mask(voiced_c, rho_c, counts):
    """Require a voiced center and both voiced neighbors on the 10 ms grid."""
    voiced_prev, _, voiced_next = F.pad(voiced_c, (1, 1)).unfold(1, 3, 1).unbind(-1)
    return voiced_c & voiced_prev & voiced_next & (rho_c >= .75) & (counts > 0)[:, None]


class LossV3(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.ssl = WavLM12Match(device)
        self.register_buffer("mel_bank", torch.tensor(v2.mel_matrix(), dtype=torch.float32, device=device))
        for n in FFTS_V3:
            self.register_buffer(f"hann{n}", torch.hann_window(n, periodic=True, device=device))

    def forward(self, y, batch, controls, smooth, prior, use_cache=True):
        lengths = batch["lengths"]
        samples = v2._mask(lengths, y.size(1))
        y = y.masked_fill(~samples, 0.)
        x = batch["pcm"].masked_fill(~samples, 0.)

        # Precompute 2048-point STFT once for both MRSTFT/mel/grain and >=150 Hz RMS veto.
        win2048 = self.hann2048
        my2048, mx2048 = v2._stft(y, win2048, 512), v2._stft(x, win2048, 512)
        counts2048 = (lengths - 2048) // 512 + 1
        valid2048 = v2._mask(counts2048, my2048.size(1))
        my2048 = my2048.masked_fill(~valid2048[..., None], 0.)
        mx2048 = mx2048.masked_fill(~valid2048[..., None], 0.)
        py, px = my2048.square(), mx2048.square()
        k150 = math.ceil(150 * 2048 / v2.FS)
        w2_sum = float(win2048.square().sum())
        band_hi = 2.0 * px[..., k150:-1].sum(-1) + px[..., -1]
        rms_hi150 = (band_hi / (2048.0 * w2_sum)).clamp_min(0.).sqrt()

        mr = y.new_zeros(())
        for n in FFTS_V3:
            if n == 2048:
                my, mx, counts, valid = my2048, mx2048, counts2048, valid2048
            else:
                win = getattr(self, f"hann{n}")
                my, mx = v2._stft(y, win, n // 4), v2._stft(x, win, n // 4)
                counts = (lengths - n) // (n // 4) + 1
                valid = v2._mask(counts, my.size(1))
                my = my.masked_fill(~valid[..., None], 0.)
                mx = mx.masked_fill(~valid[..., None], 0.)
            q = _silence_mask(batch, n, n // 4, valid, counts2048, rms_hi150)
            act = valid & ~q
            my_a = my.masked_fill(~act[..., None], 0.)
            mx_a = mx.masked_fill(~act[..., None], 0.)
            has_a = act.any(1)
            ratio = torch.where(has_a, (my_a - mx_a).norm(dim=(1, 2)) / (mx_a.norm(dim=(1, 2)) + 1e-9),
                                my.new_zeros(()))
            py_clean = (my.square() - 1e-12).clamp_min(0.)
            err_a = (v2._log(my) - v2._log(mx)).abs().mean(-1)
            err_s = 0.5 * torch.log1p(py_clean / 1e-6).mean(-1)
            mr = mr + .25 * ratio.mean() + v2._mean(torch.where(q, err_s, err_a), valid)
            if n == 1024:
                hf_cons = _hf_cons(my.square(), mx.square(), valid, q=q, py_clean=py_clean)

        # Reuse the final 2048-point spectra and their complete-window counts.
        mel = v2._mean((v2._log(py @ self.mel_bank.T) - v2._log(px @ self.mel_bank.T)).abs().mean(-1),
                       valid2048)
        wy = y.unfold(1, v2.WINDOW, v2.HOP)
        wx = x.unfold(1, v2.WINDOW, v2.HOP)
        centers = slice(2, 2 + wy.size(1))
        pitch_valid = batch["pitch_valid"]
        voiced = batch["voiced"] & pitch_valid
        lvl_valid = pitch_valid[:, centers]
        q_lvl = _silence_mask(batch, v2.WINDOW, v2.HOP, lvl_valid, counts2048, rms_hi150)
        lvl_a = (v2._log(wy.norm(dim=-1) / math.sqrt(v2.WINDOW))
                 - v2._log(wx.norm(dim=-1) / math.sqrt(v2.WINDOW))).abs()
        lvl_s = 0.5 * torch.log1p(wy.square().mean(-1) / 1e-8)
        level = v2._mean(torch.where(q_lvl, lvl_s, lvl_a), lvl_valid)
        pitch = v2._mean(12 * (controls["f0_hz"] / batch["f0"].masked_fill(~voiced, 1.)).log2().abs(),
                         voiced)
        bce = v2._mean(F.binary_cross_entropy_with_logits(controls["v_logit"], voiced.float(),
                                                          reduction="none"), pitch_valid)

        # Pair each 40 ms window with its nearest complete 2048-point spectrum.
        dy, fy = v2._tilt_flatness(py)
        dx, fx = v2._tilt_flatness(px)
        time = torch.arange(wy.size(1), device=y.device) * v2.HOP + v2.WINDOW // 2
        nearest = ((time - 1024 + 256) // 512).clamp_min(0)
        idx = torch.minimum(nearest, (counts2048[:, None] - 1).clamp_min(0))
        rho_c = batch["rho"][:, centers]
        dr = v2._periodicity(wy, batch["lag"][:, centers]) - rho_c
        guard = v2.grain_penalty((dy - dx).gather(1, idx), (fy - fx).gather(1, idx), dr)
        grain_mask = _grain_mask(voiced[:, centers], rho_c, counts2048)
        terms = dict(mrstft=mr / len(FFTS_V3), mel=mel, hf_cons=hf_cons, pitch=pitch, bce_v=bce,
                     ssl=self.ssl(y, x, batch["sizes"], batch["ids"], use_cache=use_cache),
                     level=level, grain=v2._mean(guard, grain_mask), smooth=smooth, prior=prior)
        terms["loss"] = sum(terms[name] * weight for name, weight in WEIGHTS_V3.items())
        for key, mask in (("pitch", voiced), ("grain", grain_mask), ("level", pitch_valid),
                          ("bce_v", pitch_valid), ("mel", valid2048)):
            terms["empty_" + key] = (~mask.any(1)).sum()
        return terms


class _PatchHeadV3(nn.Module):
    """Period or log-magnitude head with a validity mask at every layer."""

    def __init__(self, *, period=None, nfft=None):
        super().__init__()
        self.period, self.nfft = period, nfft
        if period:
            channels = (1, 16, 32, 64, 128, 1)
            kernel, stride, padding = (5, 1), (4, 1), (2, 0)
        else:
            self.register_buffer("window", torch.hann_window(nfft))
            channels = (1, 16, 32, 64, 64, 1)
            kernel, stride, padding = (3, 3), (2, 2), (1, 1)
        self.layers = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, kernel, stride if b != 1 else 1, padding))
            for a, b in zip(channels, channels[1:])
        )

    def forward(self, wav, lengths, samples):
        if self.period:
            pad = (0, -wav.size(1) % self.period)
            z = F.pad(wav, pad).view(len(wav), 1, -1, self.period)
            # The final period can be only partially occupied.
            mask = F.pad(samples, pad).view_as(z)
        else:
            hop = self.nfft // 4
            z = v2._stft(wav, self.window, hop).log1p()[:, None]
            mask = v2._mask((lengths - self.nfft) // hop + 1, z.size(2))[:, None, :, None]
            z = z.masked_fill(~mask, 0.)

        features = []
        for layer in self.layers:
            z = layer(z)
            if layer is not self.layers[-1]:
                z = F.leaky_relu(z, .1)
            # Odd, centered kernels place output centers on the strided grid.
            mask = mask[:, :, ::layer.stride[0], ::layer.stride[1]]
            z = z.masked_fill(~mask, 0.)
            features.append((z, mask))
        return features


class OnlineMultiScaleDiscV3(nn.Module):
    """All nine heads train from scratch on the original 48 kHz waveforms."""

    periods = (2, 3, 5, 7, 11)
    nffts = (256, 512, 1024, 2048)

    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([_PatchHeadV3(period=p) for p in self.periods]
                                   + [_PatchHeadV3(nfft=n) for n in self.nffts])

    def forward(self, x, y, lengths):
        # A single DDP call pairs real and generated patches at every depth.
        sizes = lengths.repeat(2)
        samples = v2._mask(sizes, x.size(1))
        wav = torch.cat((x, y)).masked_fill(~samples, 0.)
        return [head(wav, sizes, samples) for head in self.heads]


def _patch_mean(values, mask):
    patches = values.mean(1)
    valid = mask[:, 0].expand_as(patches)
    return v2._mean(patches.flatten(1), valid.flatten(1))


def discriminator_loss_v3(outputs):
    losses = []
    for head in outputs:
        logits, mask = head[-1]
        real, fake = logits.chunk(2)
        losses.append(_patch_mean(F.relu(1. - real) + F.relu(1. + fake), mask[:len(real)]))
    return torch.stack(losses).mean()


def generator_gan_loss_v3(outputs):
    adversarial, matching = [], []
    for head in outputs:
        logits, mask = head[-1]
        adversarial.append(-_patch_mean(logits.chunk(2)[1], mask.chunk(2)[1]))
        for feature, valid in head[:-1]:
            real, fake = feature.chunk(2)
            matching.append(_patch_mean((fake - real.detach()).abs(), valid[:len(real)]))
    return torch.stack(adversarial).mean(), torch.stack(matching).mean()
