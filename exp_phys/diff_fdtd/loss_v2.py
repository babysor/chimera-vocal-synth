"""48 kHz reconstruction, voiced anti-grain guard and optional *live* GAN.

All reductions give each utterance equal weight. The only pretrained network
here is WavLM. Its parameters are frozen, its waveform Jacobian is live.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

_Module = torch.nn.Module if torch is not None else object
FS, HOP, WINDOW = 48000, 480, 1920
FFTS = (256, 512, 1024, 2048)
WEIGHTS = dict(mrstft=1., mel=.5, pitch=.10, bce_v=.20, ssl=.5,
               level=.15, grain=.20, smooth=.02, prior=.01)


def mel_matrix():
    """80 discrete unit-sum HTK triangles, rows indexed by Mel channel."""
    m = 2595 * np.log10(1 + np.array([50., 16000.]) / 700)
    edges = 700 * (10 ** (np.linspace(*m, 82) / 2595) - 1)
    freq = np.fft.rfftfreq(2048, 1 / FS)[:, None]
    ramp = (freq - edges[:-1]) / np.diff(edges)
    bank = np.minimum(ramp[:, :-1], 1 - ramp[:, 1:]).clip(min=0).T
    return bank / bank.sum(1, keepdims=True)


def grain_penalty(delta_d, delta_f, delta_r):
    """Shared pointwise NumPy/Torch penalty before masking."""
    return ((abs(delta_d) - .5).clip(0., None) + (delta_f - .2).clip(0., None)
            + 2 * (-delta_r - .05).clip(0., None))


def grain_numpy(delta_d, delta_f, delta_r, voiced):
    """NumPy oracle for [F] or [B,F] matched-window deltas."""
    values = grain_penalty(np.asarray(delta_d), np.asarray(delta_f), np.asarray(delta_r))
    valid = np.asarray(voiced, dtype=bool)
    if values.shape != valid.shape:
        raise ValueError("grain and voicing axes must match")
    return np.mean(np.where(valid, values, 0.).sum(-1) / valid.sum(-1).clip(min=1))


def _mask(lengths, width):
    return torch.arange(width, device=lengths.device)[None] < lengths[:, None]


def _mean(values, mask):
    return (values.masked_fill(~mask, 0.).sum(1) / mask.sum(1).clamp_min(1)).mean()


def _log(x):
    return (x + 1e-5).log()


def _stft(x, window, hop):
    c = torch.stft(x, window.numel(), hop, window=window, center=False,
                   return_complex=True)
    return (c.real.square() + c.imag.square() + 1e-12).sqrt().transpose(1, 2)


def _periodicity(frames, lag):
    """r(k*) at a single measured lag per complete 40 ms window."""
    x = frames - frames.mean(-1, keepdim=True)
    idx = torch.arange(WINDOW, device=x.device) + lag[..., None]
    keep = idx < WINDOW
    a = x * keep
    b = x.gather(-1, idx.clamp_max(WINDOW - 1)) * keep
    return 2 * (a * b).sum(-1) / (a.square().sum(-1) + b.square().sum(-1) + 1e-9)


def pitch_targets(x, lengths):
    """GPU FFT autocorrelation with exact overlap energies, lags 115..872.

    A complete window starting at hop j labels knot j+2. Invalid edge knots
    have a separate mask and never enter a target reduction or enrollment.
    """
    n_fft = 1 << (x.size(1) - 1).bit_length()
    spec = torch.fft.rfft(x, n=n_fft)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / FS, device=x.device)
    xh = torch.fft.irfft(spec * (freqs >= 65.0), n=n_fft)[:, :x.size(1)]
    frames = xh.unfold(1, WINDOW, HOP)
    valid = _mask((lengths - WINDOW) // HOP + 1, frames.size(1))
    rms = frames.norm(dim=-1) / math.sqrt(WINDOW)
    a = frames - frames.mean(-1, keepdim=True)
    ps = F.pad(a.square().cumsum(-1), (1, 0))
    lags = torch.arange(115, 873, device=x.device)
    energy = ps[..., WINDOW - lags] + (ps[..., -1:] - ps[..., lags])
    corr = torch.fft.irfft(torch.fft.rfft(a, n=4096).abs().square(), n=4096)
    r = 2 * corr[..., 115:873] / (energy + 1e-9)
    local = (r[..., 1:-1] > r[..., :-2]) & (r[..., 1:-1] >= r[..., 2:])
    r_loc = r[..., 1:-1].masked_fill(~local, -2.0)
    peak, best_loc = r_loc.max(-1)
    has_peak = peak > 0.0
    peaks = local & (r[..., 1:-1] >= .9 * peak[..., None]) & has_peak[..., None]
    first = peaks.to(torch.int32).argmax(-1) + 1
    pick = torch.where(has_peak, first, best_loc + 1)
    rho = r.gather(-1, pick[..., None]).squeeze(-1).masked_fill(~has_peak, 0.0)
    lag = pick + 115
    voiced = valid & has_peak & (rho >= .55) & (rms >= .04 * rms.masked_fill(~valid, 0.).amax(1, keepdim=True))
    width = (x.size(1) + HOP - 1) // HOP

    def knots(value):
        return F.pad(value.masked_fill(~valid, 0), (2, width - value.size(1) - 2))

    return dict(f0=knots(FS / lag.float()), voiced=knots(voiced),
                pitch_valid=knots(valid), lag=knots(lag), rho=knots(rho))


def _kaiser():
    t = np.arange(-127, 128)
    h = (2 * 7500 / FS) * np.sinc((2 * 7500 / FS) * t) * np.kaiser(255, 8.6)
    return torch.tensor(h / h.sum(), dtype=torch.float32).view(1, 1, -1)


class WavLM7Match(_Module):
    def __init__(self, device):
        super().__init__()
        phys = str(Path(__file__).resolve().parents[1])
        if phys not in sys.path:
            sys.path.insert(0, phys)
        # Match eval_harness's shared pretrained feature cache on the host.
        os.environ.setdefault("HF_HOME", str(Path(phys).parent / ".cache/hf"))
        from gan_discriminator import _load_frozen_wavlm7
        self.wavlm = _load_frozen_wavlm7(device).requires_grad_(False).eval()
        self.register_buffer("sinc", _kaiser().to(device))
        self.targets = {}

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()
        return self

    def features(self, wav, sizes):
        # Symmetric FIR padding removes all 127 samples of group delay.
        down = F.conv1d(wav[:, None], self.sinc, padding=127, stride=3).squeeze(1)
        # WavLM-base-plus uses temporal GroupNorm. Run only its convolutional
        # frontend on native lengths, before padding and batching the transformer.
        conv = []
        for row, size in zip(down, sizes):
            w = row[:(size + 2) // 3]
            w = (w - w.mean()) / w.std().clamp_min(1e-6)
            conv.append(self.wavlm.feature_extractor(w[None])[0].transpose(0, 1))
        lengths = [len(t) for t in conv]
        padded = torch.nn.utils.rnn.pad_sequence(conv, batch_first=True)
        mask = _mask(torch.tensor(lengths, device=wav.device), padded.size(1))
        # Run the 7 encoder layers explicitly (transformers 5.x drops hidden_states on direct encoder calls).
        h, _ = self.wavlm.feature_projection(padded)
        enc = self.wavlm.encoder
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)
        h = enc.layer_norm(h + enc.pos_conv_embed(h))
        hs = [h]
        position_bias = None
        for i, layer in enumerate(enc.layers):
            h, position_bias = layer(h, attention_mask=mask, position_bias=position_bias, index=i)
            hs.append(h)
        lo = (hs[1].float() + hs[2].float() + hs[3].float()) / 3
        mid = (hs[5].float() + hs[6].float() + hs[7].float()) / 3
        return torch.cat((lo, mid), -1), mask, lengths

    def forward(self, y, x, sizes, ids, use_cache=True):
        if use_cache:
            missing = [i for i, uid in enumerate(ids) if uid not in self.targets]
            if missing:
                with torch.no_grad():
                    feat, _, counts = self.features(x[missing], [sizes[i] for i in missing])
                    for i, row, n in zip(missing, feat, counts):
                        self.targets[ids[i]] = row[:n].detach().clone()
            target = torch.nn.utils.rnn.pad_sequence([self.targets[uid] for uid in ids], batch_first=True)
        else:
            with torch.no_grad():
                target, _, _ = self.features(x, sizes)
        pred, valid, _ = self.features(y, sizes)
        if pred.shape != target.shape:
            raise ValueError("inconsistent target SSL cache")
        cosine = F.cosine_similarity(pred.unflatten(-1, (2, 768)),
                                     target.unflatten(-1, (2, 768)), dim=-1)
        return _mean(1. - cosine.mean(-1), valid)


def _tilt_flatness(power):
    step = FS / 2048
    high = power[..., math.ceil(4000 / step):math.floor(14000 / step) + 1]
    low = power[..., math.ceil(300 / step):math.floor(3000 / step) + 1]
    return (_log(high.sum(-1)) - _log(low.sum(-1)),
            _log(high).mean(-1) - _log(high.mean(-1)))


class LossV2(_Module):
    """Inputs y = fixed_gain * physical_pcm and x = native _read_audio."""
    def __init__(self, device):
        super().__init__()
        self.ssl = WavLM7Match(device)
        self.register_buffer("mel_bank", torch.tensor(mel_matrix(), dtype=torch.float32, device=device))
        for n in FFTS:
            self.register_buffer(f"hann{n}", torch.hann_window(n, periodic=True, device=device))

    def forward(self, y, batch, controls, smooth, prior, use_cache=True):
        x, lengths = batch["pcm"], batch["lengths"]
        y = y.masked_fill(~_mask(lengths, y.size(1)), 0.)
        mr = y.new_zeros(())
        for n in FFTS:
            win = getattr(self, f"hann{n}")
            my, mx = _stft(y, win, n // 4), _stft(x, win, n // 4)
            counts = (lengths - n) // (n // 4) + 1
            valid = _mask(counts, my.size(1))
            my = my.masked_fill(~valid[..., None], 0.)
            mx = mx.masked_fill(~valid[..., None], 0.)
            ratio = (my - mx).norm(dim=(1, 2)) / (mx.norm(dim=(1, 2)) + 1e-9)
            mr = mr + ratio.mean() + _mean((_log(my) - _log(mx)).abs().mean(-1), valid)
        # Reuse the complete 2048 windows for both Mel and grain spectra.
        py, px = my.square(), mx.square()
        mel = _mean((_log(py @ self.mel_bank.T) - _log(px @ self.mel_bank.T)).abs().mean(-1), valid)
        dy, fy = _tilt_flatness(py)
        dx, fx = _tilt_flatness(px)
        wy, wx = y.unfold(1, WINDOW, HOP), x.unfold(1, WINDOW, HOP)
        centers = slice(2, 2 + wy.size(1))
        pitch_valid = batch["pitch_valid"]
        voiced = batch["voiced"] & pitch_valid
        level = _mean((_log(wy.norm(dim=-1) / math.sqrt(WINDOW))
                       - _log(wx.norm(dim=-1) / math.sqrt(WINDOW))).abs(), pitch_valid[:, centers])
        pitch = _mean(12 * (controls["f0_hz"] / batch["f0"].masked_fill(~voiced, 1.)).log2().abs(),
                      voiced)
        bce = _mean(F.binary_cross_entropy_with_logits(controls["v_logit"], voiced.float(),
                                                       reduction="none"), pitch_valid)
        # Each 40 ms center gets its nearest *valid* 2048-sample spectrum.
        time = torch.arange(wy.size(1), device=y.device) * HOP + WINDOW // 2
        nearest = ((time - 1024 + 256) // 512).clamp_min(0)
        idx = torch.minimum(nearest, (counts[:, None] - 1).clamp_min(0))
        dr = _periodicity(wy, batch["lag"][:, centers]) - batch["rho"][:, centers]
        guard = grain_penalty((dy - dx).gather(1, idx), (fy - fx).gather(1, idx), dr)
        grain_mask = voiced[:, centers] & (counts > 0)[:, None]
        terms = dict(mrstft=mr / len(FFTS), mel=mel, pitch=pitch, bce_v=bce,
                     ssl=self.ssl(y, x, batch["sizes"], batch["ids"], use_cache=use_cache),
                     level=level, grain=_mean(guard, grain_mask), smooth=smooth, prior=prior)
        terms["loss"] = sum(terms[name] * weight for name, weight in WEIGHTS.items())
        for key, mask in (("pitch", voiced), ("grain", grain_mask), ("level", pitch_valid),
                          ("bce_v", pitch_valid), ("mel", valid)):
            terms["empty_" + key] = (~mask.any(1)).sum()
        return terms


class _PatchHead(_Module):
    """Compact period or spectral head, preserving intermediate feature maps."""
    def __init__(self, *, period=None, nfft=None):
        super().__init__()
        nn = torch.nn
        self.period, self.nfft = period, nfft
        if nfft:
            self.register_buffer("window", torch.hann_window(nfft))
        channels = (1, 8, 24, 48, 64, 1)
        self.layers = nn.ModuleList()
        for i, (a, b) in enumerate(zip(channels, channels[1:])):
            stride = (1, 1) if b == 1 else ((4, 1) if period else (2, 2))
            kernel = (5, 1) if period else (3, 3)
            self.layers.append(nn.Conv2d(a, b, kernel, stride, padding=tuple(k // 2 for k in kernel)))

    def forward(self, wav, lengths):
        if self.period:
            p = self.period
            z = F.pad(wav, (0, -wav.size(1) % p)).view(len(wav), 1, -1, p)
            lengths = (lengths + p - 1) // p
        else:
            hop = self.nfft // 4
            z = _stft(wav, self.window, hop).log1p()[:, None]
            lengths = (1 + (lengths - self.nfft) // hop).clamp_min(0)
            z = z * _mask(lengths, z.size(2))[:, None, :, None]
        features = []
        for layer in self.layers:
            z = layer(z)
            if layer is not self.layers[-1]:
                z = F.leaky_relu(z, .1)
            stride = layer.stride[0]
            lengths = (lengths + stride - 1) // stride
            mask = _mask(lengths, z.size(2))[:, None, :, None]
            z = z * mask
            features.append((z, mask))
        return features


class OnlineMultiScaleDisc(_Module):
    """Fresh 48/24 kHz MPD and MRD heads. Real and fake share one DDP call."""
    def __init__(self):
        super().__init__()
        self.scales = torch.nn.ModuleList(torch.nn.ModuleList([
            _PatchHead(period=3), _PatchHead(period=7),
            _PatchHead(nfft=512), _PatchHead(nfft=1024),
        ]) for _ in range(2))

    def forward(self, x, y, lengths):
        wav = torch.cat((x, y))
        sizes = lengths.repeat(2)
        wav = wav * _mask(sizes, wav.size(1))
        outputs = []
        for i, heads in enumerate(self.scales):
            if i:
                wav = F.avg_pool1d(wav[:, None], 2, 2).squeeze(1)
                sizes = sizes // 2
                wav = wav * _mask(sizes, wav.size(1))
            outputs.extend(head(wav, sizes) for head in heads)
        return outputs


def _patch_mean(x, mask):
    return _mean(x.mean((1, 3)), mask[:, 0, :, 0])


def discriminator_loss(outputs):
    losses = []
    for head in outputs:
        score, mask = head[-1]
        real, fake = score.chunk(2)
        valid = mask[:len(real)]
        losses.append(_patch_mean(F.relu(1 - real) + F.relu(1 + fake), valid))
    return torch.stack(losses).mean()


def generator_gan_loss(outputs):
    adversarial, matching = [], []
    for head in outputs:
        logits, mask = head[-1]
        adversarial.append(-_patch_mean(logits.chunk(2)[1], mask.chunk(2)[1]))
        for feature, valid in head[:-1]:
            real, fake = feature.chunk(2)
            matching.append(_patch_mean((fake - real.detach()).abs(), valid[:len(real)]))
    return torch.stack(adversarial).mean(), torch.stack(matching).mean()
