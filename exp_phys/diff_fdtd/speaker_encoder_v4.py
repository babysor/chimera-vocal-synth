"""Pre-phonation enrollment from log-mel clips and optional reference statistics."""
from __future__ import annotations

import math

import torch
from torch import nn


class _SEBlock(nn.Module):
    """Dilated residual TDNN with per-clip, valid-frame channel gates."""

    def __init__(self, channels, dilation):
        super().__init__()
        hidden = 2 * channels
        squeeze = max(1, channels // 4)
        self.expand = nn.Sequential(nn.Linear(channels, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.depthwise = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation,
                                   groups=hidden)
        self.project = nn.Sequential(nn.Linear(hidden, channels), nn.LayerNorm(channels), nn.SiLU())
        self.se = nn.Sequential(nn.Linear(channels, squeeze), nn.SiLU(),
                                nn.Linear(squeeze, channels), nn.Sigmoid())

    def forward(self, x, pad, count):
        # Pointwise biases can reintroduce nonzero padding before the temporal filter.
        h = self.expand(x).masked_fill(pad, 0.)
        h = self.depthwise(h.transpose(1, 2)).transpose(1, 2)
        h = self.project(h).masked_fill(pad, 0.)
        gate = self.se(h.sum(1) / count)
        return x + h * gate[:, None]


class PhysicalSpeakerEncoderV4(nn.Module):
    """Encode [B,K,T,80] enrollment mels into static physical residuals.

    True mask entries denote valid frames or clips. The default 20 coordinates
    follow V3, with tract length first. The pooled code is the raw delta before
    parameter-specific bounds. No body profile or waveform is produced here.
    """

    def __init__(self, ref_mean=None, ref_std=None, *, out_dim=20, channels=96,
                 l_cm_rel_bound=0.03):
        super().__init__()
        if out_dim < 1 or channels < 1:
            raise ValueError("out_dim and channels must be positive")
        if not math.isfinite(l_cm_rel_bound) or l_cm_rel_bound < 0:
            raise ValueError("l_cm_rel_bound must be finite and nonnegative")
        self.out_dim = out_dim
        self.l_cm_rel_bound = float(l_cm_rel_bound)
        mean = torch.zeros(162) if ref_mean is None else torch.as_tensor(ref_mean, dtype=torch.float32)
        std = torch.ones(162) if ref_std is None else torch.as_tensor(ref_std, dtype=torch.float32)
        if (mean.shape != (162,) or std.shape != (162,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("expected finite ref_mean and nonnegative ref_std of shape [162]")
        self.register_buffer("ref_mean", mean.detach().clone())
        self.register_buffer("ref_std", std.detach().clamp_min(1e-4))

        # All LayerNorms operate on channels at one frame (or one clip) at a time.
        self.stem = nn.Conv1d(80, channels, 5, padding=2)
        self.stem_norm = nn.Sequential(nn.LayerNorm(channels), nn.SiLU())
        self.blocks = nn.ModuleList(_SEBlock(channels, d) for d in (1, 2))
        self.mix = nn.Sequential(nn.Linear(3 * channels, channels),
                                 nn.LayerNorm(channels), nn.SiLU())
        self.attention = nn.Sequential(nn.Linear(channels, channels), nn.Tanh(),
                                       nn.Linear(channels, channels, bias=False))
        hidden = 4 * channels
        self.project = nn.Sequential(nn.Linear(2 * channels + 162, hidden),
                                     nn.LayerNorm(hidden), nn.SiLU())
        self.head = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _pool(self, x, pad):
        """Channel-wise attentive mean and standard deviation over time."""
        logits = self.attention(x)
        # A finite sentinel keeps softmax defined even on an entirely empty clip.
        logits = logits.masked_fill(pad, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=1).masked_fill(pad, 0.)
        mean = (weights * x).sum(1)
        var = (weights * (x - mean[:, None]).square()).sum(1)
        # Keep the derivative finite for single-frame and constant clips.
        return torch.cat((mean, var.clamp_min(1e-6).sqrt()), dim=-1)

    def _encode(self, mel, mel_mask, ref_stats, clip_mask):
        if mel.ndim != 4 or mel.size(-1) != 80 or not mel.size(1) or not mel.size(2):
            raise ValueError("expected mel [B,K,T,80] with K,T > 0")
        b, k, t, _ = mel.shape
        if mel_mask.shape != (b, k, t) or mel_mask.dtype != torch.bool:
            raise ValueError("expected boolean mel_mask [B,K,T]")
        if ref_stats is not None and ref_stats.shape != (b, k, 162):
            raise ValueError("expected ref_stats [B,K,162]")
        if clip_mask is not None:
            if clip_mask.shape != (b, k) or clip_mask.dtype != torch.bool:
                raise ValueError("expected boolean clip_mask [B,K]")
            mel_mask = mel_mask & clip_mask[..., None]

        valid = mel_mask.reshape(b * k, t, 1)
        pad = ~valid
        count = valid.sum(1)
        empty = count == 0
        count = count.clamp_min(1)
        x = mel.reshape(b * k, t, 80).masked_fill(pad, 0.)
        x = self.stem(x.transpose(1, 2)).transpose(1, 2)
        levels = [self.stem_norm(x).masked_fill(pad, 0.)]
        for block in self.blocks:
            levels.append(block(levels[-1], pad, count))
        pooled = self._pool(self.mix(torch.cat(levels, dim=-1)), pad)
        if ref_stats is None:
            stats = pooled.new_zeros(b * k, 162)
        else:
            stats = (ref_stats.reshape(b * k, 162) - self.ref_mean) / self.ref_std
            stats = stats.masked_fill(empty, 0.).to(pooled.dtype)
        h = self.project(torch.cat((pooled, stats), dim=-1))
        # Retain the V3 per-clip code range for the speaker prior.
        codes = 2. * self.head(h).tanh()
        codes = codes.masked_fill(empty, 0.).reshape(b, k, self.out_dim)
        return codes, ~empty.reshape(b, k)

    def encode_clips(self, mel, mel_mask, ref_stats=None):
        """Return [B,K,out_dim] codes. Optional [B,K,162] stats are unnormalized."""
        return self._encode(mel, mel_mask, ref_stats, None)[0]

    def bounded_l_cm_delta(self, raw_l_cm):
        """Fractional change in tract length, bounded to ±3% by default."""
        return self.l_cm_rel_bound * raw_l_cm.tanh()

    @staticmethod
    def l_cm_anchor_loss(z_mean, l_idx=0, weight=1.0):
        """Anchor the raw length coordinate to zero before tanh saturation."""
        return weight * z_mean[:, l_idx].square().mean()

    def forward(self, mel, mel_mask, ref_stats=None, clip_mask=None):
        """Average nonempty, selected clips. No valid clips gives a neutral residual."""
        codes, valid = self._encode(mel, mel_mask, ref_stats, clip_mask)
        z = codes.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return dict(z_per_clip=codes, z_mean=z, raw_delta=z, l_cm_penalty=self.l_cm_anchor_loss(z))
