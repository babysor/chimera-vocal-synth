"""Static, pre-phonation effective anatomy from disjoint speaker enrollment."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

_Module = torch.nn.Module if torch is not None else object
# L, phi, wall R/M/K, radiation R/L, fossa Hz/Q, nasal scale,
# Fref, OQ0, skew0, A0, leak, P0. The column order is the solver ABI.
BODY_BOUNDS = np.array([
    (14, 17.1, 20), (.44, .51, .56),
    (300, 800, 2000), (1, 2.1, 4.5), (1e5, 3e5, 8e5),
    (.5, 1, 2), (.5, 1, 2), (3500, 4500, 5500), (2, 4, 8), (.6, 1, 1.6),
    (75, 150, 280), (.45, .61, .76), (.50, .65, .78),
    (.05, .13, .26), (0, .004, .025), (4, 8, 14),
], dtype=np.float64)
BODY_BOUNDS_SPOKEN = np.array([
    (14, 17.1, 20), (.44, .51, .56),
    (600, 1400, 2600), (1, 2.1, 4.5), (1e5, 3e5, 8e5),
    (.5, 1, 2), (.25, .50, 1.50), (3500, 4500, 5500), (2, 4, 8), (.6, 1, 1.6),
    (75, 150, 280), (.45, .61, .76), (.50, .65, .78),
    (.05, .13, .26), (0, .004, .025), (4, 8, 14),
], dtype=np.float64)
_LO, _NEUTRAL, _HI = BODY_BOUNDS.T
_BIAS = np.log((_NEUTRAL - _LO) / (_HI - _NEUTRAL))


def body_numpy(z):
    """Double-precision oracle, including saturation for extreme codes."""
    z = np.asarray(z, dtype=np.float64)
    if z.shape[-1] != 16:
        raise ValueError("expected 16 body coordinates")
    return _LO + (_HI - _LO) * np.exp(-np.logaddexp(0., -(z + _BIAS)))


def text_key(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing transcript")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def recording_keys(row):
    """VCTK mic suffixes and explicit parent IDs identify sibling sources."""
    keys = set()
    for key in ("id", "recording_id", "parent_id", "source_id", "path", "real_flac"):
        if row.get(key):
            stem = Path(str(row[key])).stem.casefold()
            keys.add(re.sub(r"(?:[._-](?:mic|crop|chunk|seg)[_-]?\d+)+$", "", stem))
    return keys


def assert_disjoint_refs(query, refs, panel_texts, *, k=3):
    """Check raw metadata before any reference features are gathered."""
    if len(refs) != k or query["split"] not in ("train", "val"):
        raise ValueError(f"{query['id']}: require {k} references in a known split")
    texts, sources = set(), set()
    for row in (query, *refs):
        key, ids = text_key(row["text"]), recording_keys(row)
        if not row["id"] or not ids or row["speaker"] != query["speaker"] or row["split"] != query["split"]:
            raise ValueError(f"{query['id']}: bad speaker, source or split for {row['id']}")
        if key in panel_texts or key in texts or ids & sources:
            raise ValueError(f"{query['id']}: panel, repeated prompt or sibling {row['id']}")
        if row is not query and not row.get("voiced_support", True):
            raise ValueError(f"{row['id']}: no voiced support")
        texts.add(key)
        sources.update(ids)


def reference_stats(log_mel, mel_mask, f0, voiced, pitch_mask):
    """Pool [...,R,80] and independent [...,F] pitch tracks to [...,162].

    Zero-voicing clips are marked ineligible by the cache builder. No such
    clip is ever fed to the network. Use the midpoint for even medians.
    """
    if (log_mel.shape[-1] != 80 or log_mel.shape[:-1] != mel_mask.shape
            or f0.shape != voiced.shape or f0.shape != pitch_mask.shape
            or f0.shape[:-1] != mel_mask.shape[:-1]):
        raise ValueError("bad enrollment axes")
    m = mel_mask.unsqueeze(-1)
    n = m.sum(-2).clamp_min(1)
    mean = log_mel.masked_fill(~m, 0.).sum(-2) / n
    std = ((log_mel - mean.unsqueeze(-2)).masked_fill(~m, 0.).square().sum(-2) / n).sqrt()
    active = voiced.bool() & pitch_mask
    count = active.sum(-1, keepdim=True)
    ordered = f0.masked_fill(~active, torch.inf).sort(-1).values
    lo = ordered.gather(-1, (count - 1).clamp_min(0) // 2)
    hi = ordered.gather(-1, count // 2)
    median = ((lo.log2() + hi.log2()) * .5).masked_fill(count == 0, 0.)
    fraction = count / pitch_mask.sum(-1, keepdim=True).clamp_min(1)
    return torch.cat((mean, std, median, fraction), -1)


def prior_loss(z_per_clip, z_mean):
    return z_mean.square().mean() + (z_per_clip - z_mean[:, None]).square().mean()


class PhysicalSpeakerEncoder(_Module):
    def __init__(self, mean=None, std=None, *, anchored=False):
        super().__init__()
        self.anchored = bool(anchored)
        self.net = torch.nn.Sequential(torch.nn.Linear(162, 128), torch.nn.GELU(),
                                       torch.nn.Linear(128, 16))
        if self.anchored:
            torch.nn.init.zeros_(self.net[-1].weight)
            torch.nn.init.zeros_(self.net[-1].bias)
            bounds = BODY_BOUNDS_SPOKEN
        else:
            torch.nn.init.normal_(self.net[-1].weight, std=.001)
            torch.nn.init.zeros_(self.net[-1].bias)
            bounds = BODY_BOUNDS
        lo, neutral, hi = bounds.T
        bias = np.log((neutral - lo) / (hi - neutral))
        for name, data in (("lo", lo), ("span", hi - lo), ("bias", bias)):
            self.register_buffer(name, torch.tensor(data, dtype=torch.float32))
        mu = torch.zeros(162) if mean is None else torch.as_tensor(mean).float()
        sd = torch.ones(162) if std is None else torch.as_tensor(std).float()
        if (mu.shape != (162,) or sd.shape != (162,) or not torch.isfinite(mu).all()
                or not torch.isfinite(sd).all() or (sd < 0).any()):
            raise ValueError("expected train-only 162-dimensional statistics")
        self.register_buffer("mean", mu)
        self.register_buffer("std", sd.clamp_min(1e-4))

    def anchor_bias(self, stats):
        b = stats.size(0)
        base_bias = self.bias[None].expand(b, -1).clone()
        if not self.anchored:
            return base_bias
        f0_anchor = (2.0 ** stats[:, :, 160].mean(dim=1)).clamp(75.0, 280.0)
        l_anchor = (17.1 - 2.3 * torch.log2(f0_anchor / 110.0)).clamp(14.3, 19.2)
        fossa_anchor = (4500.0 + 400.0 * torch.log2(f0_anchor / 110.0).clamp(0.0, 1.2)).clamp(4100.0, 5000.0)
        for col, val in ((0, l_anchor), (7, fossa_anchor), (10, f0_anchor)):
            u = ((val - self.lo[col]) / self.span[col]).clamp(1e-3, 1.0 - 1e-3)
            base_bias[:, col] = torch.logit(u)
        return base_bias

    def body_from_z(self, z, base_bias=None):
        bias = self.bias if base_bias is None else base_bias
        return self.lo + self.span * torch.sigmoid(z + bias)

    def encode_stats(self, stats):
        """Same path for cached, already validated per-clip summaries."""
        if stats.ndim != 3 or stats.size(-1) != 162 or not stats.size(1):
            raise ValueError("expected enrollment [B,K,162]")
        raw = self.net((stats - self.mean) / self.std)
        codes = 2.0 * torch.tanh(raw) if self.anchored else raw
        z = codes.mean(1)
        base_bias = self.anchor_bias(stats) if self.anchored else None
        return self.body_from_z(z, base_bias), z, codes

    def forward(self, log_mel, mel_mask, f0, voiced, pitch_mask):
        if log_mel.ndim != 4 or not (mel_mask.any(-1) & (voiced.bool() & pitch_mask).any(-1)).all():
            raise ValueError("each reference requires a complete Mel window and voiced support")
        return self.encode_stats(reference_stats(log_mel, mel_mask, f0, voiced, pitch_mask))


def few_shot_invert_z(encoder, brain, support_stats, support, loss_fn):
    """Fit a single body on two aligned clips, select on a disjoint third.

    support_stats is [3,162] in the same order as support. Each support item
    carries its fixed noise seed. loss_fn(brain, item, z, body) renders through
    the tract and returns the scalar §1 loss excluding Prior. Only z is updated.
    """
    if len(support) != 3 or support_stats.shape != (3, 162) or (support_stats[:, -1] <= 0).any():
        raise ValueError("need three voiced, disjoint support utterances")
    params = list(encoder.parameters()) + list(brain.parameters())
    flags = [p.requires_grad for p in params]
    modes = encoder.training, brain.training
    try:
        encoder.eval()
        brain.eval()
        for p in params:
            p.requires_grad_(False)
        with torch.no_grad():
            initial = encoder.encode_stats(support_stats[None, :2])[1]
        z = initial.clone().requires_grad_()
        optimizer = torch.optim.Adam([z], lr=.03)
        best, score = initial, float("inf")
        with torch.enable_grad():
            for step in range(31):
                with torch.no_grad():
                    metric = float(loss_fn(brain, support[2], z, encoder.body_from_z(z)))
                    if not np.isfinite(metric):
                        raise FloatingPointError("non-finite support selection loss")
                    if metric < score:
                        best, score = z.detach().clone(), metric
                if step == 30:
                    break
                optimizer.zero_grad(set_to_none=True)
                body = encoder.body_from_z(z)
                fit = sum(loss_fn(brain, item, z, body) for item in support[:2]) * .5
                prior = (z - initial).square().mean() + z.square().mean()
                (fit + .01 * prior).backward()
                if z.grad is None or not torch.isfinite(z.grad).all():
                    raise FloatingPointError("invalid support gradient")
                optimizer.step()
        return best
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
        encoder.train(modes[0])
        brain.train(modes[1])
