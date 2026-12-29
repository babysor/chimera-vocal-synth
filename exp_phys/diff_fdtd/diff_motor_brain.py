"""Strictly pre-phonation Chimera motor planner, with no acoustic inputs."""
from __future__ import annotations

import math

if __package__:
    from .waveguide_cuda import WALL_CHEEK, torch
else:
    from waveguide_cuda import WALL_CHEEK, torch

# Keep the package and its NumPy oracles importable without PyTorch.
_Module = torch.nn.Module if torch is not None else object
FEAT_DIM = 31


class _MotorBlock(_Module):
    """Noncausal dilated depthwise temporal convolution and channel mixing."""

    def __init__(self, ch, dilation):
        super().__init__()
        nn = torch.nn
        self.conv = nn.Conv1d(ch, ch, 7, dilation=dilation, padding=3 * dilation, groups=ch)
        self.mix = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, 4 * ch),
                                 nn.GELU(), nn.Linear(4 * ch, ch))
        self.scale = nn.Parameter(torch.full((ch,), .1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.scale * self.mix(h)


def _logit(x):
    return math.log(x / (1 - x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DiffMotorBrain(_Module):
    """Plan features [B,F,31] at 100 Hz plus pre-phonation conditioning only.

    base_f0 [B] is the daemon's positive pitch anchor in Hz. is_female [B]
    defaults to the raw Chimera body flag. Speaker keys 1..n_speakers are
    train identities. Missing, unseen and zero keys have zero embedding.
    Outputs are physical inputs to DiffGlottis and DiffFDTDTract. Neither
    recordings nor features of generated audio enter this network.
    """

    def __init__(self, ch=192, n_blocks=6, n_sections=22, K_basis=10, n_speakers=0):
        if torch is None:
            raise ImportError("DiffMotorBrain requires PyTorch")
        super().__init__()
        if not 1 <= K_basis <= n_sections or n_speakers < 0 or ch < 1 or n_blocks < 1:
            raise ValueError("invalid motor dimensions")
        nn = torch.nn
        self.n_sections, self.K_basis = n_sections, K_basis
        self.register_buffer("feat_mean", torch.zeros(FEAT_DIM))
        self.register_buffer("feat_std", torch.ones(FEAT_DIM))
        self.speaker = nn.Embedding(n_speakers + 1, 16, padding_idx=0)
        self.in_proj = nn.Linear(FEAT_DIM + 2 + self.speaker.embedding_dim, ch)
        self.blocks = nn.Sequential(*[_MotorBlock(ch, 2 ** (i % 5)) for i in range(n_blocks)])
        self.norm = nn.LayerNorm(ch)
        self.motor = nn.Linear(ch, K_basis + n_sections + 5)
        self.body = nn.Linear(ch, 5)
        # Small nonzero heads keep the first backward connected to every block.
        for head in (self.motor, self.body):
            nn.init.normal_(head.weight, std=1e-3)
            nn.init.zeros_(head.bias)

        # Orthonormal low spatial frequencies along the glottis-to-lips axis.
        k = torch.arange(K_basis, dtype=torch.float32)[:, None]
        x = (torch.arange(n_sections, dtype=torch.float32) + .5) / n_sections
        basis = torch.cos(math.pi * k * x) * math.sqrt(2 / n_sections)
        basis[0] /= math.sqrt(2)
        self.register_buffer("basis", basis)
        taps = torch.arange(-3, 4, dtype=torch.float32)
        kernel = torch.exp(-.5 * taps.square())
        self.register_buffer("gaussian", (kernel / kernel.sum()).view(1, 1, -1))
        self.area_bias = _logit(math.log(2.1 / .04) / math.log(8. / .04))

        # Bounded passive wall R,M,K (CGS) and lip R,L scales.
        lo = (300., 1., 1e5, .5, .5)
        hi = (2000., 4.5, 8e5, 2., 2.)
        neutral = (*WALL_CHEEK, 1., 1.)
        bias = [_logit((v - a) / (b - a)) for a, b, v in zip(lo, hi, neutral)]
        self.register_buffer("body_lo", torch.tensor(lo))
        self.register_buffer("body_span", torch.tensor(hi) - self.body_lo)
        self.register_buffer("body_bias", torch.tensor(bias))

    def count_params(self):
        return count_params(self)

    def set_norm(self, mean, std):
        """Copy train-only frame statistics, with a floor for constant channels."""
        for buf, value in ((self.feat_mean, mean), (self.feat_std, std)):
            t = torch.as_tensor(value, dtype=buf.dtype, device=buf.device)
            if t.shape != (FEAT_DIM,) or not torch.isfinite(t).all():
                raise ValueError("expected 31 finite feature statistics")
            if buf is self.feat_std and (t < 0).any():
                raise ValueError("negative standard deviation")
            buf.copy_(t.detach())
        self.feat_std.clamp_min_(1e-4)

    def _smooth(self, x):
        # Symmetric 10 ms Gaussian, replicated endpoints. Fold channels into
        # the batch so all trajectories share a single fixed convolution.
        b, f, c = x.shape
        y = x.transpose(1, 2).reshape(b * c, 1, f)
        y = torch.nn.functional.pad(y, (3, 3), mode="replicate")
        y = torch.nn.functional.conv1d(y, self.gaussian)
        return y.view(b, c, f).transpose(1, 2)

    def forward(self, plan_features, base_f0, is_female=None, spk_id=None):
        if plan_features.ndim != 3 or plan_features.size(2) != FEAT_DIM or not plan_features.size(1):
            raise ValueError("expected plan_features [B,F,31]")
        b, f, _ = plan_features.shape
        if base_f0.shape != (b,):
            raise ValueError("expected base_f0 [B]")
        if is_female is None:
            is_female = plan_features[:, 0, -1]
        if spk_id is None:
            spk_id = base_f0.new_zeros((b,), dtype=torch.long)
        if is_female.shape != (b,) or spk_id.shape != (b,):
            raise ValueError("expected is_female and spk_id [B]")
        known = (spk_id > 0) & (spk_id < self.speaker.num_embeddings)
        spk = self.speaker(torch.where(known, spk_id, 0)).tanh()
        cond = torch.cat((torch.log2(base_f0[:, None] / 150.), is_female[:, None], spk), dim=1)
        x = (plan_features - self.feat_mean) / self.feat_std
        x = self.in_proj(torch.cat((x, cond[:, None, :].expand(-1, f, -1)), dim=2))
        h = self.norm(self.blocks(x))
        body = self.body_lo + self.body_span * torch.sigmoid(self.body(h.mean(1)) + self.body_bias)
        coeff, local, source = self._smooth(self.motor(h)).split(
            (self.K_basis, self.n_sections, 5), dim=-1)
        # Bound log-area after adding local constriction detail to the DCT.
        logits = self.area_bias + coeff @ self.basis + .75 * torch.tanh(local)
        log_area = math.log(.04) + math.log(8. / .04) * torch.sigmoid(logits)
        area = log_area.exp().clamp(.04, 8.)  # guard endpoint roundoff only

        pitch, level, opening, closing, breath = source.unbind(-1)
        delta_st = 8. * torch.tanh(pitch / 4.)
        f0 = base_f0[:, None] * torch.exp2(delta_st / 12.)
        amp = 450. * torch.sigmoid(level + _logit(180. / 450.))
        oq = .38 + .47 * torch.sigmoid(opening)
        skew = .48 + .34 * torch.sigmoid(closing)
        asp = .35 * torch.sigmoid(breath + _logit(.04 / .35))
        return {"area_frames": area, "glottal_ctrl": torch.stack((f0, amp, oq, skew, asp), -1),
                "wall_params": body[:, :3], "rad_params": body[:, 3:]}


def smoothness_loss(outputs):
    """Mean squared finite differences at motor knots and spatial curvature."""
    log_a = outputs["area_frames"].log()
    f0, _, oq, skew, _ = outputs["glottal_ctrl"].unbind(-1)
    voice = torch.stack((12. * torch.log2(f0), oq, skew), dim=-1)
    loss = log_a.new_zeros(())
    for order in (1, 2):
        if log_a.size(1) > order:
            loss = loss + log_a.diff(n=order, dim=1).square().mean()
            loss = loss + voice.diff(n=order, dim=1).square().mean()
    if log_a.size(2) > 2:
        loss = loss + log_a.diff(n=2, dim=2).square().mean()
    return loss
