"""Noncausal 100 Hz motor planning, completed before phonation."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _zero_pad(x, pad):
    return x if pad is None else x.masked_fill(pad, 0.)


def _rope_tables(length, head_dim, device=None):
    # A cache grown during inference must also be usable in a later backward pass.
    with torch.inference_mode(False):
        freqs = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
        positions = torch.arange(length, device=device, dtype=torch.float32)
        angles = torch.outer(positions, 10000. ** (-freqs / head_dim))
        return angles.cos(), angles.sin()


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class _Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, rope, keys, pad):
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        h = F.scaled_dot_product_attention(
            _rotate(q, *rope), _rotate(k, *rope), v, attn_mask=keys,
            dropout_p=self.dropout.p if self.training else 0.)
        h = h.transpose(1, 2).reshape(b, t, d)
        # Mask queries after projection, avoiding a quadratic [B,T,T] mask.
        return _zero_pad(self.dropout(self.out(h)), pad)


class _ConvModule(nn.Module):
    def __init__(self, dim, kernel_size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.point_in = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.group_norm = nn.GroupNorm(math.gcd(8, dim // 2), dim)
        self.point_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad):
        h = F.glu(self.point_in(self.norm(x)), dim=-1)
        h = self.depthwise(_zero_pad(h, pad).transpose(1, 2)).transpose(1, 2)
        h = _zero_pad(h, pad)
        # Treat each frame as a separate GroupNorm sample, even for T=1.
        h = self.group_norm(h.flatten(0, 1)).reshape_as(h)
        return _zero_pad(self.dropout(self.point_out(F.silu(h))), pad)


def _ffn(dim, mult, dropout):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, mult * dim), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(mult * dim, dim), nn.Dropout(dropout))


class _ConformerBlock(nn.Module):
    def __init__(self, dim, heads, mult, kernel_size, dropout, spk_dim):
        super().__init__()
        self.film = nn.Linear(spk_dim, 2 * dim) if spk_dim else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.ffn1 = _ffn(dim, mult, dropout)
        self.attn = _Attention(dim, heads, dropout)
        self.conv = _ConvModule(dim, kernel_size, dropout)
        self.ffn2 = _ffn(dim, mult, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, rope, keys, pad, cond):
        if cond is not None:
            scale, shift = self.film(cond).unsqueeze(1).chunk(2, dim=-1)
            x = x * (1. + scale) + shift
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x, rope, keys, pad)
        x = x + self.conv(x, pad)
        x = x + 0.5 * self.ffn2(x)
        return _zero_pad(self.norm(x), pad)


class ConformerMotorBackboneV4(nn.Module):
    """Map [B,F,in_dim] frames to [B,F,out_dim] motor residuals.

    Defaults use 30 plan features, 42 base-physics features and a separate
    20-coordinate speaker code. The 23 residuals are 14 slow and 9 fast
    controls. Set out_dim=None for normalized hidden frames without a head.
    """

    def __init__(self, in_dim=72, out_dim=23, *, d_model=256, n_layers=6, n_heads=4,
                 mult=2, kernel_size=7, dropout=0.0, spk_dim=20, zero_init_out=True,
                 grad_checkpoint=False):
        super().__init__()
        if min(in_dim, d_model, n_layers, n_heads, mult) < 1 or d_model % (2 * n_heads):
            raise ValueError("expected positive dimensions and an even RoPE dimension per head")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        if (out_dim is not None and out_dim < 1) or (spk_dim is not None and spk_dim < 0):
            raise ValueError("expected positive out_dim and nonnegative spk_dim when provided")
        self.spk_dim = spk_dim
        self.grad_checkpoint = grad_checkpoint
        self.head_dim = d_model // n_heads
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            _ConformerBlock(d_model, n_heads, mult, kernel_size, dropout, spk_dim)
            for _ in range(n_layers))
        self.out_proj = nn.Linear(d_model, out_dim) if out_dim is not None else nn.Identity()
        if out_dim is not None and zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

        cos, sin = _rope_tables(256, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, mask=None, cond=None):
        """True means valid in mask [B,F]. Optional cond [B,spk_dim] drives FiLM."""
        if x.ndim != 3 or x.size(-1) != self.in_proj.in_features or not x.size(1):
            raise ValueError("expected x [B,F,in_dim] with F > 0")
        b, t, _ = x.shape
        if cond is not None and (not self.spk_dim or cond.shape != (b, self.spk_dim)):
            raise ValueError("expected cond [B,spk_dim] with speaker conditioning enabled")
        pad = keys = None
        if mask is not None:
            if mask.shape != (b, t) or mask.dtype != torch.bool:
                raise ValueError("expected boolean mask [B,F]")
            pad = ~mask[..., None]
            # SDPA sees at least one key per row. All queries of an empty
            # sequence are discarded, including any output projection bias.
            keys = (mask | ~mask.any(1, keepdim=True))[:, None, None, :]

        x = self.in_proj(_zero_pad(x, pad))
        if t > self.rope_cos.size(0):
            size = max(t, 2 * self.rope_cos.size(0))
            self.rope_cos, self.rope_sin = _rope_tables(size, self.head_dim, x.device)
        rope = self.rope_cos[:t].to(x.dtype), self.rope_sin[:t].to(x.dtype)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, rope, keys, pad, cond, use_reentrant=False)
            else:
                x = block(x, rope, keys, pad, cond)
        return _zero_pad(self.out_proj(x), pad)
