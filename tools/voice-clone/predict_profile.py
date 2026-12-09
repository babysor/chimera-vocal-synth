#!/usr/bin/env python3
"""PhysicalVoiceEncoder model definition and instant (<0.3s) zero-shot VoiceProfile predictor.

Maps audio features (channel-matched WavLM-SV 512-d + 80-bin Log-Mel mean/std + 6-band share
+ Praat F0/F1-F3/HNR/H1-H2) -> 28-dim normalized CHIMERA VoiceProfile parameters.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from param_space import all_specs, default_u, u_to_profile
from tts_losses import ModernTTSLossEngine, TargetCache

FEAT_DIM = 512 + 80 + 80 + 6 + 6  # 684


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PhysicalVoiceEncoder(nn.Module):
    """Inverse physical encoder: (audio_features, is_female) -> normalized u in (0, 1)^28."""

    def __init__(self, in_dim: int = FEAT_DIM, out_dim: int = 28, hidden: int = 512, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResBlock(hidden, dropout=dropout),
            ResBlock(hidden, dropout=dropout),
            ResBlock(hidden, dropout=dropout),
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor, is_female: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, is_female.unsqueeze(-1)], dim=-1)
        h = self.in_proj(h)
        h = self.blocks(h)
        return torch.sigmoid(self.out_head(h))


def build_feature_vector(
    sv_emb_cm: np.ndarray,
    mel_mean: np.ndarray,
    mel_std: np.ndarray,
    band_db: np.ndarray,
    praat: dict[str, Any],
) -> np.ndarray:
    """Pack utterance acoustic/neural stats into a loudness-invariant 684-d float32 vector."""
    # Center mel_mean so it encodes pure spectral shape, invariant to overall gain
    mel_m = (mel_mean - float(np.mean(mel_mean))) / 15.0
    mel_s = mel_std / 15.0
    bands = band_db / 15.0
    ac = np.array(
        [
            math.log(max(praat["f0_median"], 45.0) / 130.0),
            math.log(max(praat["f1_med"], 200.0) / 500.0),
            math.log(max(praat["f2_med"], 600.0) / 1550.0),
            math.log(max(praat["f3_med"], 1500.0) / 2600.0),
            (praat["hnr_mean"] - 12.0) / 6.0,
            praat["h1h2_mean"] / 8.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            np.asarray(sv_emb_cm, dtype=np.float32),
            np.asarray(mel_m, dtype=np.float32),
            np.asarray(mel_s, dtype=np.float32),
            np.asarray(bands, dtype=np.float32),
            ac,
        ],
        axis=0,
    )


def target_to_feature(t: TargetCache) -> np.ndarray:
    return build_feature_vector(t.sv_emb_cm, t.mel_mean, t.mel_std, t.band_db, t.praat)


@torch.inference_mode()
def predict_profile_from_targets(
    ckpt_path: str | Path,
    targets: list[TargetCache],
    *,
    sex_override: str | None = None,
    name: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Predict a CHIMERA VoiceProfile from 1..N precomputed TargetCache clips in <50 ms."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feat_std"], dtype=np.float32)

    sex = sex_override
    if sex is None:
        votes = [t.praat["sex"] for t in targets]
        sex = "female" if votes.count("female") > len(votes) / 2 else "male"

    feats = np.stack([target_to_feature(t) for t in targets], axis=0)
    feat_avg = feats.mean(axis=0, keepdims=True)
    feat_norm = (feat_avg - mean[None, :]) / np.maximum(std[None, :], 1e-5)

    model = PhysicalVoiceEncoder(
        in_dim=int(ckpt["in_dim"]),
        out_dim=int(ckpt["out_dim"]),
        hidden=int(ckpt.get("hidden", 512)),
        dropout=0.0,
    ).to(dev).eval()
    model.load_state_dict(ckpt["state_dict"])

    x = torch.from_numpy(feat_norm).to(dev)
    isf = torch.tensor([1.0 if sex == "female" else 0.0], dtype=torch.float32, device=dev)
    u_pred = model(x, isf)[0].cpu().numpy()

    # Anchor F0 cleanly using empirical realized ratio while letting predicted timbre shine
    f0_med = float(np.median([t.praat["f0_median"] for t in targets]))
    f0_ratio = 0.96 if sex == "female" else 0.97  # CHIMERA spoken median F0 / input f0Hz
    f0_cal = float(np.clip(f0_med / f0_ratio, 62.0, 310.0))
    specs = all_specs(sex, include_f0=True)
    if len(u_pred) < len(specs):
        u_def = default_u(sex, include_f0=True)
        u_pred = np.concatenate([u_pred, u_def[len(u_pred) :]], axis=0)
    # Blend predicted F0 (30%) + directly measured F0 (70%) for rock-solid pitch match
    u_pred[0] = 0.30 * float(u_pred[0]) + 0.70 * specs[0].encode(f0_cal)

    iqr = float(np.median([t.praat["f0_iqr_st"] for t in targets]))
    accent_est = float(np.clip(0.22 * (iqr / 3.85), 0.10, 0.40))
    return u_to_profile(u_pred, sex, include_f0=True, accent=accent_est, name=name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Instant zero-shot physical voice cloning via PhysicalVoiceEncoder.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained PhysicalVoiceEncoder .pt checkpoint")
    ap.add_argument("--ref", nargs="+", type=Path, required=True, help="Reference WAV file(s)")
    ap.add_argument("--out", type=Path, required=True, help="Output VoiceProfile JSON")
    ap.add_argument("--sex", choices=["male", "female"], default=None)
    ap.add_argument("--name", type=str, default=None)
    args = ap.parse_args()

    engine = ModernTTSLossEngine()
    targets = [engine.prepare_target(p.stem, p, "", sex_hint=args.sex) for p in args.ref]
    prof = predict_profile_from_targets(args.ckpt, targets, sex_override=args.sex, name=args.name or args.out.stem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prof, indent=2) + "\n")
    print(f"Predicted instant VoiceProfile -> {args.out}")
    print(json.dumps(prof, indent=2))


if __name__ == "__main__":
    main()
