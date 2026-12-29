#!/usr/bin/env python3
"""Export V7 Unified PlannerV7 checkpoint into compact pure-Rust INT8 `CHV70001`
(`public/data/v7-unified-en.chv7.gz`) and strip embedded `CHCV0008` from
`public/data/prosody-en.chcf.gz` into prosody-only `public/data/prosody-en-phys.chcf.gz`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import struct
import sys

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "exp_phys") not in sys.path:
    sys.path.insert(0, str(REPO / "exp_phys"))
if str(REPO / "exp_phys/diff_fdtd") not in sys.path:
    sys.path.insert(0, str(REPO / "exp_phys/diff_fdtd"))

from exp_phys.diff_fdtd.v7_unified import brain_v7 as v7


def write_f32(buf: bytearray, arr) -> None:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert np.isfinite(a).all(), "non-finite f32 tensor"
    buf.extend(a.tobytes())


def write_f64(buf: bytearray, arr) -> None:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    assert np.isfinite(a).all(), "non-finite f64 tensor"
    buf.extend(a.tobytes())


def write_qlinear(buf: bytearray, w: torch.Tensor, b: torch.Tensor) -> None:
    wf = w.detach().cpu().float()
    bf = b.detach().cpu().float()
    assert wf.ndim == 2 and bf.ndim == 1 and wf.shape[0] == bf.shape[0]
    scales = wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.round(wf / scales[:, None]).clamp(-127, 127).to(torch.int8)
    write_f32(buf, scales.numpy())
    buf.extend(np.ascontiguousarray(q.numpy(), dtype=np.int8).tobytes())
    write_f32(buf, bf.numpy())


def write_ln(buf: bytearray, w: torch.Tensor, b: torch.Tensor) -> None:
    write_f32(buf, w.detach().cpu().numpy())
    write_f32(buf, b.detach().cpu().numpy())


def export_chv7(
    ckpt_path: pathlib.Path,
    out_gz: pathlib.Path,
    f0_scale_male: float = 1.078,
    f0_scale_female: float = 1.155,
) -> None:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    saved_args = state.get("args", {})
    profile_mode = saved_args.get("profile_mode", "full")
    dyn6_mode = saved_args.get("dyn6_mode", "wide")
    shortcut_gain = float(saved_args.get("shortcut_gain", 1.0))

    planner = v7.PlannerV7(
        meta=state["meta"],
        stage=2,
        grad_checkpoint=False,
        profile_mode=profile_mode,
        dyn6_mode=dyn6_mode,
        shortcut_gain=shortcut_gain,
    ).eval()
    planner.load_state_dict(state["planner"])
    brain = planner.brain
    cfg = planner.cfg

    d_model = 256
    n_layers = len(brain.backbone.blocks)
    n_heads = brain.backbone.blocks[0].attn.heads
    ffn_mult = brain.backbone.blocks[0].ffn1[1].out_features // d_model
    kernel_sz = brain.backbone.blocks[0].conv.depthwise.kernel_size[0]
    gn_groups = brain.backbone.blocks[0].conv.group_norm.num_groups

    flags = (1 if profile_mode == "full" else 0) | (2 if dyn6_mode == "wide" else 0)

    body0 = brain.body_profile.anchors.detach().cpu().numpy().astype(np.float32)
    body = brain.body_profile.profiles().detach().cpu().numpy().astype(np.float32)
    glot0 = brain.glot_profile.anchors.detach().cpu().numpy().astype(np.float32)
    glot = brain.glot_profile.profiles().detach().cpu().numpy().astype(np.float32)
    prop = brain.prop_profile.profiles().detach().cpu().numpy().astype(np.float64)
    assert body0.shape == (2, 49) and body.shape == (2, 49)
    assert glot0.shape == (2, 25) and glot.shape == (2, 25)
    assert prop.shape == (2, 9)

    if profile_mode == "full":
        oq_bias = (v7.OQ_BIAS_SCALE * brain.oq_offset_bias.detach().cpu()).numpy().astype(np.float32)
        sh_bias = (v7.SHARP_BIAS_SCALE * brain.sharp_offset_bias.detach().cpu()).numpy().astype(np.float32)
    else:
        oq_bias = np.zeros(2, dtype=np.float32)
        sh_bias = np.zeros(2, dtype=np.float32)

    creak = brain.creak.detach().cpu().numpy().astype(np.float32)
    effort_sharp = brain.effort_sharp.detach().cpu().numpy().astype(np.float32)
    nasal_coupling = np.array(
        [cfg["profile_male"]["nasalCoupling"], cfg["profile_female"]["nasalCoupling"]],
        dtype=np.float32,
    )
    spoken_level = planner.level.detach().cpu().numpy().astype(np.float32)

    cfg_min = {
        "profile_male": cfg["profile_male"],
        "v2_male": cfg["v2_male"],
        "profile_female": cfg["profile_female"],
        "v2_female": cfg["v2_female"],
    }
    cfg_bytes = json.dumps(cfg_min, separators=(",", ":")).encode("utf-8")

    buf = bytearray()
    buf.extend(b"CHV70001")
    buf.extend(
        struct.pack(
            "<IIIIIIII",
            1,
            flags,
            d_model,
            n_layers,
            n_heads,
            ffn_mult,
            kernel_sz,
            gn_groups,
        )
    )
    write_f32(buf, [f0_scale_male, f0_scale_female])
    write_f32(buf, [84.5, 168.0])
    write_f32(buf, spoken_level)
    write_f32(buf, [1.732, brain.tract_len_radius, brain.contact_bias])
    write_f32(buf, oq_bias)
    write_f32(buf, sh_bias)
    write_f32(buf, creak)
    write_f32(buf, effort_sharp)
    write_f32(buf, nasal_coupling)

    write_f32(buf, body0)
    write_f32(buf, body)
    write_f32(buf, glot0)
    write_f32(buf, glot)
    write_f64(buf, prop)

    buf.extend(struct.pack("<I", len(cfg_bytes)))
    buf.extend(cfg_bytes)

    write_f32(buf, brain.feat_mean.detach().cpu().numpy())
    write_f32(buf, brain.feat_std.detach().cpu().numpy())
    write_f32(buf, brain.basis.detach().cpu().numpy())
    write_f32(buf, brain.gaussian.detach().cpu().view(-1).numpy())
    buf.extend(brain.cell_map.detach().cpu().numpy().astype(np.uint8).tobytes())
    buf.extend(brain.face_map.detach().cpu().numpy().astype(np.uint8).tobytes())
    buf.extend(brain.jet_map.detach().cpu().numpy().astype(np.uint8).tobytes())

    write_qlinear(buf, brain.motor_proj.weight, brain.motor_proj.bias)

    for blk in brain.backbone.blocks:
        write_f32(buf, blk.film.bias.detach().cpu().numpy())
        write_ln(buf, blk.ffn1[0].weight, blk.ffn1[0].bias)
        write_qlinear(buf, blk.ffn1[1].weight, blk.ffn1[1].bias)
        write_qlinear(buf, blk.ffn1[4].weight, blk.ffn1[4].bias)
        write_ln(buf, blk.attn.norm.weight, blk.attn.norm.bias)
        write_qlinear(buf, blk.attn.qkv.weight, blk.attn.qkv.bias)
        write_qlinear(buf, blk.attn.out.weight, blk.attn.out.bias)
        write_ln(buf, blk.conv.norm.weight, blk.conv.norm.bias)
        write_qlinear(buf, blk.conv.point_in.weight, blk.conv.point_in.bias)
        write_f32(buf, blk.conv.depthwise.weight.detach().cpu().view(d_model, kernel_sz).numpy())
        write_f32(buf, blk.conv.depthwise.bias.detach().cpu().numpy())
        write_ln(buf, blk.conv.group_norm.weight, blk.conv.group_norm.bias)
        write_qlinear(buf, blk.conv.point_out.weight, blk.conv.point_out.bias)
        write_ln(buf, blk.ffn2[0].weight, blk.ffn2[0].bias)
        write_qlinear(buf, blk.ffn2[1].weight, blk.ffn2[1].bias)
        write_qlinear(buf, blk.ffn2[4].weight, blk.ffn2[4].bias)
        write_ln(buf, blk.norm.weight, blk.norm.bias)

    for head in (brain.slow_head, brain.fast_head, brain.source_head, brain.event_head, brain.dyn6_head):
        write_qlinear(buf, head.weight, head.bias)

    raw = bytes(buf)
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    out_gz.write_bytes(gz)
    print(f"Wrote {out_gz}: raw={len(raw)/1e6:.2f} MB, gz={len(gz)/1e6:.2f} MB", flush=True)


def strip_cavity_from_chcf(src_gz: pathlib.Path, dst_gz: pathlib.Path) -> None:
    """Remove the embedded CHCV* block from a CHCF0002 blob while keeping ProsodyBrainV5 + SemGate intact."""
    raw = bytearray(gzip.decompress(src_gz.read_bytes()))
    assert raw[:8] == b"CHCF0002", f"expected CHCF0002, got {raw[:8]!r}"

    # Walk CHCF0002 binary layout to locate the exact `flags` u32 and cavity block.
    pos = 8
    def rd_u32() -> int:
        nonlocal pos
        v = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        return v

    def skip_fmat(rows: int, cols: int) -> None:
        nonlocal pos
        pos += rows * cols * 4

    def skip_qmat(rows: int, cols: int) -> None:
        nonlocal pos
        pos += rows * 4 + rows * cols

    def skip_linear(out_d: int, in_d: int) -> None:
        nonlocal pos
        skip_qmat(out_d, in_d)
        pos += out_d * 4

    def skip_ln(d: int) -> None:
        nonlocal pos
        pos += 2 * d * 4

    def skip_gru(in_d: int, hid: int) -> None:
        nonlocal pos
        skip_qmat(3 * hid, in_d)
        skip_qmat(3 * hid, hid)
        pos += 2 * 3 * hid * 4

    d_model, n_blocks, _n_heads, kernel, n_base, n_man, n_tone, n_stress, n_pr, n_pos = (
        rd_u32() for _ in range(10)
    )
    for rows, cols in ((n_base, 32), (n_man, 12), (n_tone, 12), (n_stress, 8), (n_pr, 12), (n_pos, 20)):
        skip_fmat(rows, cols)
    in_dim = 32 + 12 + 12 + 8 + 12 + 20 + 24
    skip_linear(d_model, in_dim)
    skip_ln(d_model)
    for _ in range(n_blocks):
        skip_ln(d_model)
        skip_linear(d_model * 2, d_model)
        skip_linear(d_model, d_model * 2)
        skip_ln(d_model)
        skip_linear(d_model * 3, d_model)
        skip_linear(d_model, d_model)
        skip_ln(d_model)
        skip_linear(d_model * 2, d_model)
        skip_fmat(d_model, kernel)
        pos += d_model * 4  # dw_b
        skip_ln(d_model)    # gn
        skip_linear(d_model, d_model)
        skip_ln(d_model)
        skip_linear(d_model * 2, d_model)
        skip_linear(d_model, d_model * 2)
        skip_ln(d_model)
    hid = d_model // 2
    for _ in range(4):
        skip_gru(d_model, hid)
    skip_ln(d_model)
    for h1, out_d in ((128, 3), (128, 1), (64, 1), (128, 12)):
        skip_linear(h1, d_model)
        skip_linear(out_d, h1)

    flags_pos = pos
    flags = rd_u32()
    assert (flags & 8) != 0, f"expected embedded cavity (flags & 8), got flags={flags}"
    if flags & 1:
        skip_linear(128, d_model)
        skip_linear(12, 128)
    if flags & 2:
        skip_linear(160, d_model)
        skip_linear(80, 160)
        skip_linear(2, 80)
    if flags & 4:
        skip_linear(64, d_model)
        skip_linear(3, 64)

    cav_len_pos = pos
    cav_len = rd_u32()
    assert raw[pos:pos + 4] == b"CHCV", f"expected CHCV magic at {pos}, got {bytes(raw[pos:pos + 8])!r}"
    cav_end = pos + cav_len

    struct.pack_into("<I", raw, flags_pos, flags & ~8)
    stripped = bytes(raw[:cav_len_pos]) + bytes(raw[cav_end:])
    gz = gzip.compress(stripped, compresslevel=9, mtime=0)
    dst_gz.write_bytes(gz)
    print(
        f"Stripped {src_gz} -> {dst_gz}: flags {flags}->{flags & ~8}, "
        f"removed {cav_len/1e6:.2f} MB cavity, tail={(len(raw)-cav_end)/1e6:.2f} MB, "
        f"raw={len(stripped)/1e6:.2f} MB, gz={len(gz)/1e6:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, default=REPO / "exp_phys/v7_f0align_s60_planner_fp16.pt")
    ap.add_argument("--out", type=pathlib.Path, default=REPO / "public/data/v7-unified-en.chv7.gz")
    ap.add_argument("--f0-scale-male", type=float, default=1.078)
    ap.add_argument("--f0-scale-female", type=float, default=1.155)
    ap.add_argument("--strip-prosody-src", type=pathlib.Path, default=REPO / "public/data/prosody-en.chcf.gz")
    ap.add_argument("--strip-prosody-out", type=pathlib.Path, default=REPO / "public/data/prosody-en-phys.chcf.gz")
    args = ap.parse_args()

    export_chv7(args.ckpt, args.out, args.f0_scale_male, args.f0_scale_female)
    if args.strip_prosody_src.exists():
        strip_cavity_from_chcf(args.strip_prosody_src, args.strip_prosody_out)


if __name__ == "__main__":
    main()
