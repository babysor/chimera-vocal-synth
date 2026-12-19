/**
 * WebGPU compute engine for `CHCV0008` (`SymVocosW` + `RfmV3MaxW`).
 *
 * Offloads 99.4% of neural FLOPs (~328 / 330 GFLOPs per 3 s phrase) to the browser GPU while
 * keeping delicate DSP (`Kaiser 48<->24`, `mel_24k_vocos`, `S1-V9`, `viterbi_yin_24k`,
 * `build_multiscale_harm_guide`, `Rng::new(seed)`, `istft_24k_ola`) in exact Rust/WASM.
 */

import {
  type BiGru2Desc,
  type Conv1dDesc,
  type Conv2dDesc,
  type ConvNeXtBlkDesc,
  type DenseDesc,
  type LayerNormDesc,
  type ParsedChcv8Gpu,
  type RfmGpuDesc,
  parseChcv8ForWebGpu,
} from "./chcv8Parser.ts";
import {
  WGSL_CONV2D_CFT,
  WGSL_DWCONV1D_LN_ADALN,
  WGSL_GEMM_F16W,
  WGSL_GRU_SEQ_FUSED,
  WGSL_IM2COL_1D,
  WGSL_LN_ADALN_1D,
  WGSL_RFM_AUX,
} from "./chcv8Shaders.ts";
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  GPU_SHADER_STAGE,
  type GPUAdapterLike,
  type GPUBindGroupLayoutLike,
  type GPUBindGroupLike,
  type GPUBufferLike,
  type GPUCommandEncoderLike,
  type GPUComputePassEncoderLike,
  type GPUComputePipelineLike,
  type GPUDeviceLike,
  getNavigatorGpu,
} from "./webgpuTypes.ts";

const UNIFORM_STRIDE = 256; // Guaranteed WebGPU minUniformBufferOffsetAlignment
const UNIFORM_U32S = UNIFORM_STRIDE / 4; // 64 u32s per slot
const UNIFORM_SLOTS = 2048; // 512 KB — comfortably holds an entire 12-step RFM + Vocos phrase
const N_MELS = 100;
const VOCOS_HEAD_DIM = 1026; // 2 * 513
const NO_TMOD = 0xffffffff;

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);
function f32Bits(v: number): number {
  _f32Tmp[0] = v;
  return _u32Tmp[0];
}

function ceilDiv(a: number, b: number): number {
  return Math.floor((a + b - 1) / b);
}

function isSoftwareAdapter(adapter: GPUAdapterLike): boolean {
  if (adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter) return true;
  const vendor = (adapter.info?.vendor ?? "").toLowerCase();
  const arch = (adapter.info?.architecture ?? "").toLowerCase();
  const desc = (adapter.info?.description ?? "").toLowerCase();
  if (arch.includes("swiftshader") || desc.includes("swiftshader")) return true;
  if (vendor === "microsoft" && (arch.includes("warp") || desc.includes("basic render"))) return true;
  if (arch.includes("llvmpipe") || desc.includes("llvmpipe")) return true;
  return false;
}

export interface WebGpuInitOptions {
  /** Allow software adapters (SwiftShader/WARP) — intended strictly for CI/verification tests. */
  allowFallbackAdapter?: boolean;
}

interface ScratchBuffers {
  tCap: number;
  // Shared activations (sized for max(B=2 * T * maxDim, ...))
  bufA: GPUBufferLike; // Primary hidden state / mel input
  bufB: GPUBufferLike; // Secondary hidden state / LN output / im2col
  bufC: GPUBufferLike; // ConvNeXt pw1 / GRU GI / stem2d
  bufD: GPUBufferLike; // GRU mid / stem2d / vel_in
  bufE: GPUBufferLike; // stem2d s2 / extra
  // Persistent phrase-level RFM buffers
  mS1Sh: GPUBufferLike;
  envMel: GPUBufferLike;
  condIn: GPUBufferLike;
  harm3: GPUBufferLike;
  hCond: GPUBufferLike;
  rBuf: GPUBufferLike;
  r1Buf: GPUBufferLike;
  v0Buf: GPUBufferLike;
  velOutBuf: GPUBufferLike;
  headOut: GPUBufferLike;
  readback: GPUBufferLike;
}

/**
 * Reusable WebGPU compute engine bound to a loaded `CHCV0008` weight set.
 */
export class Chcv8WebGpuEngine {
  readonly device: GPUDeviceLike;
  readonly adapterName: string;
  readonly parsed: ParsedChcv8Gpu;

  private readonly w16Buf: GPUBufferLike;
  private readonly p32Buf: GPUBufferLike;
  private readonly uniformBuf: GPUBufferLike;
  private readonly uniformStage = new Uint32Array(UNIFORM_SLOTS * UNIFORM_U32S);
  private uniformSlot = 0;

  // Bind group layouts & pipelines
  private readonly bglGemm: GPUBindGroupLayoutLike;
  private readonly bglIm2Col: GPUBindGroupLayoutLike;
  private readonly bglP32IO: GPUBindGroupLayoutLike;
  private readonly bglAux: GPUBindGroupLayoutLike;

  private readonly pipeGemm: GPUComputePipelineLike;
  private readonly pipeIm2Col: GPUComputePipelineLike;
  private readonly pipeConv2d: GPUComputePipelineLike;
  private readonly pipeDwLn: GPUComputePipelineLike;
  private readonly pipeLn: GPUComputePipelineLike;
  private readonly pipeGru: GPUComputePipelineLike;
  private readonly pipePackStem: GPUComputePipelineLike;
  private readonly pipePackVel: GPUComputePipelineLike;
  private readonly pipeCfgHeun: GPUComputePipelineLike;
  private readonly pipeMergeMel: GPUComputePipelineLike;

  private scratch: ScratchBuffers | null = null;
  private disposed = false;

  private constructor(device: GPUDeviceLike, adapterName: string, parsed: ParsedChcv8Gpu) {
    this.device = device;
    this.adapterName = adapterName;
    this.parsed = parsed;

    // Upload static weight mega-buffers once.
    const w16Bytes = Math.max(16, parsed.w16.byteLength);
    this.w16Buf = device.createBuffer({
      size: w16Bytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.w16",
    });
    if (parsed.w16.byteLength > 0) {
      device.queue.writeBuffer(this.w16Buf, 0, parsed.w16);
    }

    const p32Bytes = Math.max(16, parsed.p32.byteLength);
    this.p32Buf = device.createBuffer({
      size: p32Bytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.p32",
    });
    if (parsed.p32.byteLength > 0) {
      device.queue.writeBuffer(this.p32Buf, 0, parsed.p32);
    }

    this.uniformBuf = device.createBuffer({
      size: UNIFORM_SLOTS * UNIFORM_STRIDE,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.uniformPool",
    });

    // Layouts (all use dynamic uniform offset at binding 0)
    const uEntry = {
      binding: 0,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "uniform" as const, hasDynamicOffset: true, minBindingSize: 64 },
    };
    const roEntry = (b: number) => ({
      binding: b,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "read-only-storage" as const },
    });
    const rwEntry = (b: number) => ({
      binding: b,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "storage" as const },
    });

    this.bglGemm = device.createBindGroupLayout({
      label: "bgl.gemm",
      entries: [uEntry, roEntry(1), roEntry(2), roEntry(3), rwEntry(4)],
    });
    this.bglIm2Col = device.createBindGroupLayout({
      label: "bgl.im2col",
      entries: [uEntry, roEntry(1), rwEntry(2)],
    });
    this.bglP32IO = device.createBindGroupLayout({
      label: "bgl.p32io",
      entries: [uEntry, roEntry(1), roEntry(2), rwEntry(3)],
    });
    this.bglAux = device.createBindGroupLayout({
      label: "bgl.aux",
      entries: [uEntry, roEntry(1), roEntry(2), roEntry(3), roEntry(4), rwEntry(5), rwEntry(6)],
    });

    const makePipe = (code: string, bgl: GPUBindGroupLayoutLike, entryPoint: string, label: string) => {
      const mod = device.createShaderModule({ code, label });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      return device.createComputePipeline({ layout, compute: { module: mod, entryPoint }, label });
    };

    this.pipeGemm = makePipe(WGSL_GEMM_F16W, this.bglGemm, "main", "pipe.gemm");
    this.pipeIm2Col = makePipe(WGSL_IM2COL_1D, this.bglIm2Col, "main", "pipe.im2col");
    this.pipeConv2d = makePipe(WGSL_CONV2D_CFT, this.bglP32IO, "main", "pipe.conv2d");
    this.pipeDwLn = makePipe(WGSL_DWCONV1D_LN_ADALN, this.bglP32IO, "main", "pipe.dwln");
    this.pipeLn = makePipe(WGSL_LN_ADALN_1D, this.bglP32IO, "main", "pipe.ln");
    this.pipeGru = makePipe(WGSL_GRU_SEQ_FUSED, this.bglGemm, "main", "pipe.gru");

    const auxMod = device.createShaderModule({ code: WGSL_RFM_AUX, label: "mod.aux" });
    const auxLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bglAux] });
    this.pipePackStem = device.createComputePipeline({
      layout: auxLayout,
      compute: { module: auxMod, entryPoint: "pack_stem_in" },
      label: "pipe.packStem",
    });
    this.pipePackVel = device.createComputePipeline({
      layout: auxLayout,
      compute: { module: auxMod, entryPoint: "pack_vel_in" },
      label: "pipe.packVel",
    });
    this.pipeCfgHeun = device.createComputePipeline({
      layout: auxLayout,
      compute: { module: auxMod, entryPoint: "cfg_heun_update" },
      label: "pipe.cfgHeun",
    });
    this.pipeMergeMel = device.createComputePipeline({
      layout: auxLayout,
      compute: { module: auxMod, entryPoint: "merge_final_mel" },
      label: "pipe.mergeMel",
    });
  }

  /**
   * Attempt to initialize WebGPU and upload a `CHCV0008` weight blob.
   * Returns `null` cleanly if WebGPU is unavailable, only a software adapter is present
   * (unless `allowFallbackAdapter: true`), the blob is not `CHCV0008`, or GPU limits are insufficient.
   */
  static async create(bytes: Uint8Array, opts: WebGpuInitOptions = {}): Promise<Chcv8WebGpuEngine | null> {
    const gpu = getNavigatorGpu();
    if (!gpu) return null;

    const parsed = parseChcv8ForWebGpu(bytes);
    if (!parsed) return null;

    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    if (!opts.allowFallbackAdapter && isSoftwareAdapter(adapter)) return null;

    const needWeightBytes = Math.max(16, parsed.w16.byteLength);
    if (
      adapter.limits.maxStorageBufferBindingSize < needWeightBytes ||
      adapter.limits.maxComputeInvocationsPerWorkgroup < 256 ||
      adapter.limits.maxComputeWorkgroupStorageSize < 8192
    ) {
      return null;
    }

    const reqLimits: Record<string, number> = {};
    if (needWeightBytes > 134_217_728) {
      reqLimits.maxStorageBufferBindingSize = Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        Math.ceil(needWeightBytes / 256) * 256,
      );
      reqLimits.maxBufferSize = Math.min(
        adapter.limits.maxBufferSize,
        Math.max(268_435_456, reqLimits.maxStorageBufferBindingSize),
      );
    }

    const device = await adapter.requestDevice(
      Object.keys(reqLimits).length > 0 ? { requiredLimits: reqLimits } : undefined,
    );
    const info = adapter.info;
    const adapterName =
      [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" / ") || "WebGPU";
    return new Chcv8WebGpuEngine(device, adapterName, parsed);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.destroyScratch();
    this.w16Buf.destroy();
    this.p32Buf.destroy();
    this.uniformBuf.destroy();
    this.device.destroy();
  }

  private destroyScratch(): void {
    if (!this.scratch) return;
    const s = this.scratch;
    this.scratch = null;
    s.bufA.destroy();
    s.bufB.destroy();
    s.bufC.destroy();
    s.bufD.destroy();
    s.bufE.destroy();
    s.mS1Sh.destroy();
    s.envMel.destroy();
    s.condIn.destroy();
    s.harm3.destroy();
    s.hCond.destroy();
    s.rBuf.destroy();
    s.r1Buf.destroy();
    s.v0Buf.destroy();
    s.velOutBuf.destroy();
    s.headOut.destroy();
    s.readback.destroy();
  }

  private ensureScratch(tLen: number): ScratchBuffers {
    if (this.scratch && this.scratch.tCap >= tLen) return this.scratch;
    this.destroyScratch();

    const tCap = Math.max(tLen, 256);
    const { s2, rfm, nLo } = this.parsed;
    const maxD = Math.max(s2.d, rfm?.dim ?? 0);
    const maxH = Math.max(s2.h, rfm?.hidden ?? 0);
    const maxIm2Col = Math.max(
      7 * N_MELS,
      rfm ? Math.max(5 * rfm.condCin, 3 * rfm.velCin) : 0,
    );
    const maxStem = rfm ? 2 * 32 * nLo * tCap : 64;
    const maxGruGi = rfm ? 2 * tCap * 3 * rfm.dim : 64; // fwd + bwd contiguous

    const mk = (floats: number, usage: number, label: string) => {
      const size = Math.max(16, floats * 4);
      if (
        (usage & GPU_BUFFER_USAGE.STORAGE) !== 0 &&
        size > this.device.limits.maxStorageBufferBindingSize
      ) {
        throw new Error(`CHCV0008 WebGPU buffer ${label} (${size} B) exceeds device limit`);
      }
      return this.device.createBuffer({ size, usage, label });
    };
    const RW = GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC;

    const headFloats = tCap * VOCOS_HEAD_DIM;
    const condCin = rfm?.condCin ?? 16;
    const rfmDim = rfm?.dim ?? 16;
    const velCin = rfm?.velCin ?? 16;

    this.scratch = {
      tCap,
      bufA: mk(Math.max(2 * tCap * maxD, maxStem), RW, "s.A"),
      bufB: mk(Math.max(2 * tCap * maxIm2Col, maxStem, 2 * tCap * maxD), RW, "s.B"),
      bufC: mk(Math.max(2 * tCap * maxH, maxGruGi, maxStem), RW, "s.C"),
      bufD: mk(Math.max(2 * tCap * maxD, 2 * tCap * velCin, maxStem), RW, "s.D"),
      bufE: mk(Math.max(2 * 4 * nLo * tCap, 2 * tCap * maxD), RW, "s.E"),
      mS1Sh: mk(tCap * N_MELS, RW, "s.mS1Sh"),
      envMel: mk(tCap * N_MELS, RW, "s.envMel"),
      condIn: mk(tCap * condCin, RW, "s.condIn"),
      harm3: mk(tCap * 3 * nLo, RW, "s.harm3"),
      hCond: mk(tCap * rfmDim, RW, "s.hCond"),
      rBuf: mk(tCap * nLo, RW, "s.rBuf"),
      r1Buf: mk(tCap * nLo, RW, "s.r1Buf"),
      v0Buf: mk(tCap * nLo, RW, "s.v0Buf"),
      velOutBuf: mk(2 * tCap * nLo, RW, "s.velOut"),
      headOut: mk(headFloats, RW, "s.headOut"),
      readback: mk(headFloats, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "s.readback"),
    };
    return this.scratch;
  }

  // ---------- Uniform & BindGroup helpers ----------

  private pushU(values: number[]): number {
    const slot = this.uniformSlot++;
    if (slot >= UNIFORM_SLOTS) {
      throw new Error(`CHCV0008 WebGPU uniform pool exhausted (${slot} >= ${UNIFORM_SLOTS})`);
    }
    const base = slot * UNIFORM_U32S;
    for (let i = 0; i < values.length; i++) {
      this.uniformStage[base + i] = values[i] >>> 0;
    }
    return slot * UNIFORM_STRIDE;
  }

  private flushUniforms(startSlot: number): void {
    const count = this.uniformSlot - startSlot;
    if (count <= 0) return;
    this.device.queue.writeBuffer(
      this.uniformBuf,
      startSlot * UNIFORM_STRIDE,
      this.uniformStage,
      startSlot * UNIFORM_U32S,
      count * UNIFORM_U32S,
    );
  }

  private bgGemm(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    return this.device.createBindGroup({
      layout: this.bglGemm,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.w16Buf } },
        { binding: 2, resource: { buffer: this.p32Buf } },
        { binding: 3, resource: { buffer: xBuf } },
        { binding: 4, resource: { buffer: outBuf } },
      ],
    });
  }

  private bgIm2Col(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    return this.device.createBindGroup({
      layout: this.bglIm2Col,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: outBuf } },
      ],
    });
  }

  private bgP32IO(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    return this.device.createBindGroup({
      layout: this.bglP32IO,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.p32Buf } },
        { binding: 2, resource: { buffer: xBuf } },
        { binding: 3, resource: { buffer: outBuf } },
      ],
    });
  }

  private bgAux(
    aBuf: GPUBufferLike,
    bBuf: GPUBufferLike,
    cBuf: GPUBufferLike,
    out0: GPUBufferLike,
    out1: GPUBufferLike,
  ): GPUBindGroupLike {
    return this.device.createBindGroup({
      layout: this.bglAux,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.p32Buf } },
        { binding: 2, resource: { buffer: aBuf } },
        { binding: 3, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: cBuf } },
        { binding: 5, resource: { buffer: out0 } },
        { binding: 6, resource: { buffer: out1 } },
      ],
    });
  }

  // ---------- Primitive op encoders ----------

  private encGemm(
    pass: GPUComputePassEncoderLike,
    m: DenseDesc,
    M: number,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
    mode = 0,
    gammaOff = 0,
    xOff = 0,
    outOff = 0,
  ): void {
    const uOff = this.pushU([M, m.rows, m.cols, m.k2, xOff, m.wOff, m.bOff, outOff, mode, gammaOff]);
    pass.setPipeline(this.pipeGemm);
    pass.setBindGroup(0, this.bgGemm(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(m.rows, 64), ceilDiv(M, 64), 1);
  }

  private encConv1d(
    pass: GPUComputePassEncoderLike,
    conv: Conv1dDesc,
    B: number,
    T: number,
    xBuf: GPUBufferLike,
    colScratch: GPUBufferLike,
    outBuf: GPUBufferLike,
  ): void {
    const total = B * T * conv.k * conv.inCh;
    const uCol = this.pushU([B, T, conv.inCh, conv.k, conv.padL, 0, 0]);
    pass.setPipeline(this.pipeIm2Col);
    pass.setBindGroup(0, this.bgIm2Col(xBuf, colScratch), [uCol]);
    pass.dispatchWorkgroups(ceilDiv(total, 256), 1, 1);
    this.encGemm(pass, conv.mat, B * T, colScratch, outBuf, 0, 0);
  }

  private encConv2d(
    pass: GPUComputePassEncoderLike,
    conv: Conv2dDesc,
    B: number,
    H: number,
    T: number,
    actSilu: boolean,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
  ): void {
    const uOff = this.pushU([
      B,
      conv.inCh,
      conv.outCh,
      H,
      T,
      conv.kh,
      conv.kw,
      actSilu ? 1 : 0,
      conv.wOff,
      conv.bOff,
      0,
      0,
    ]);
    pass.setPipeline(this.pipeConv2d);
    pass.setBindGroup(0, this.bgP32IO(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(T, 16), ceilDiv(conv.outCh, 32), B * H);
  }

  private encLn(
    pass: GPUComputePassEncoderLike,
    ln: LayerNormDesc,
    B: number,
    T: number,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
    tmodOff = NO_TMOD,
  ): void {
    const uOff = this.pushU([B, T, ln.dim, ln.wOff, ln.bOff, tmodOff, 0, 0]);
    pass.setPipeline(this.pipeLn);
    pass.setBindGroup(0, this.bgP32IO(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(T, B, 1);
  }

  private encConvNeXt(
    pass: GPUComputePassEncoderLike,
    blk: ConvNeXtBlkDesc,
    B: number,
    T: number,
    hBuf: GPUBufferLike,
    normBuf: GPUBufferLike,
    midBuf: GPUBufferLike,
    tmodOff = NO_TMOD,
  ): void {
    const uDw = this.pushU([
      B,
      T,
      blk.dim,
      blk.dw.k,
      blk.dw.dil,
      blk.dw.padL,
      blk.dw.wOff,
      blk.dw.bOff,
      blk.ln.wOff,
      blk.ln.bOff,
      tmodOff,
      0,
      0,
    ]);
    pass.setPipeline(this.pipeDwLn);
    pass.setBindGroup(0, this.bgP32IO(hBuf, normBuf), [uDw]);
    pass.dispatchWorkgroups(T, B, 1);

    // pw1 + GELU_tanh
    this.encGemm(pass, blk.pw1, B * T, normBuf, midBuf, 1, 0);
    // pw2 * gamma + residual into hBuf in-place
    this.encGemm(pass, blk.pw2, B * T, midBuf, hBuf, 2, blk.gammaOff);
  }

  private encBiGru2(
    pass: GPUComputePassEncoderLike,
    gru: BiGru2Desc,
    B: number,
    T: number,
    hBuf: GPUBufferLike,
    giBuf: GPUBufferLike,
    midBuf: GPUBufferLike,
    addResToH: boolean,
  ): void {
    const H = gru.dim >> 1;
    const H2 = (H + 1) >> 1;
    const giStride = B * T * 3 * H;

    // Layer 0: precompute W_ih @ h for fwd & bwd, then fused sequence recurrence -> midBuf
    this.encGemm(pass, gru.l0F.wIh, B * T, hBuf, giBuf, 0, 0, 0, 0);
    this.encGemm(pass, gru.l0B.wIh, B * T, hBuf, giBuf, 0, 0, 0, giStride);
    {
      const u0 = this.pushU([
        B,
        T,
        H,
        H2,
        0,
        giStride,
        gru.l0F.wHh.wOff,
        gru.l0B.wHh.wOff,
        gru.l0F.wHh.bOff,
        gru.l0B.wHh.bOff,
        0,
        0,
      ]);
      pass.setPipeline(this.pipeGru);
      pass.setBindGroup(0, this.bgGemm(giBuf, midBuf), [u0]);
      pass.dispatchWorkgroups(2, B, 1);
    }

    // Layer 1: precompute W_ih @ mid for fwd & bwd, then fused sequence recurrence -> hBuf (+residual)
    this.encGemm(pass, gru.l1F.wIh, B * T, midBuf, giBuf, 0, 0, 0, 0);
    this.encGemm(pass, gru.l1B.wIh, B * T, midBuf, giBuf, 0, 0, 0, giStride);
    {
      const u1 = this.pushU([
        B,
        T,
        H,
        H2,
        0,
        giStride,
        gru.l1F.wHh.wOff,
        gru.l1B.wHh.wOff,
        gru.l1F.wHh.bOff,
        gru.l1B.wHh.bOff,
        0,
        addResToH ? 1 : 0,
      ]);
      pass.setPipeline(this.pipeGru);
      pass.setBindGroup(0, this.bgGemm(giBuf, hBuf), [u1]);
      pass.dispatchWorkgroups(2, B, 1);
    }
  }

  private encSymVocos(
    pass: GPUComputePassEncoderLike,
    s: ScratchBuffers,
    melBuf: GPUBufferLike,
    tLen: number,
  ): void {
    const { s2 } = this.parsed;
    // embed: melBuf [T, 100] -> bufB (im2col) -> bufD [T, d] -> norm_in -> bufA [T, d]
    this.encConv1d(pass, s2.embed, 1, tLen, melBuf, s.bufB, s.bufD);
    this.encLn(pass, s2.normIn, 1, tLen, s.bufD, s.bufA);
    for (const blk of s2.blocks) {
      this.encConvNeXt(pass, blk, 1, tLen, s.bufA, s.bufB, s.bufC);
    }
    this.encLn(pass, s2.normOut, 1, tLen, s.bufA, s.bufB);
    this.encGemm(pass, s2.head, tLen, s.bufB, s.headOut, 0, 0);
  }

  private encPredVel(
    pass: GPUComputePassEncoderLike,
    rfm: RfmGpuDesc,
    s: ScratchBuffers,
    rSrcBuf: GPUBufferLike,
    evalSlot: number,
    B: number,
    tLen: number,
  ): void {
    const nLo = rfm.nLo;
    const plane = nLo * tLen;
    // 1. Pack stem2d input [B, 3, nLo, T] into bufA
    {
      const uPack = this.pushU([B, tLen, nLo, 0]);
      pass.setPipeline(this.pipePackStem);
      pass.setBindGroup(0, this.bgAux(rSrcBuf, s.harm3, s.hCond, s.bufA, s.bufE), [uPack]);
      pass.dispatchWorkgroups(ceilDiv(B * 3 * plane, 256), 1, 1);
    }
    // 2. stem2d: bufA (3) -> bufB (32, SiLU) -> bufC (32, SiLU) -> bufE (4)
    this.encConv2d(pass, rfm.stem2dC0, B, nLo, tLen, true, s.bufA, s.bufB);
    this.encConv2d(pass, rfm.stem2dC1, B, nLo, tLen, true, s.bufB, s.bufC);
    this.encConv2d(pass, rfm.stem2dC2, B, nLo, tLen, false, s.bufC, s.bufE);

    // 3. Pack vel_in [B, T, 5*nLo + dim] into bufD
    {
      const uVel = this.pushU([B, tLen, nLo, rfm.dim, rfm.nullCondOff, 0, 0, 0]);
      pass.setPipeline(this.pipePackVel);
      pass.setBindGroup(0, this.bgAux(s.bufE, rSrcBuf, s.hCond, s.bufD, s.bufA), [uVel]);
      pass.dispatchWorkgroups(ceilDiv(B * tLen * rfm.velCin, 256), 1, 1);
    }

    // 4. vel_in (Conv1d k=3): bufD -> bufB (im2col) -> bufE [B*T, dim] -> vel_in_ln + tmod -> bufA
    this.encConv1d(pass, rfm.velIn, B, tLen, s.bufD, s.bufB, s.bufE);
    this.encLn(pass, rfm.velInLn, B, tLen, s.bufE, s.bufA, rfm.tmodVelInOffs[evalSlot]);

    // 5. vel_bigru (2-layer BiGRU + residual onto bufA)
    this.encBiGru2(pass, rfm.velBiGru, B, tLen, s.bufA, s.bufC, s.bufD, true);

    // 6. vel_blocks (10x dilated ConvNeXt with precomputed adaLN time conditioning)
    const blkTmods = rfm.tmodBlkOffs[evalSlot];
    for (let i = 0; i < rfm.velBlocks.length; i++) {
      this.encConvNeXt(pass, rfm.velBlocks[i], B, tLen, s.bufA, s.bufB, s.bufC, blkTmods[i]);
    }

    // 7. vel_out_ln -> vel_out [B*T, nLo]
    this.encLn(pass, rfm.velOutLn, B, tLen, s.bufA, s.bufB);
    this.encGemm(pass, rfm.velOut, B * tLen, s.bufB, s.velOutBuf, 0, 0);
  }

  private async readbackHead(encoder: GPUCommandEncoderLike, s: ScratchBuffers, tLen: number): Promise<Float32Array> {
    const byteLen = tLen * VOCOS_HEAD_DIM * 4;
    encoder.copyBufferToBuffer(s.headOut, 0, s.readback, 0, byteLen);
    this.device.queue.submit([encoder.finish()]);
    await s.readback.mapAsync(GPU_MAP_MODE.READ, 0, byteLen);
    try {
      const mapped = s.readback.getMappedRange(0, byteLen);
      const copy = new Float32Array(tLen * VOCOS_HEAD_DIM);
      copy.set(new Float32Array(mapped));
      return copy;
    } finally {
      s.readback.unmap();
    }
  }

  /**
   * Run `SymVocosW` on `m_s1_sh [tLen, 100]` to produce the draft raw STFT head `[tLen, 1026]`.
   * Also keeps `m_s1_sh` cached on GPU for the final RFM seam merge.
   */
  async decodeVocosHead(mS1Sh: Float32Array, tLen: number): Promise<Float32Array> {
    const s = this.ensureScratch(tLen);
    this.uniformSlot = 0;
    this.device.queue.writeBuffer(s.mS1Sh, 0, mS1Sh, 0, tLen * N_MELS);

    const enc = this.device.createCommandEncoder({ label: "chcv8.draftVocos" });
    const pass = enc.beginComputePass({ label: "pass.draftVocos" });
    this.encSymVocos(pass, s, s.mS1Sh, tLen);
    pass.end();
    this.flushUniforms(0);
    return this.readbackHead(enc, s, tLen);
  }

  /**
   * Run `RFM encode_cond` + `RFM sample_low` (CFG-batched Heun ODE) + seam merge + final `SymVocosW`.
   * Returns final raw STFT head `[tLen, 1026]` for exact Rust/WASM iSTFT + Kaiser 48 kHz merge.
   */
  async runRfmAndFinalVocos(
    condIn: Float32Array,
    harm3: Float32Array,
    envMel: Float32Array,
    r0: Float32Array,
    tLen: number,
  ): Promise<Float32Array> {
    const rfm = this.parsed.rfm;
    if (!rfm) throw new Error("CHCV0008 has no RFM module");
    const s = this.ensureScratch(tLen);
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;

    this.device.queue.writeBuffer(s.condIn, 0, condIn, 0, tLen * rfm.condCin);
    this.device.queue.writeBuffer(s.harm3, 0, harm3, 0, tLen * 3 * nLo);
    this.device.queue.writeBuffer(s.envMel, 0, envMel, 0, tLen * N_MELS);
    this.device.queue.writeBuffer(s.rBuf, 0, r0, 0, nEl);

    this.uniformSlot = 0;
    const useCfg = Math.abs(this.parsed.cfgDefault - 1.0) >= 1e-3;
    const B = useCfg ? 2 : 1;
    const nSteps = Math.max(1, this.parsed.nStepsDefault);
    const dt = 1.0 / nSteps;
    const dtBits = f32Bits(dt);
    const cfgBits = f32Bits(this.parsed.cfgDefault);

    // 1. encode_cond (1 command buffer)
    {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcv8.encodeCond" });
      const pass = enc.beginComputePass({ label: "pass.encodeCond" });
      this.encConv1d(pass, rfm.condIn, 1, tLen, s.condIn, s.bufB, s.bufD);
      this.encLn(pass, rfm.condLn, 1, tLen, s.bufD, s.bufA);
      this.encBiGru2(pass, rfm.condBiGru, 1, tLen, s.bufA, s.bufC, s.bufD, true);
      for (const blk of rfm.condBlocks) {
        this.encConvNeXt(pass, blk, 1, tLen, s.bufA, s.bufB, s.bufC);
      }
      this.encLn(pass, rfm.condOutLn, 1, tLen, s.bufA, s.hCond);
      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    // 2. RFM Heun ODE loop — 1 non-blocking submit per step to keep GPU watchdogs/TDR happy!
    for (let step = 0; step < nSteps; step++) {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: `chcv8.rfmStep${step}` });
      const pass = enc.beginComputePass({ label: `pass.rfmStep${step}` });

      const slot0 = nSteps >= 2 ? step * 2 : step;
      this.encPredVel(pass, rfm, s, s.rBuf, slot0, B, tLen);

      if (nSteps >= 2) {
        // Predictor: v0 = cfg_combine(velOut), r1 = r + dt * v0
        const uPred = this.pushU([nEl, useCfg ? 1 : 0, 0, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.rBuf, s.bufA, s.v0Buf, s.r1Buf), [uPred]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);

        // Corrector velocity at (r1, t1)
        this.encPredVel(pass, rfm, s, s.r1Buf, slot0 + 1, B, tLen);

        // Corrector: r += 0.5 * dt * (v0 + v1)
        const uCorr = this.pushU([nEl, useCfg ? 1 : 0, 1, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.bufA, s.v0Buf, s.bufB, s.rBuf), [uCorr]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);
      } else {
        // Euler single step: r += dt * v0
        const uEul = this.pushU([nEl, useCfg ? 1 : 0, 2, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.bufA, s.bufC, s.bufB, s.rBuf), [uEul]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);
      }

      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    // 3. Merge final Mel (with 4-bin crossfade seam) + final SymVocosW decode + readback
    {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcv8.finalVocos" });
      const pass = enc.beginComputePass({ label: "pass.finalVocos" });
      const uMerge = this.pushU([tLen, nLo, 0, 0]);
      pass.setPipeline(this.pipeMergeMel);
      pass.setBindGroup(0, this.bgAux(s.rBuf, s.envMel, s.mS1Sh, s.bufE, s.bufD), [uMerge]);
      pass.dispatchWorkgroups(ceilDiv(tLen * N_MELS, 256), 1, 1);

      this.encSymVocos(pass, s, s.bufE, tLen);
      pass.end();
      this.flushUniforms(startSlot);
      return this.readbackHead(enc, s, tLen);
    }
  }
}
