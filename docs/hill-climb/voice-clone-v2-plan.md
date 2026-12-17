# Voice Clone v2 独立重构计划：三阶段一体化（首次 GPU 计算 · 推理 100% 纯 Rust / WASM 48 kHz 实时）

> **制定日期**：2026-12-16  
> **基线提交**：`t3/exp200-sibilants @ 979e38c`（Phase 5~7 现役默认：`CHCF0006` + `CHCV0005-StateLTAS` / `CHCV0004` + RLC 壁面导纳 + `corr_perturb` 生理微扰，48 kHz 8 人盲测 7.50 / UNSEEN_4 7.90）  
> **联合评审**：本方案已结合本地 `gpt-6.3-astra` 架构审查与现役代码实测修正。

---

## 一、核心目标与工程铁律

### 1. 架构定位
让语音克隆彻底融入 CHIMERA 现役三段式架构，废弃旧 `CHCV-v7/v8/v9` 16 kHz WaveNet 常驻推理服务与过期的 105–164D Wave 3.2b 盲搜：

1. **Stage 1 · 大脑（神经韵律与运动规划）**：`CHCF0005/0006` + `ProsodyBrainV5`（`d_model = 256`）
2. **Stage 2 · 物理仿生器官**：`HumanVoice`（动态拉链声门 + AR(1) `corr_perturb` + MRI 声道 + RLC 频率选择性壁面 + 侧腔 + Flanagan 唇辐射 + 3D 解剖动画）
3. **Stage 3 · 轻量神经精度补偿**：`CausalWolaCavity`（`CHCV0004` 64-band `65..18000 Hz` 最小相位双通路 WOLA，`d = 320`，6 层扩张 DWConv + GRU，`la = 8`）

### 2. 硬性工程约束
- **首次计算 vs 零 GPU 推理**：GPU 算力仅允许在**首次注册（Enroll）**时按需运行（Zero-Shot `<1s` 或可选精修 `~10–15s`），产出轻量自包含的 **`VoicePack v2`（`.chvoice`）**；之后所有合成 **100% 纯 Rust / 浏览器 WASM AudioWorklet 48 kHz 实时运行**，零 GPU、零常驻后端、音频线程零堆分配、block-size 不变。
- **工作区绝对隔离**：主目录 `/root/chimera-vocal-synth` 当前有主线重构未提交改动；**克隆重构必须在独立 git worktree 推进**（建议路径 `/root/chimera-vocal-synth-clone-v2`，分支 `feat/voice-clone-v2`，各自独立 `target/`，绝不共享 `CARGO_TARGET_DIR`，绝不覆盖主目录未提交文件）。
- **GPU 100× 效率铁律**（详见 [t14-chcv0002-100x-handoff.md](t14-chcv0002-100x-handoff.md)）：本机配备 **RTX 5090 32 GB**；任何 GPU 训练/精修脚本启动后 **30–60s 内必须检查 `nvidia-smi`**，禁止全局关闭 cuDNN、禁止 `B=1` 逐条发射、冻结裁判全走 BF16 + 长度分桶大 Batch，利用率 `<70%` 立即停机修瓶颈。
- **本地数据资产**：`/root/datasets/libritts_r_247`、`/root/datasets/libritts_r_eval`、`/root/datasets/tsp`（严格遵守零泄露切分，测试集与训练/调优集零重叠）。

---

## 二、三阶段权责契约（Ownership Contract）

最大风险不是 16 KB 装不下，而是三阶段同时拟合同一声学误差导致**“SIM-o 很高、物理身份错位、换句不像”**。明确主责如下：

| 声学属性 | 主责阶段 | 其余阶段权限 |
|---|---|---|
| F0 基线、音域起伏、语速习惯、弱韵律风格 | **Stage 1（大脑）** | Stage 3 禁止修改 |
| 等效 VTL、F1/F2/F3 中心与动态轨迹 | **Stage 2（物理器官）** | Stage 3 仅修正局部包络误差，禁止系统性挪移共振峰 |
| OQ、声门闭合、周期微扰（`corr_perturb`）、气声产生 | **Stage 2（物理器官）** | Stage 3 仅补偿残余噪声频谱，且受 voicing 门控 |
| 鼻腔/侧腔耦合、声道壁面阻尼 | **Stage 2（物理器官）** | Stage 3 仅微调残余带宽与衰减 |
| 高频细节、局部谱凹陷、剩余高频相位误差 | **Stage 3（声腔补偿）** | 主要负责（**必须分频段有界**） |
| 麦克风频响、房间混响、窄带压缩 | **Enroll 前端（Nuisance）** | 尽量剔除/门控，**不得写入 VoicePack** |

### 各阶段技术设计要点

#### Stage 1 · 大脑（轻量统计 + 弱风格残差，C0 砍掉重型 Brain LoRA）
- **保留**：
  - 稳健浊音 log-F0 `f0_hz`；
  - 向默认值收缩的 `f0_gain`（**必须先修掉现役代码 Bug**）；
  - 保守 `rate`（默认 `1.0`，高置信度时限幅在 `0.95–1.05`，防止辅音欠冲伤 WER）；
  - 仅在可靠同语言证据时微调 `accent`；
  - `ProsodyBrainV5` **弱残差风格偏移**（保留句间自然韵律变化，不替换原文本条件 prior）：
    $$z = \mu(x) + \sigma(x) \odot \big(0.9\,\epsilon(x) + \alpha\,\Delta z_s\big)$$
    其中 $\Delta z_s \in \mathbb{R}^8$ 为标准化潜空间个体偏移，$\alpha$ 随参考语音质量/有效时长收缩。
- **暂不开放**：`pros_ln` FiLM、`head_f0/dur/br/src` LoRA、以及易炸 WER 的无约束 `head_art` / 14 族 `phoneShift`。

#### Stage 2 · 物理仿生器官（8–12D 解剖 Latent → ~28D 正交 `CoreVoiceProfile`）
- 3 秒短音频无法独立辨识 30–105 个互相补偿的物理量，故采用 **8–12D 受人体先验约束的 anatomical latent** 映射到 ~28 维核心物理输出（短参考只更新高证据方向，其余收缩至人体先验）：
  - 解剖与声道：`base: BodyMix`、`pharynx_scale`、`oral_scale`、`pharynx_area_scale`、`oral_area_scale`、`oral_area_taper`、`lip_area_scale`、`nasal_scale`、`nasal_coupling`、`fossa_scale`、`tract_cos1..4`（砍掉高阶 `cos5..16`）、`mucosa_r/hz`、`oral_mucosa`；
  - 声源：`tension`、`brightness`、`oq_delta`、`open_skew`、`epilarynx`、`breathiness`、`open_aspiration`、`open_asp_low`、`zipper_wedge_ms`、`posterior_gap`、**新增 `corr_perturb`（slot 105）**、`tail_creak`、`tail_oq`、`subglottal_couple`、`chest_tilt`、`directivity_db`；
  - 受控 4D 元音空间：`vowel_tb_xx/yy`、`vowel_jaw_scale`、`vowel_lip_round`。
- **情绪组合保护**：确保 `Emotion` 叠加采用相对偏置/软饱和而非硬覆写，避免克隆体叠加 Angry/Sad 时撞 CFL 边界破音。
- **物理骨架保底**：压榨 Stage 2 独立辨识度，保证切到 Sing/Play（旁路 Stage 3）时仍保留 70–80% 声线骨架。

#### Stage 3 · 轻量神经精度补偿（有界个体残差 + 加载期权重折叠）
- **核心结构修改（禁止继承 ±24 dB 全权）**：将通用物理补偿与个体补偿显式分离：
  $$G(t,f) = G_{\mathrm{base}}(t,f) + B(f)\tanh\big(\Delta G_{\mathrm{speaker}}(t,f)\big)$$
  初始实验上限建议：`65–500 Hz` `±2 dB`、`500–3000 Hz` `±3 dB`、`3–8 kHz` `±5 dB`、`8–18 kHz` `±6 dB`（同时对 `out_dual` 施加 voicing-aware 门控，防止无物理激励时凭空补气声）。
- **低维 Speaker Latent + 加载期折叠**：
  - 优先在 `VoicePack` 中存储 **`speaker_latent[64..128]`** + 可选有界残差（`delta_ltas[64]`、`delta_dual[16]`、可选 FiLM/低秩头）；
  - 加载 `VoicePack` 时由共享轻解码器一次性展开：FiLM 折叠进 `CausalDwBlock` 的 `LayerNorm` 仿射参数，输出 LoRA 预合并进 `out` 矩阵（注意：必须保证总输出相对 base 满足有界约束，或采用显式独立有界残差头）——**音频线程逐采样零额外堆分配**。
- **底座路线（由 C0 四对照实验实证后定型）**：
  - 冻结单说话人 `CHCV0004` + 有界残差/FiLM 仅作 `C0-B/C` 诊断探针；
  - 终版目标为 **条件式多说话人 B+**：从现役 7.50 权重热启动 → 引入显式 speaker conditioning 联合训练多说话人残差 → 用原 7.50 模型作 frozen teacher 蒸馏保底默认声线 → **每条训练样本必须以该说话人对应的 Stage 2 物理渲染结果作为输入**（绝不能用统一默认物理音，否则会退化成 VC 网络）。

---

## 三、现役代码必须先修的 5 处实坑（Phase C0 清单）

1. **`conformer.rs` `f0_gain` 静默失效**：`crates/chimera/src/phonetics/conformer.rs` L1330 / L1473 在 `has_full_prosody` 时把 `eff_f0_gain` 和 `eff_post_ac` 硬锁为 `1.0`，导致 `VoiceProfile.f0_gain` 在现役 `CHCF0005/0006` 下完全不起作用。需拆清“默认模型内建缩放（1.0）”与“显式说话人 `speaker_f0_gain`”。
2. **全链路 4 处二值性别跳变**：
   - `crates/chimera/src/voice/human_voice.rs`：`male_presence` 布尔分支控制闭合/气声/尾音/RLC `mod0_mode`；
   - `crates/chimera-cli/src/render.rs` L112 / L390 / L1011：`mix.female >= 0.5 || f0 > 145.0`（男高音/女低音在此硬跳变！）；
   - `crates/chimera/src/phonetics/conformer.rs`：性别特征为 `0/1`；
   - `crates/chimera/src/voice/cavity.rs` L55：`CavityVoiceCond.is_female` 为 `±1`。
   - **修法**：统一为连续解剖标量 `female ∈ [0, 1]` 并将 **F0 与生理性别解耦**；RLC 壁面按被动支路导纳强度连续插值（保无源稳定性）；默认男/女端点 100% bit-identical。
3. **`profile.rs` 补齐 `corr_perturb`（slot 105）** 并同步 WASM C-ABI (`VOICE_PROFILE_WASM_LEN` + `src/wasm/wire.ts` + `LAYOUT_VERSION`)。
4. **3D 可视化 ~96 ms 延迟对齐**：`cavity.rs` `latency_samples() = win - 1 + lookahead_hops * hop ≈ 96 ms`（32 ms + 64 ms），需核查并对齐 3D 舌唇/声门显示时钟与最终可听音频时钟。
5. **彻底阻断 VoicePack 模式的 GPU 推理回退**：`src/ui/speech.ts` 残留的 G384 fallback 在 VoicePack 模式下必须明文禁止；清理 `SpeakStudio.tsx` / `voicePresets.ts` 中的旧 `chcvVoiceId` 与 `speakViaChcvV7` 死代码。

---

## 四、`VoicePack v2`（`.chvoice`）容器协议（先冻协议，后冻内部超参）

先冻结**容器头、模型指纹、CRC、三阶段语义与降级契约**；内部具体 FiLM 层数与 LoRA rank 等 C0 实验出数后再定型。

| Section | 预计大小 | 说明 |
|---|---:|---|
| Header / version / `engine_model_fingerprint` / CRC32 | ~128 B | 校验兼容性；底座升级时触发自动降级或基于摘要重算 |
| Brain statistics + `Δz_s[8]` + confidence `α` | ~64–128 B | Stage 1 韵律与风格残差 |
| Core Physical Profile (~28D) + anatomical latent + confidence | ~128–256 B | Stage 2 等效解剖与声源（跨版本可独立回放） |
| Cavity `speaker_latent[64..128]` | ~128–256 B | Stage 3 共享解码器条件向量 |
| State-conditioned spectral residual (`delta_ltas` / `delta_dual`) | ~256–768 B | 有界频段残差 |
| Optional FiLM / output low-rank refinement (int8 + scales) | ~0 或 4–7 KB | 仅精修版携带，加载期折叠 |
| Lightweight ref acoustic summary (non-reconstructable stats) | ~256 B | 用于诊断与跨版本平滑迁移（不存音频波形） |

- **基础版（Zero-Shot）**：**~1–2 KB**；**精修版（One-Time GPU Refine）**：**~8–10 KB**。

---

## 五、首次 GPU 注册（Enroll）流水线与双模式 Loss

1. **前端质检**：VAD、单说话人检测、带宽估计（8 kHz 电话素材自动锁死 `>4 kHz` 个体修正回先验）、SNR/混响诊断。
2. **锁定 Stage 1 + Stage 2（`<1–2s`）**：提取声学不变量 + `WavLM-SV` / `ECAPA2` → 求解 8–12D 解剖 latent → 生成并锁定 `CoreVoiceProfile` + Brain 统计/`Δz_s`。
3. **Zero-Shot 秒出（`<0.5s`）**：HyperNet 输出初始 `speaker_latent` → 立刻返回 1–2 KB `VoicePack v2`，浏览器 48 kHz 秒播。
4. **一次性后台 GPU 精修（`~10–15s`，可选）**：
   - 用锁定后的 Stage 1+2，通过 `chimera render daemon --disable-cavity --save-meta-json` 一次批量渲染 **3 个优化锚点句 + 2 个独立验证锚点句**（严格核实缓存音频与 Rust 内部 cavity 输入位一致，锁定后绝不边训边改 Stage 1/2）；
   - **Mode A（默认：无文本 / 野生 / 跨语种）**：
     - **严禁**对非平行文本使用帧级 `MR-STFT` 或 `Mel L1`！
     - Loss：$L = L_{\mathrm{SV}} + \lambda_1 L_{\mathrm{stateLTAS}} + \lambda_2 L_{\mathrm{contentKL(base,adapted)}} + \lambda_3 L_{\mathrm{UTMOS\_floor}} + \lambda_4 L_{\mathrm{formant+source\_preserve}} + \lambda_5 L_{\mathrm{prior}}$
   - **Mode B（高置信度同语言 ASR + 强制对齐）**：在跨文本锚点基础上，额外加入 1 条对齐后的 copy-synthesis 锚点，才启用对齐谱包络 / MR-STFT 监督；
   - 按 **2 个独立验证锚点** 选最优 checkpoint（不盲取最后一步），量化打包为 8–10 KB `VoicePack v2` 回传前端并释放 GPU。

---

## 六、分阶段执行路线与硬验收门槛

### Phase C0：地基修补 + 4 组关键假设验证（最高优先级，先跑出决定性证据）
1. 建立独立 worktree `/root/chimera-vocal-synth-clone-v2`（分支 `feat/voice-clone-v2`）。
2. 完成第三节 5 处代码基础修补 + `cavity.rs` 有界 `SpeakerCavityAdapter` 原型 + `VoicePack v2` 容器编解码 + PyTorch↔Rust 数值一致性校验（含量化、min-phase、dual path、lookahead）。
3. 在严格未见说话人 × 未见文本 × `{3s, 5s, 15s}`（含跨录音环境）上跑 **4 组对照实验**，并用**独立于优化目标的 speaker verifier + 盲听**防指标投机：
   - **`C0-A`**：仅 Stage 2 新物理底盘 + Stage 1 统计（确立新底盘纯物理身份上限）；
   - **`C0-B`**：冻结现役 `CHCV0004` + 分频段有界残差（量化单说话人 backbone 的“身份抹除”程度）；
   - **`C0-C`**：冻结现役 `CHCV0004` + FiLM（检验现有内部特征跨说话人表达力）；
   - **`C0-D`**：条件式多说话人 B+（检验联合训练 + 7.50 教师蒸馏 + Stage 2 物理输入的实际收益）。

**Phase C0 硬验收门槛**：
- 默认路径 bit-identical（或 B+ 通过明确非劣性盲测，不低于现役 7.50 基线）；
- 相对 `C0-A`，Stage 3 在未见文本上显著提升独立验证器相似度；
- Faster-Whisper Clean WER 绝对退化 `≤ 1.0 pp`；
- UTMOS 相对同底盘基线降幅 `≤ 0.10`；
- 无系统性 F1/F2/F3 共振峰漂移与声画分离；
- 全套 `cargo test --workspace`、`the_voice_holds`、`bun run test` 通过；实测 48 kHz / 128-sample（2.67 ms deadline）AudioWorklet P99.9 达标且音频线程 0 分配。

### Phase C1：新物理底盘 8–12D 解剖锚定器
- 基于现役 Phase 7 物理底盘重标定解析/轻量锚定器，淘汰过期 `wave32b_anchor_cal.json` 与 `surrogate v10~v13`。

### Phase C2：多说话人 B+ 声腔底座 + Zero-Shot `SpeakerHyperNet`
- 按 C0 胜出架构，在 `/root/datasets/libritts_r_247`（及 48 kHz 零泄露切分）上按 `t14` GPU 满载规范训练完整 `SpeakerHyperNet → (Brain Δ, 8–12D Anatomy Latent, 64–128D Cavity Latent)`。

### Phase C3：一次性精修服务 + CLI / GUI / Plugin 全贯通与清理
- 重构精简 `tools/voice-clone/`（归档/清理旧 WaveNet `chcv_v7_runtime.py` 及历史 surrogate）；
- CLI 支持 `--voice-pack <file.chvoice>`；
- GUI (`SpeakStudio.tsx` / `voicePresets.ts` / `speech.ts`) 贯通 `.chvoice` 录制/上传、Zero-Shot 秒播 + 后台精修热更新、导入/导出与实时 VTL/亮度/气声联动。

---

## 七、已知架构 Limitation（作为预期护栏，避免无效内耗）

1. **SIM-o 客观天花板**：有界 64-band 线性最小相位滤波（无声码器）预期 Zero-Shot `~0.45–0.55`、精修 `~0.55–0.63`（Top-1 ID 可近 100%，但低于端到端神经波形克隆 `0.68–0.78`）。
2. **极端非常态发声**：重度烟嗓/连续重气泡音/双音/纯耳语 ASMR 受参数化声门与 8 ms hop 时间分辨率限制，会趋向更规整常态嗓。
3. **口音与强个人腔调**：为保 WER 禁用逐音素 `phoneShift` 与重型 Brain LoRA，系统本质是“目标音色 + 通用美式英语发音大脑”。
4. **极端 F0/童声与恶劣野生录音**：`<75 Hz` / `>280 Hz` / 童声及强混响/窄带素材会有回缩或高频先验补全感。
5. **跨模式割裂与版本绑定**：Sing/Play 旁路 Stage 3 仅保留 Stage 2 物理骨架；`VoicePack` 强绑定 `CHCV` 底座指纹，底座大升级需降级纯物理或重算。
