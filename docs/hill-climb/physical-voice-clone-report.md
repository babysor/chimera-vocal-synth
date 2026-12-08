# Physical Voice Cloning, Sculpting & Same-Speaker Modern TTS Loss (`VoiceProfile`)

日期：2026-12-08  
分支：`feat/physical-voice-clone`（基于 `3cfef8d` 隔离 worktree，未改动 `t3/exp200-sibilants` / `main`）

## 一、目标与架构

在不引入任何音频采样或神经发声器的前提下（100% 纯物理 FDTD 气道 + Birkholz–Titze 动态拉链声门），为 CHIMERA 建立**显式低维物理说话人空间（`VoiceProfile`）**以及两条互补的音色克隆路径：

1. **核心引擎层（零分配、默认 100% bit-identical、16–96 kHz 全稳）**：
   - `crates/chimera/src/voice/profile.rs`：`VoiceProfile`（32 维引擎可调物理参数 + `base: BodyMix`、`f0Hz`、`accent`、`rate`，内置 5 个手捏预设：`baritone` / `crisp_tenor` / `warm_alto` / `breathy_soprano` / `nasal_narrator`），覆盖：
     - **声道与侧腔声学尺度（6 维）**：`pharynxScale`、`oralScale`、`tracheaScale`、`nasalScale`、`valleculaScale`、`sphenoidScale`、`nasalCoupling`（在 FDTD 求解器内独立缩放腔长并受 `n * dx_stable` CFL 硬钳位，不干扰 `1/k³` 湍流缩放与辅音调音点）；
     - **管壁与辐射声学（6 维）**：`pharynxWallR`、`oralWallR`、`wallMassScale`、`thermalLossScale`、`lipRadiation`、`tracheaRad`；
     - **习惯性发声姿态基线（Laver 1980，5 维）**：`larynxOffset`、`epilarynx`、`rootOffset`、浊音门控 `velumBias`（保证清塞音闭塞不漏气）、`jawOffset`、`lipProtOffset`；
     - **发声源与动态拉链参数（13 维）**：`pressure`、`tension`、`brightness`、`breathiness`、`roughness`、`oqDelta`、`chinkScale`、`zipperWedgeMs`、`returnFilletMs`、`skew2`、`mucosalLag`、`sheenScale`、`tailCreak`。
   - 已接通 `HumanVoice::apply_voice_profile` / `Engine::set_voice_profile`、WASM C-ABI `engine_set_voice_profile` / `engine_clear_voice_profile`（复用 32-slot `values` 缓冲，不改变 `LAYOUT_VERSION`）、TypeScript `AudioEngine.setVoiceProfile` / `VoiceProfile`，以及 CLI `chimera render text --profile` 与 `chimera render texts`（支持每条任务独立 `"profile"`、Copy-Synthesis `"f0_track"` 与 `"seg_durs"`）。

2. **两条纯物理克隆管线（`tools/voice-clone/`）**：
   - **瞬时零样本编码器（`PhysicalVoiceEncoder`，`<0.2 s`）**：在 1,600 个随机物理说话人（3,200 条合成语料，零外部版权数据）上自监督训练反演网络，将去通道 `WavLM-SV (512-d) + 80-bin Log-Mel 均值/方差 + 6 频带 + Praat F0/F1-F3/HNR/H1-H2` 直接映射到 28 维物理参数。未见验证集可恢复 $R^2$：`f0Hz=0.96`、`oralScale=0.94`、`pharynxScale=0.90`、`epilarynx=0.88`、`larynxOffset=0.63`、`valleculaScale=0.61`、`chinkScale=0.60`。
   - **精调 Analysis-by-Synthesis 克隆器（`clone_voice.py`）**：用 `PhysicalVoiceEncoder` 热启动，以多核 Rust `chimera render texts` + GPU 现代 TTS 复合 Loss（去通道/原始 `WavLM-SV` + DTW 对齐 80-bin `Log-Mel L1` + 3 尺度 `MR-STFT` + `LTAS` + 6 频带）跑 CMA-ES，反推出 ~700 B 的可移植 `.voice.json` 物理音色文件。

---

## 二、6 位真人说话人未见留出集评测（TSP 48 kHz）

选取覆盖全音域的 6 位真实说话人（3 男：`ML` 83 Hz、`MF` 114 Hz、`MH` 137 Hz；3 女：`FI` 160 Hz、`FA` 188 Hz、`FC` 234 Hz），**每人仅用 4 句（~10 s）拟合，在严格互斥的 6 句未见句子（共 36 句）上评测**：

| 模式（36 句未见留出） | 去通道 `WavLM-SV` | 6 说话人 Top-1 识别率 | DTW `Log-Mel L1` | `MR-STFT` Loss | `LTAS` Mel L1 | `WavLM L1–3` DTW | `500–1k` Δ vs 真人 | `UTMOS` | Whisper `medium.en` WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`default`（默认男女模板）** | `0.7310` | `30.6%` | `10.66 dB` | `2.535` | `3.66 dB` | `0.4794` | `+0.80 dB` | **`3.767`** | `8.08%` (`24/297`) |
| **`encoder`（瞬时零样本 <0.2 s）** | `0.7798` | `66.7%` | `10.80 dB` | `2.522` | `3.38 dB` | **`0.4682`** | `+1.83 dB` | `3.605` | `10.44%` (`31/297`) |
| **`cloned_bal`（平衡档 `source=0.40, rate=1.0`）** | `0.8248` | `63.9%` | `10.89 dB` | `2.529` | `3.46 dB` | `0.4728` | `+1.46 dB` | `3.546` | **`6.73%` (`20/297`)** |
| **`cloned_max`（高相似档 `source=1.0, rate=1.0`）** | **`0.8322`** | **`83.3%`** | `10.76 dB` | `2.494` | `3.07 dB` | `0.4746` | `+1.35 dB` | `3.381` | `12.79%` (`38/297`) |
| **`cloned_cs`（克隆 + 真实 F0/时长 Copy-Synth）** | `0.8231` | `69.4%` | **`10.08 dB`** | `2.836`* | **`3.01 dB`** | `0.4710` | `+1.35 dB` | `3.347` | `16.16%` (`48/297`) |

*(注：真人参照 `UTMOS = 4.228`；`cloned_cs` 的 `MR-STFT` 走无 DTW 直接逐帧对齐，因此受细微词边界偏移影响。)*

### 四组物理参数留一因果消融（36 句未见留出，`rate = 1.0`）

| 子集 | `WavLM-SV` | 6-Spk ID Top-1 | `UTMOS` | Whisper WER |
|---|---:|---:|---:|---:|
| `f0_only` | `0.7661` | `44.4%` | `3.631` | `8.42%` (`25/297`) |
| **`f0 + tract`（纯声道/侧腔尺度）** | **`0.8112`** | **`63.9%`** | `3.578` | **`8.08%` (`24/297`)** |
| `f0 + posture`（喉位/会厌/舌根/腭咽） | `0.7773` | `58.3%` | `3.612` | `9.09%` (`27/297`) |
| `f0 + walls`（管壁阻尼/质量/粘热/辐射） | `0.7751` | `47.2%` | `3.602` | `8.75%` (`26/297`) |
| `f0 + glottis`（声门拉链/开商/气声） | `0.7511` | `44.4%` | `3.590` | `9.43%` (`28/297`) |

**关键结论**：
1. **声道几何尺度（`tract`）是纯物理音色克隆的第一主引擎**：仅靠 `f0 + tract` 就贡献了 `+0.080` `WavLM-SV` 与 `+33.3 pp` 说话人识别率，且 **WER 绝对零退化（`8.08%`）**。
2. **平衡正则档 `cloned_bal` 达到最佳综合点**：保持 `tract = 1.0`、温和混合声源/管壁/姿态（`source = 0.40`）、并锁定默认朗读语速（`rate = 1.0`）后，`WavLM-SV` 跃升 `+0.0938`（`0.7310 → 0.8248`），同时 **Whisper WER 反而比默认基线下降 `-1.35 pp`（`8.08% → 6.73%`）**！

---

## 三、同音色 + Copy-Synthesis 暴露出的「不可约物理残差」

当我们把**同一位说话人的音色、F0 轮廓与语速**全部对齐（`cloned_cs`）后，第一次真正看清了 CHIMERA 物理底盘无法通过调参填平的**不可约残差（Irreducible Physical Residual）**：

1. **6 频带残差（`synth − human`，36 句均值）**：
   - `80–350 Hz`：`−0.79 dB`
   - **`350–500 Hz`：`−1.54 dB`**（低中频偏凹）
   - **`500–1000 Hz`：`+1.35 dB`**（即便全自由度放开管壁阻尼、喉位与咽腔长度，中低频 F1 仍稳定偏鼓 `+1.35 dB`，说明这是 1D FDTD 咽口交界/F1 阻尼方程本身的结构特征，而非单个说话人体形偏差）
   - `1–2 kHz`：`−0.76 dB`、`2–4 kHz`：`−0.61 dB`、`4–8 kHz`：`−0.79 dB`
2. **声门动态天花板依然清晰可见**：
   - 在高音域/表现力强的说话人上（如 `MF` `H1−H2 std 2.05 vs 4.03 dB`、`FI` `3.49 vs 4.88 dB`、`FA` `3.30 vs 4.75 dB`），静态声门偏置无法补齐句内逐音节声门呼吸动态，仅能靠 F0 变化间接带出部分 `H1−H2 std`。
3. **浅层神经声学 `WavLM L1–3` 不可约下限约 `~0.468–0.471`**（较默认 `0.479` 仅下降 `~0.01`），而配对 `DTW Log-Mel L1` 最低压到 **`10.08 dB`**（其中相当一部分来自 `planner.rs` 离散阶梯手势与真实连续协同发音的帧级谱差）。

这直接为下一步指明了**可量化的现代 TTS Loss 研发闭环**：
- 先用已克隆好的 6 套 `.voice.json` 锁定说话人身份，从此任何物理层改动（如 `TwoMassGlottis v5.5`、`#107` 下颌–舌体联动）或控制层连续协同改动，都可以直接在这 6 位同音色真人上算 **配对 `Log-Mel L1`、`MR-STFT`、`WavLM L1–3` 和 `350–500 / 500–1000 Hz` 不可约残差**！
