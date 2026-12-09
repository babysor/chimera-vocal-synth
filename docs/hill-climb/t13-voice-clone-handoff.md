# 开题交接：下一阶段 · 物理层音色克隆与物理底盘升级（2026-12-09）

本文件承接 `feat/physical-voice-clone`（基于 `t3/exp200-sibilants @ 79a5cb1`）完成的首版**纯物理音色克隆 / 捏音色系统（`VoiceProfile` + 瞬时零样本 `PhysicalVoiceEncoder` + 多核 CMA-ES 现代 TTS Loss 克隆器 + 6 位真人未见留出基准）**，记录已落地能力、同音色 Copy-Synthesis 暴露出的**不可约物理底盘残差**，以及下一阶段「**先补物理底盘，再推二期克隆与现代 TTS 梯度控制**」的研发路线。

先读 `AGENTS.md`、`docs/hill-climb/README.md`、`docs/hill-climb/t12-source-timbre-handoff.md`、`docs/hill-climb/biomimetic-tier2-knowhow.md` 及首期实测报告 [physical-voice-clone-report.md](physical-voice-clone-report.md)。

> **分支整合提醒**：
> - `feat/physical-voice-clone` 已变基至 `79a5cb1`（`5fd84e5` + `2d77a44`），与当前 `t3/exp200-sibilants` 零冲突。
> - 主工作区若存在未提交的 **650 Hz 咽腔黏膜共振器（`SPOKEN_MUCOSA_HZ = 650`, `Q = 0.9`, `R = 10000`）** 改动，合入时需在 `crates/chimera/src/voice/human_airway.rs` 保留两者共存（并可将黏膜共振器 `mucosaR / mucosaHz` 纳入 `VoiceProfile` 成为说话人可调物理维度）。

---

## 一、首期物理音色克隆基线（36 句严格未见留出集）

6 位 TSP 48 kHz 真人（男：`ML` 83 Hz / `MF` 114 Hz / `MH` 137 Hz；女：`FI` 160 Hz / `FA` 188 Hz / `FC` 234 Hz），**每人仅 4 句（~10 s）拟合，6 句互斥未见句评测**（试听页：`out/hill/voice-clone/listen.html`；数据：`out/hill/voice-clone/benchmark_report.json`）：

| 模式（36 句未见） | 去通道 `WavLM-SV` | 6 说话人 Top-1 识别率 | DTW `Log-Mel L1` | `MR-STFT` | `LTAS` Mel L1 | `WavLM L1–3` | `500–1k` Δ | `UTMOS` | Whisper WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`default`（默认模板）** | `0.7310` | `30.6%` | `10.66 dB` | `2.535` | `3.66 dB` | `0.4794` | `+0.80 dB` | **`3.767`** | `8.08%` (`24/297`) |
| **`encoder`（瞬时 <0.2 s）** | `0.7798` | `66.7%` | `10.80 dB` | `2.522` | `3.38 dB` | **`0.4682`** | `+1.83 dB` | `3.605` | `10.44%` (`31/297`) |
| **`cloned_bal`（`source=0.40, rate=1.0`）** | `0.8248` | `63.9%` | `10.89 dB` | `2.529` | `3.46 dB` | `0.4728` | `+1.46 dB` | `3.546` | **`6.73%` (`20/297`)** |
| **`cloned_max`（`source=1.0, rate=1.0`）** | **`0.8322`** | **`83.3%`** | `10.76 dB` | `2.494` | `3.07 dB` | `0.4746` | `+1.35 dB` | `3.381` | `12.79%` (`38/297`) |
| **`cloned_cs`（+ 真实 F0/时长）** | `0.8231` | `69.4%` | **`10.08 dB`** | `2.836` | **`3.01 dB`** | `0.4710` | `+1.35 dB` | `3.347` | `16.16%` (`48/297`) |

**四组物理参数留一因果消融结论**：
- **`f0 + tract`（纯声道/侧腔长度与耦合）** 单独就将 `WavLM-SV` 从 `0.7310 → 0.8112`（识别率 `30.6% → 63.9%`）且 **WER 绝对零退化（`8.08%`）**；
- **`walls + posture + glottis`** 进一步将 `WavLM-SV` 推至 `0.8322`（识别率 **`83.3%`**），但无质量护栏叠加时会拖累 `UTMOS`（`3.58 → 3.38`）和 `WER`（`8.08% → 12.79%`）；
- **语速陷阱**：把目标说话人的快速语速直接写进 `rate`（`1.13–1.25×`，即实际 `READING_RATE ≈ 1.07`）会触发离散辅音闭塞欠冲，拉高 WER 并降低声纹识别率（`72.2% → 83.3%` 仅靠锁回 `rate=1.0`）。

---

## 二、同音色 Copy-Synthesis 暴露的四大「物理底盘」短板（下一阶段核心切入点）

人耳盲听 `listen.html` 与 `cloned_cs` 量化残差完全一致——即使把同一真人的 30 维 `VoiceProfile`、F0 曲线和总时长都对齐，仍有 4 个靠现有参数**拧不平的物理底盘瓶颈**：

### 切口 1：中低频 `350–500 Hz` 凹陷（`−1.54 dB`）与 `500–1000 Hz` 桶音（`+1.35 dB`）
- **实测残差**：`cloned_cs` 6 频带均值（`synth − human`）为 `80–350: −0.79`, **`350–500: −1.54`**, **`500–1000: +1.35`**, `1–2k: −0.76`, `2–4k: −0.61`, `4–8k: −0.79 dB`。
- **物理诊断**：即便放开 `pharynxWallR / oralWallR / wallMassScale / larynxOffset / pharynxScale`，软组织壁面在 `1/(2ωm)` 惯性上限约束下仍无法同时兼顾 `500–1000 Hz` 阻尼与 `350–500 Hz` 低中频厚度。
- **物理底盘补充方向**：
  1. 与并行推进的 **650 Hz 非辐射咽腔黏膜共振器（`set_mucosa`）** 联动验证：把它直接放到 6 位同音色 `cloned_bal` / `cloned_cs` 上测，看 `500–1000 Hz` 不可约残差和 `WavLM L1–3` 是否成块下降；
  2. 将 `mucosaR` / `mucosaHz`（及可选咽-口阻抗过渡锥度）暴露进 `VoiceProfile`，让不同说话人拥有独立的 F1 阻尼中心。

### 切口 2：F2/F3 个体共振峰分布仍差 `113–179 Hz`（均匀腔长缩放的天花板）
- **实测残差**：`cloned_cs` 上 6 位说话人的 `F1` 误差已压至 `24–59 Hz`，但 **`F2` 中位绝对误差仍高达 `113–179 Hz`**（如 `FA` 179 Hz、`MH` 150 Hz、`MF` 149 Hz）。
- **物理诊断**：目前 `VoiceProfile` 只能整体缩放 `pharynxScale` / `oralScale`（均匀拉伸一维管长），无法表达真实人类个体差异极大的**横截面积分布与硬腭/舌体几何形态**（Story 2005 声道主成分：咽口截面积比、硬腭穹窿高度、舌体半径、下颌–舌体联动 `#107`）。
- **物理底盘补充方向**：
  1. 在 `HumanAirway` / `VoiceProfile` 增加 **2–3 个正交截面积形态维度**（例如：咽腔截面积倍率 `pharynxAreaScale`、前口腔/硬腭穹窿高度偏移 `palateArchOffset`、唇截面积/圆展系数 `lipAreaScale`），均在 `HumanVocalTract` 或管段面积映射层零分配生效、且不破坏辅音接触闭塞（通过仅在非闭塞区平滑生效或保留接触投影）；
  2. 推进 **`#107` 下颌转角 `phi` 带动舌体中心 `b`**（配合 `chimera calibrate` 验证），补齐大开口元音与个体口腔开度导致的 F1–F2 动态轨迹差。

### 切口 3：声源个体化与 `UTMOS` 的硬冲突（静态参数 vs 真实活声门）
- **实测残差**：
  - `cloned_max` 为了把说话人识别率推上 `83.3%`，被迫把 `chinkScale / roughness / oqDelta / zipperWedgeMs` 拉向边缘，导致 `UTMOS` 从 `3.767` 掉到 `3.381`（`-0.386`）；
  - 即使完全拟合后，高表现力说话人的 `H1−H2 std` 仍远低于真人（`MF: 2.05 vs 4.03 dB`、`FI: 3.49 vs 4.88 dB`、`FA: 3.30 vs 4.75 dB`）。
- **物理诊断**：现有 `ParametricGlottis` 缺乏**随跨声门压差/声道负载/语境自然呼吸的生理非线性声带特性**（不同人真正的声源差异在于声带厚度/弹性/声门下压响应斜率/动态开商跨度，而不是固定加白噪 roughness 或漏气 chink）。
- **物理底盘补充方向**：
  1. **声门动态个性化维度**：在 `VoiceProfile` 中先暴露已有的动态耦合斜率（`dpCouple`、`onsetCouple`、`effortSharpSlope`、`f0PerCm`），检验是否能用“发声动态性格”替代静态 `roughness/chink`，在不伤 `UTMOS` 的前提下保持 `80%+` 说话人识别率；
  2. **重启 `TwoMassGlottis v5.5`（见 `biomimetic-tier2-knowhow.md`）**：定点攻克男声 `p_supra` 反冲低通与 `osc_gate` 首周期吞音，用物理声带质量/刚度/碰撞阻尼参数作为终极个体发声源，直接用这 6 位同音色真人验证 `H1−H2 std`、`WavLM L1–3` 与 `UTMOS`。

### 切口 4：二期克隆算法升级（解决「追 SV 伤 UTMOS / WER」与离线梯度化）
在物理底盘补强之后，二期 `tools/voice-clone/` 升级 3 项关键能力：
1. **将 GPU `UTMOS`（`utmos22_strong`）直接纳入克隆目标函数护栏**：单条 24 kHz/16 kHz 推理在 RTX 5090 上仅数毫秒，加入 `max(0, utmos_floor - utmos_pred)` 软罚项，彻底根除 CMA-ES 靠牺牲自然度刷 `WavLM-SV` 的作弊路径。
2. **用新物理底盘重训二期 `PhysicalVoiceEncoder`**：覆盖新增的截面积形态、黏膜阻尼与动态声门参数，并加入**微弱房间混响 + 多语速 + 真人-合成域对齐**数据增强，把瞬时零样本识别率从 `66.7%` 推向 `80%+`、同时守住 `UTMOS ≥ 3.65`。
3. **打通「同音色可微神经代理 / 连续协同控制轨」实验**：固定 6 位已克隆真人的 `.voice.json`，训练轻量可微代理 `(VoiceProfile, 帧级 17 维器官+声源轨) → (80-bin Log-Mel / WavLM L1–3)`，第一次用现代 TTS 的帧级 `MR-STFT + Mel + Perceptual Loss` 反向传播优化连续协同发音，直击 `Log-Mel L1 10.08 dB` 与 `WavLM L1–3 0.47` 的剩余天花板。

---

## 三、推荐的下一阶段执行顺序

1. **先验收并行 650 Hz 咽腔黏膜共振器在 6 位同音色说话人上的真实收益**（只需跑 1 次 `benchmark_clone.py --eval-only` 对比，~2 分钟），确认 `500–1000 Hz` 不可约残差下降幅度，并把 `mucosaR/Hz` 接入 `VoiceProfile`。
2. **攻物理底盘短板 2（声道横截面积形态参数：咽腔面积比 / 硬腭穹窿高度 / 唇面积系数）**：验证在 6 位真人上能否把 `F2` 误差从 `113–179 Hz` 显著压低、且不伤 `UTMOS` 和 `WER`（零分配、16–96 kHz 全稳、默认 bit-identical）。
3. **攻物理底盘短板 3（动态声门个性化 + `TwoMassGlottis v5.5` 定点突破）**：解决高相似档 `UTMOS` 下滑与 `H1−H2 std` 冻结问题。
4. **物理底盘定型后，升级二期克隆器（加 UTMOS 护栏 + 重训 `PhysicalVoiceEncoder`）并接入 Speak Studio 浏览器 UI 捏音色/导入 `.voice.json` 面板**。
