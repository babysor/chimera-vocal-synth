# 交接与工程手册：`CHCV0002` 六维正交突破 + 100 倍效率 GPU 满载训练 / DPO / GRPO 铁律（2026-12-12）

本文件承接 `t3/exp200-sibilants`（基线 `4ecc867`，`CHCV0001` 时代 `tsp36_def qMOS = 3.436 / libritts8 = 3.234 / sub_a Bab = 20.33%`），记录：
1. **最高优先级工程铁律**：以后所有神经网络训练、WOLA 声腔优化、CHCF 韵律 GRPO / DPO 迭代，**必须遵守 100 倍效率 GPU 满载规范**（杜绝 12% 利用率空转）；
2. **彻底弃掉 `CHCV0001`**，全面升级至纯 `CHCV0002`（32 频带 `65–7600 Hz`、Audio+Text+Voice+Emotion 混合因果 WOLA）；
3. **6 个正交突破口**的实现细节、已验证踩坑与最终全量未见盲测成绩单。

---

## 一、100 倍效率训练 / GRPO / DPO GPU 满载工程铁律（必读！）

> **红线原则**：启动任何 GPU 训练 / DPO / GRPO 任务后 **30–60 秒内必须查一次 `nvidia-smi`**。若 `utilization.gpu < 70%` 或功耗低于显卡 TDP 一半（RTX 5090 上低于 ~200 W），**立即停机定位瓶颈，绝不带着 10%–20% 利用率硬跑几十分钟**。

### 1. 五条实测提速 5–10× 的核心法则（均已在本机 RTX 5090 32 GB 上实证）

1. **绝不全局关闭 cuDNN（`torch.backends.cudnn.enabled = False` 是头号性能杀手）**
   - 陷阱：UTMOST 冻结的 `BiLSTM`（`net._run_lstm` 与 `net.utmos22.blstm`）在 eval 模式下反传会触发 cuDNN packed-RNN 限制；若全局关闭 `cudnn.enabled = False`，会把占 95% 计算量的 **WavLM-Large、UTMOS22 Wav2Vec2、wav2vec2-espeak、以及 `CHCV0002` DWConv+GRU** 全部降级出 Tensor Core 慢路径（实测 GPU 利用率暴跌至 **12% / 124 W**）。
   - 正解：全局开启 `cudnn.enabled = True` + `allow_tf32 = True` + `cudnn.benchmark = True`，**仅用 `with torch.backends.cudnn.flags(enabled=False):` 精准包裹 `net._run_lstm` 和 `net.utmos22.blstm` 两个冻结 BiLSTM**。
2. **禁止在训练主循环里做 `B = 1` Python 逐条发射**
   - 陷阱：`for w in w_recs: net.utmos22.embed(w.unsqueeze(0))`、`for uid in uids: forward_wola_one(uid)`、`for k_i: w2v_logits(w)` 会产生数百次小 Kernel 发射，CPU 调度比 GPU 计算还慢。
   - 正解：**全链路整批单次发射**——`forward_cav_batched([B, 95, T_max])` → 整批 `torch.fft.irfft` + `F.fold` → 整批 `net.utmos22.wav2vec2(raw_bat)`（带精确 conv-stride 有效帧掩码防零填充偏置）→ 整批 `net.encode(bat, am, side_b)` → 整批 `w2v(bat, attention_mask=am)`（单次发射覆盖全部 Babble/Clean/SSN 样本）。
3. **长度分桶动态大 Batch 吃满显存（BF16 冻结裁判）**
   - 冻结裁判（UTMOST + wav2vec2-espeak）全部 `.to(torch.bfloat16)` 加载，配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
   - 训练样本按 `len16 + N(0, 1600)` 排序分桶，动态预算 `B = 12, max_len * B <= 640_000`（RTX 5090 空闲 ~21 GB 显存下实测稳占 15–20 GB、0 OOM，吞吐从 **2.2 句/秒 → 8.0 句/秒（+3.7×），GPU 利用率 12% → 85–100%，功耗 124 W → 289 W**）。
4. **离线预渲染 + 磁盘特征缓存 + `pin_memory()` + 异步 H2D**
   - 2,051 句 48 kHz 底座 WAV + 16 kHz STFT + 95 维因果特征 + 真实 8 人 TSP Babble/SSN `wav2vec2-espeak` 基准 KL 一次性落盘缓存（`cache_16k_v2.pt`），每次重启加载仅需 5–20 秒；CPU 张量统一 `.pin_memory()` + `.to(device, non_blocking=True)` 重叠搬运与计算。
   - 严禁在每个训练 epoch 内做 48 kHz CPU `np.fft` / `librosa.resample` 验证；epoch 内验证全部走 GPU 整批 16 kHz WOLA（136 句 + Whisper 仅 **22.9 秒**），仅在最终候选检查点上跑完整 48 kHz Rust CLI 盲测。
5. **DPO / GRPO / 物理搜索的 100 倍效率范式**
   - **GRPO/DPO 策略采样与打分必须解耦且全并**：Rust `chimera render daemon --jobs 32` 多核并行一次性渲染整组候选（`K = 8 × B` 条），随后 GPU 裁判 `FastUTMOSTJudge.score_paths(..., batch_size=16)` 单批打分，再在 GPU 上做多步 PPO/GRPO/DPO 策略更新（避免 1 句渲染 + 1 句打分串行乒乓）。
   - **课程式护栏（Curriculum Guardrail）优于冷启动死锁**：第一阶段放宽 Babble KL 边际（`+0.05`）让 `qMOS` 快速爬坡，第二/三阶段再收紧 Babble（`-0.38`）+ Clean KL（`0.10`）+ 辅音高频保底（`-0.3 dB`）+ 100% 样本 `w2v` 覆盖，避免冷启动梯度冲突空耗 epoch。
   - **物理层微调先做 15 秒 DEV 小探针，绝不直接盲跑 18 代 48 kHz CMA-ES**（实测 5 点 Pareto 扫描 20 秒找到的全局最优点远胜 18 代盲搜且不炸 Babble）。

---

## 二、六大突破口落地汇总与已证伪踩坑

### 1. 突破口 ① + ⑥：弃掉 `CHCV0001`，全面升级纯 `CHCV0002`（32 频带混合因果 WOLA）
- **引擎实现**：[cavity.rs](../../crates/chimera/src/voice/cavity.rs)、[conformer.rs](../../crates/chimera/src/phonetics/conformer.rs)、[human_voice.rs](../../crates/chimera/src/voice/human_voice.rs)、[engine.rs](../../crates/chimera/src/engine.rs)
  - 彻底删除 `CHCV0001` 解析分支与魔数兼容，仅保留 `CAVITY_MAGIC = b"CHCV0002"`；
  - 32 频带 log 分布（`65–7600 Hz`），`d = 160`，`max_db = 11.0`，`smooth_tau_s = 6 ms`，`in_ch = 95` = 68 音频 + **6 声线物理摘要**（`is_female, log2(f0/120), pharynxScale, oralScale, epilarynx, breathiness`）+ **5 情绪 one-hot** + **16 因果文本/音素/重音/位置特征**；
  - `CausalWolaCavity::step_at(x, self.clock)` 直接绑定 `HumanVoice::clock`，确保浏览器 AudioWorklet 延迟加载权重或切换 Sing↔Speak 后与 `Engine::schedule` 的 `t0_offset` 精确对齐；
  - 48 kHz int8 Rust vs float32 PyTorch 波形一致性实测 `pearsonr = 0.999988`（男中性）、`0.999945`（女长句 66 spans）、`0.999990`（235 Hz 高音女声）、精确因果延迟 `1535` 样点（`win - 1`）。
- **严格隔离的多域训练集**：2,051 句（1,915 训练 + 136 开发验证），与 `tsp36 / sub_a_held / seed_res / libritts8 / expr66` **零重叠**，涵盖短句、500+ 条 3.5–6.5s 长复句/叙事 prose、5 情绪/疑问/感叹、预设/克隆连续谱与 248 Hz 高音女声。

### 2. 突破口 ②：WOLA 闭环 6-Head `CHCF0002` GRPO
- 修复 [render.rs](../../crates/chimera-cli/src/render.rs) daemon 忽略单条 `"override"` 的 bug 后，在开启 WOLA 的引擎上联合微调 6 头（`step012` 最优，写入 `tools/prosody-server/chcf0002-en-utmost.pt` 与 `public/data/prosody-en.chcf.gz`）。
- 激活 `ProsodyConfig::default()`：`a_br = 0.78, br_floor = 0.83, a_src = 1.25`，将声门动态 `h1h2_std_db` 从 `3.89 dB` 拉至真人区间 **`4.71–5.57 dB`**。

### 3. 突破口 ③：GUI WASM / Worklet 透传 `srcSpans` + `cavitySpans` + `cavityEmotion` & 纯 Rust 默认优先
- [crates/chimera-wasm/src/lib.rs](../../crates/chimera-wasm/src/lib.rs)、[api.rs](../../crates/chimera-wasm/src/api.rs)、[processor.ts](../../src/worklet/processor.ts)、[AudioEngine.ts](../../src/audio/AudioEngine.ts)、[speech.ts](../../src/ui/speech.ts)：
  - 打通 `Plan.srcSpans` 与 `Plan.cavitySpans` 到 AudioWorklet C ABI（含 `t0_offset` 时钟偏移与 `cancel_score` 清理）；
  - 浏览器英文朗读默认优先走纯 Rust `CHCF0002 + CHCV0002`（含 `head_src` + 零自动切句 `HeadPause`），本地 GPU G384 (`:8766`) 退为备选。

### 4. 突破口 ④：声门微物理联合调优 & `lipBaffle` 下界验证
- 放开 `lip_baffle` 硬下界 `0.45 → 0.20`（[network.rs](../../crates/chimera/src/airway/network.rs)、[human_airway.rs](../../crates/chimera/src/voice/human_airway.rs)、[profile.rs](../../crates/chimera/src/voice/profile.rs)）。
- **已证伪**：`lipBaffle < 0.45` 虽能推高 `crest_db`（`17.83 → 20.15`），但会单调恶化 `qMOS`、`UTMOS22`、`SSN` 与 `Babble`；实测最优为 **`0.50`**。
- 锁定 Pareto 胜出声门参数（[human_voice.rs](../../crates/chimera/src/voice/human_voice.rs)）：`lip_baffle = 0.50, dp_couple = 0.80, onset_couple = 0.75, oq_dyn = 1.42, fold_open_phase_bias = 0.035, zipper_wedge = 0.265 M / 0.278 F, f0_tilt_couple = 0.0, subglottal_couple = 0.0`。

### 5. 突破口 ⑤：情绪 / 疑问 / 感叹全线升级
- **已证伪**：在纯中性 `CHCV0001` 下对情绪跑 CMA-ES（带 `q_floor = 3.25`）会把 Angry 压平回中性；正确路径是物理端给清零噪声的情绪基座 + `CHCV0002` 接入 `emotion_id` 并直接对 UTMOST 可微情绪分支 `average_emotion_branch` 反传 `eMOS`。
- 实测盲测 `expr66`：`emo_Angry eMOS` 从 `2.570` 跃升至 **`4.366`**（+1.796），`question qMOS` `2.982 → 3.419`，`exclamation qMOS` `2.750 → 3.241 / eMOS 3.086 → 3.652`。

---

## 三、最终严格未见盲测成绩单（`SWA 65/35` 锁版，`step3_blind_eval.py`）

全量严格未见盲测对比（零数据重叠，`CHCV0002 SWA 65/35 = 0.65 × S3_EP04 + 0.35 × Turbo_EP10`，48 kHz Rust CLI 实测）：

| 盲测集 / 指标 | 基线 `4ecc867` (`CHCV0001`) | **`CHCV0002 SWA 65/35`（终版）** | 真人参照 | 净变化 |
|---|---:|---:|---:|---:|
| **`tsp36_def`** (`qMOS / eMOS / U22`) | `3.436 / 4.387 / 4.089` | **`3.822 / 4.467 / 4.162`** | `3.773` | **+0.386（超真人 +0.049）** |
| **`tsp36_clones`** (`qMOS / eMOS / U22`) | `3.371 / — / —` | **`3.774 / 4.370 / 4.103`** | `3.773` | **+0.403（克隆追平真人）** |
| **`sub_a_held`** (`qMOS / U22 / SSN / Bab`) | `3.537 / — / — / 20.33%` | **`3.856 / 4.156 / 10.00% / 17.00%`** | — | `q +0.319`, **`Bab -3.33 pp`** |
| **`seed_res`** (`qMOS / U22 / SSN / Bab`) | `3.316 / — / — / 22.08%` | **`3.734 / 4.164 / 13.75% / 16.67%`** | — | `q +0.418`, **`Bab -5.41 pp`** |
| **`libritts8`** 长复句 (`qMOS / eMOS / U22`) | `3.234 / — / —` | **`3.629 / 4.352 / 4.040`** | `3.717` | **+0.395** |
| **`expr66` — `emo_Neutral`** (`q / e / U22`) | `3.572 / 4.478 / —` | **`4.087 / 4.538 / 4.192`** | — | **+0.515 qMOS** |
| **`expr66` — `emo_Angry`** (`q / e / U22`) | `— / 2.570 / —` | **`3.563 / 4.325 / 3.832`** | — | **+1.755 eMOS** |
| **`expr66` — `emo_Sad`** (`q / e / U22`) | — | **`3.675 / 4.351 / 3.733`** | — | — |
| **`expr66` — `emo_Happy`** (`q / e / U22`) | — | **`3.547 / 4.116 / 3.678`** | — | — |
| **`expr66` — `emo_Surprise`** (`q / e / U22`) | `2.469 / 2.919 / —` | **`2.912 / 3.192 / 3.473`** | — | **+0.443 q / +0.273 e** |
| **`expr66` — `question`** (`q / e / U22`) | `2.982 / — / —` | **`3.377 / 4.052 / 4.032`** | — | **+0.395 qMOS** |
| **`expr66` — `exclamation`** (`q / e / U22`) | `2.750 / 3.086 / —` | **`3.037 / 3.747 / 3.512`** | — | **+0.287 q / +0.661 e** |
| **物理声源指标** (`HNR / crest / h1h2_std`) | `11.4 / 17.5 / 3.89 dB` | **`10.60 dB / 18.08 dB / 4.53–5.38 dB`** | `10.6 / 19.5 / 4.7–5.5` | HNR 与 H1−H2 贴合真人 |

> 注：未测项为无头 Chromium Playwright 布局检查（当前容器未安装 `chrome-headless-shell` 二进制）。
