# 开题交接：英语朗读新一波实验（2026-12-04；2026-12-07 合并前收口更新）

> **2026-12-07 合入 `main` 前收口状态（基于 `a6b6017` + 回归修复）**：
> - 下文主体记录截至 Exp 241（`df64689`）的历史脉络；此后本分支继续合入了 Exp 242–288、后龈音 `/ʃ dʒ/` 唇张开（`4c7b6aa`）、延迟浊擦音 `/v/`（`432ca8d`）、词尾 `/vz/` 交接（`e138bc5`）以及 *fork reads a soft hill* 专项回归修复（`f355b78..a6b6017`）。
> - 本次合入前收口已补齐：#203 软腭-舌体防穿模（`human.rs`，`VELUM_REST = 0.3` 含 `pal0` 过渡混合）、去掉 `ff27bd4` 对词内 `/ɹm/` 的多余开唇保持、恢复 `LABIO_SLIT_HZ = 5200 Hz`（修女声 `/f/ > /h/` +6 dB）、将 `z/v_open_delay` 与软腭鼻音 `nasal_closure_delay` 40 ms 限定回英语朗读路径、修复过时单元测试并完成双次 golden bless。
> - **当前收口实测基线**：
>   - `cargo test --workspace`：全绿（0 失败，含 `the_voice_holds` 16–96 kHz、`velum_rest`、全套 golden 与 `chimera-plugin` 57/57）；`tsc --noEmit` 通过；`bun test ./tests` 129/129 通过（`tests/wasm-engine.test.ts` 已补 30 s 超时；注意若 `out/hill/` 含旧源码镜像，`bun test tests` 会误扫镜像，应限定 `./tests`）。
>   - 英语朗读四柱白盒韵律：**TOTAL 0.418**（MacroF0 `0.176` / MicroF0 `0.113` / Rhythm `0.986` / EndVQ `0.396`，男声 HNR 均值 `8.88` vs TSP `8.93`）；**Subset-A** UTMOS `3.787` / Train WER `1.66%` (5/302) / Held WER `6.33%` (19/300)；**NLP** UTMOS `3.598` / WER `1.11%` (4/360)。
>   - 唱歌护栏（CSD 50 首，7,220 音符）：`0` 失时 / `0` 丢手势 / 训练分 `0.557`（vs `e138bc5` `0.560`，`-0.003`，零护栏破线）；实时性能 `os=2` 空闲中位 **`38.7%`** 单核（`1.03 ms / 128-sample block`）。
> - **留待合入 `main` 后下一阶段推进（本次刻意不做）**：#190 男声句末 HNR drop 与生理低开商 creak（单脉冲 LF 声门下不宜硬揉，宜随下一阶段双质量声带推进）、P4 段落级跨句韵律规划、`docs/hill-climb/log.md` 后续实验从下一可用编号继续。
> - **2026-12-07 正交探针 + 18 组消融 + 20 票盲听最终路线结论（详见 [t12-source-timbre-handoff.md](t12-source-timbre-handoff.md)）**：
>   - Phase 1（60 句全新 LibriTTS-R +5 dB SSN/Babble 加噪压测 + 真人锚定双 CTC 连续裕度，盲听 10/10 严格单调验证）挖出句内 15–20 dB 响度悬崖；`t1_open0_mildfade`（去开元音供气 + 缓和句尾衰减）在独立 `rep30` 复现大胜（Babble+5 `71.4%→50.0%`，男声 `71.8%→37.9%` 逼近真人 `31.1%`，Subset-A UTMOS `3.787→3.840` / WER `3.99%→3.49%`）。
>   - 但 18 组消融同时证实物理硬墙仍在：女声 Babble+5 仍 `62.7%` vs 真人 `18.3%`、`500–1000 Hz` 仍比真人高 `+3.7~+4.2 dB`、`P/T/K` 仍低 8–10 dB；Phase 2 纯安静剖析 + 10 票盲听显示 **9/10 判「音色怪/假人腔」**、**8/10「元音僵硬/念字」**、**6/10「语调怪」**、**5/10「声源锯齿/电子」**（`H1−H2 std` 仅真人 35–42%、`IAIF NAQ` 偏压紧、`WavLM-SV` OOD 偏离真人流形 ~2σ、`WavLM L1–3` 60/60 全员最差；公开神经鉴伪器 `MelodyMachine/Deepfake-audio-detection-V2` 经去环境通道后对纯物理 FDTD 失效已淘汰）。
>   - **确立两步走战略**：收尾 `t1_open0_mildfade (+ wall1600)` 后，**第一步优先攻物理层「去假人腔 / 活声源」**（F1 带宽与 `500–1000 Hz` 共振、自激双质量声带/动态声门、`#107` 下颌–舌体联动），物理底座冻结后再攻 **第二步控制/韵律层「去念字僵硬」**。见 [t12-source-timbre-handoff.md](t12-source-timbre-handoff.md)。
> - **2026-12-08 仿生解剖与动力学探索记录（详见 [biomimetic-tier2-knowhow.md](biomimetic-tier2-knowhow.md)）**：Tier-1 正收益项（会厌谷、蝶窦、`>2.8 kHz` 被动 RC 粘热管壁损耗、气管壁辐射）已落地 `1375db9` + `5308471`；Tier-2（自激双质量声带 v0–v5、边音 `/l/` 盲腔、颊顺应性、次级支气管、舌骨耦合）因未过无明显退化门槛未合入，完整物理公式、踩坑与后续切入点已归档于 [biomimetic-tier2-knowhow.md](biomimetic-tier2-knowhow.md)。
> - **2026-12-09 三路并发物理音色验证与 `9d84f83` 落地（详见 [t12-source-timbre-handoff.md](t12-source-timbre-handoff.md) §五）**：定位出 `500–1000 Hz` 桶音根因是咽壁质量惯性上限 `1/(2ωm)`（`m=2.0` 在 700 Hz 已达上限 65%）；合入非辐射 650 Hz 咽壁黏膜阻尼器 `R=10000, Q=0.9`（`9d84f83`，仅 `set_spoken_english(true)` 生效、零额外 CPU），在 `79a5cb1` 上将未见 `rep30` 推至 Clean `4.62%` / SSN+5 `23.12%` / Babble+5 `33.53%`（男 `31.6%` / 女 `35.5%`）、HuBERT Babble ΔGOP `−0.035`、`500–1k` `−6.59/−4.10 dB`、`WavLM-SV top5_ood 0.1323`；同期证伪参数声门外挂 press/fillet/closing-sheen/creak（P2 六组全否）及 `TwoMassGlottis` v5.5（P1 仍卡在起收音瞬态男声 CPPS `−1.0 dB` / Clean `+1.3 pp` / UTMOS `−0.22`）。

本文件接续英语朗读（spoken English, text path）的自然度与清晰度研究。
先读 `AGENTS.md`、`docs/hill-climb/README.md`、`docs/hill-climb/ear-vs-phone.zh.md` 与
`docs/hill-climb/log.md`（从末尾实验 200 及删除 `compare tsp` 的记录看起）。

> 历史文档说明：`docs/hill-climb/exp200-accept.md` 与 `docs/hill-climb/t10-tsp-report.md`
> 都是历史档案，不再代表当前基线。

## 当前分支与基线状态

- **分支与 HEAD**：`t3/exp200-sibilants` @ `df64689`。引擎朗读基线 = Exp 239 (`ad582bd`) + **Exp 241 T3**（双元音尾 `# tʃ` 短闭塞）+ **Exp 241 T2**（Yes/No 韵尾响音 H% + 列举元音尾切口）。Exp 241 T1 已否决、未改引擎。
- **已合入本分支的内容**：
  1. 丢失的 `t10/integrated`（至实验 199）保留下来的英语朗读改动（`1360a3f`）。
  2. **实验 200（已并入默认气道，开关已清理）**：声门上湍流按 `1/k³` 缩放（女声 ×1.37、儿童 ×2.47），
     边音 `/l/` 不再驱动门牙与中线嘶声，门牙辐射频带平直化（`teethRadExp = 0.5`）。
  3. **已移除说话人裁判（`cc59565`）**：`chimera compare tsp` 等已删；MFA 对齐留在 `tools/phone-compare/`。
  4. **中文舌尖元音 `ɿ` 重标定（`0c6f971`）**。
  5. **实验 201–203（`1b68512`、`c20f1d0`、`87fc890`）**：非重读送气尾、女声 `/ʃ/` `s_min` 抛物线、柔和后龈 dome（strength 1.2）。
  6. **实验 206–208（`95a4d05`、`9cfeefd`）**：`/n d/→tʃ` 闭塞静音、清 `/t s/` 沟槽交接、同器官塞音连发保持闭塞
     （治 *green chair* / *sweet stone* / 女 *dark blue background*）。
  7. **实验 210–211（`e3185e6`）**：`/h ɦ/` 后所有非 offglide 元音提前摆位（清掉男女 *hears a loud* 与男 *Her…sings*）；
     柔化 `/w/` 后 `w-round` 叠加手势至 `strength 4 / ≤25 ms / ramp_out 20 ms`（修女 *walks* 与女 *well*，UTMOS +0.014）。
  8. **实验 213（`bdb51e9`）**：`/ɹ/` 前 25 ms 关边音并释放暗 `/ɫ/` 舌体（治男 *small river eats*）；
     `/s ʃ θ/` 后 `/f/` 提前 25 ms 闭合唇齿（治男 *fine punch*）。
  9. **实验 216 + 219（`4cf20df`、`94c5c68`）**：短语内 hiatus `ʔ` + 强式介词保留原元音且 `stress=0`、词间闪音仅限弱读元音 `ə ɐ ɪ ɚ`
     （Harvard 女 **0.00%**、男 **2.50%**）。
  10. **实验 218（`94c5c68`）**：`AirwayNetwork` 按逐段向唇侧下游最小截面门控运动壁面单极子 `-dV/dt`（`mode 2, residual 0.25, 0.15..0.60 k²`），
      闭塞后方 100% 绝热压缩 bit-identical，开口消 F1 闷响（**UTMOS +0.058 破 3.51**，清女 *river beats→eats*）。
  11. **实验 220（`a496aa4`，Grand-Clean 自然度组合）**：英语朗读专用音域 `175/88 Hz`（唱歌不变）+ `accent 0.22` + 核重音 `1.4×`
      + 90 ms 语调斜坡 + 310 ms 句末元音上限（治 *served* 345 ms）+ `overlap 1.25` + `rate 0.86` + 清零白噪 jitter/shimmer 底噪
      + `breathiness 0.08` + 45 Hz 浊音门控 + `seal_rate 4.0`（留一法全员正贡献，**UTMOS +0.157 飙至 3.668，38/40 胜，零 WER 退化！**）。
  12. **实验 222（`99e71b9`，齿间 `/θ ð/` 扁缝 Strouhal 高频）**：`human_airway.rs` 仅对齿间扁缝（`behind ∈ (-0.1, 1.55)`、`labiodental = 0`）启用流速自适应高频带宽（`0.30·v/d_h`，上限 9.5 kHz），`/θ/` 6–9 kHz **+6.9 dB**（质心 +772 Hz，直逼真人 104.3 dB），`/f s/` 0 dB 不动（人耳听感通过）。
  13. **实验 223（`6fb24dc`，上下文 `there` + 韵尾 `/ɹ/` 前 `/ɛ/` 高化 + 韵尾 `/ɹ/` 降喉 + `/ð θ/` 展平）**：方位/句末 `there` 保留重读 `/ð ˈɛ ɹ/`、存在句 `there` 去重读留 `/ɛ/`；朗读同词韵尾 `/ɹ/` 前 `/ɛ̠/` 高度三轴（`TbY/Jaw/LipAp`）向 `/e/` 混合 0.65，韵尾 `/ɹ/` 次要降喉 `Larynx = -0.8` + `Root = -0.9`，`/ð θ/` 加 `TtCurl = 0.0`（治 *over there* 卷舌穿透）。训练 WER **2.98 → 1.99%**（6/302），`there` 专项 20 句 **16→20/20**、UTMOS **3.480→3.512**（*Put it over there* 女 **2.773→3.056**）。
  14. **实验 224（`d669ef0`，词内 `ER+V` 补 `/ɹ/` + 重读 `/ɪɹ/` 核保护与高化 + 响音后清擦音外展延后）**：同词 `ɚ/ɝ + V` 插入元音前 `/ɹ/` 并拆分 `ɚ+ɹ` 核时长（治 *every / battery / memory / delivery / mystery / hurry / around* 丢 `-ry`），全部朗读 `/ɹ/` 降喉/舌根（`Larynx = -0.8, Root = -0.9`）+ 提前 `18 ms` 起动 + 元音前 `20 ms` 提前释放；重读韵尾 `/ɪɹ/` 设 `65 ms` 地板并向 `/i/` 混合高度 `0.65`（治 *clear / near / beer* 与 `kl` 吞 `/l/`）；浊响音后接清擦音 `/θ f s ʃ/` 外展延后至 `from = t0, ramp_in = 0.025`（治 *every third* `/i/` 与 *clear spring* `/ɹ/` 提前失声）。未见 160 句 **HuBERT PER 15.16→14.40%（真实 MFA 16.07→15.21%）**、**Meta PER 10.69→10.01%（真实 MFA 10.72→9.98%）**、全 200 句 **UTMOS 3.609→3.684（+0.075）**、留出 WER **8.33→7.67%**（治 *Kirkspring→clear spring*）；`every` 专项 44 音 HuBERT `-ry` **7→25/34**、Meta **13→31/34**、Whisper WER **11.11→6.11%**。
  15. **实验 225（`ee326de`，17 cm 声门下气管 + 皮肤辐射 0.40 + 闭相密封/模态开商 + 湍流恢复 + 短语肺压衰减）**：`human_airway.rs` 气管+主支气管长 `12.0→17.0·k`（Sg1 降至 550–620 Hz）、咽/口壁皮肤辐射 `0.25→0.40`；`human_voice.rs` 与 `render.rs` 对英语朗读 opt-in 密封闭相 `chink_scale = 0.0` + `open_quotient_offset = +0.08` + 恢复擦音湍流（`constriction × 2.0, teeth × 1.1`）+ 音域 `168/84.5 Hz`（唱歌不变）；`planner.rs` 英语朗读加入四阶短语肺压衰减（`+0.12 → −0.18`）。全 200 句 **UTMOS 3.684 → 3.791 (+0.107，男 3.791 / 女 3.791，191/200 胜 Exp 220/222)**，训练 **3.834** / 留出 **3.769** / 未见 TSP-B **3.784**，25/200 句破 **4.00**（最高 **4.240**），Whisper 训练 WER **3.97% → 2.65%**（Harvard 女 **0.00%**、Nonsense 男 **1.41%**）。
  16. **实验 226（`443d732`，英语朗读气动-韵律发声态动态 + 结构化边界/焦点语调轮廓，开关已清理）**：`human_voice.rs` 在 `set_spoken_english(true)` 内启用对称声门努力度（闭合陡度 `0.40` / 总开商 `−0.25`）与 Titze 被动声门下压→F0 耦合（`0.45 st/cmH₂O`，±2.4 cmH₂O 限幅，唱歌与默认声源 100% bit-identical）；`english.rs` / `planner.rs` 逗号与前导短语切分输出 `Intonation::Continuation`（保留重音并微扬 `+5.5%` + 下一短语起音重置）、`!` 输出 `Intonation::Exclamation`（音域 +3.5%、肺压 +0.06/+0.08）、`*word*` 显式焦点与焦点后去重读、轻动词降权 `0.58`、朗读轮廓 `onset 1.05 / medial 1.00 / nuclear 1.45` + `70 ms` F0 斜坡 + 句末响音 90 ms 柔和气声收尾（`0.025 cm²`）。全 200 句 **UTMOS 3.791 → 3.841 (+0.050，151/200 胜；男 3.825 / 女 3.857)**，训练破 **3.906** / 留出 **3.832** / 未见 TSP-B **3.822**，**40/200 句 ≥ 4.00**（最高 **4.273**）；未见 160 句 **HuBERT PER 15.07 → 14.50%（真实 MFA 16.27 → 15.66%）**、**Meta PER 10.56 → 10.39%（真实 MFA 10.81 → 10.33%）**；Whisper 留出 **9.00 → 8.33%**（训练 2.98%，nonsense 女 **7.04 → 0.00%**）；元音内 F0 音域 **+33%**（3.55 → 4.70 st）。
  17. **实验 227（`2de24aa`，`/f/` 唇齿提前 12 ms + 皮肤辐射 0.55 + 朗读器官过阻尼 `ζ=1.15` + 1.5× Flanagan 口唇辐射）**：`planner.rs` 朗读 `/f/` 内收提前 12 ms 将男 `/ɑfɑ/` 唇齿交接爆破从 `+5.9 → +2.1 dB`，解锁 `human_airway.rs` 皮肤辐射 `0.40 → 0.55`；`set_spoken_english(true)` 同步启用 `articulators.rs` 过阻尼 `ζ = 1.15` 与 `network.rs` `1.5×` 口唇辐射孔径（唱歌与默认声源 100% 不变，零额外 CPU）。80 句 **UTMOS 3.869 → 3.919 (+0.050)**，训练 **3.906 → 3.967（女声 4.002 首破 4.00 / 男声 3.932）**，留出 **3.832 → 3.871（女 3.928 / 男 3.815）**，**29/80 句 ≥ 4.00**（最高 **4.321**）；Whisper 训练守 **2.98%**（Harvard 男/女 **1.25%**、Nonsense 女 **0.00%**）、留出 **8.33% → 7.67%**（留出 Nonsense 男 **9.86%**）。
  18. **实验 228（`13ac936` + `cfbbee5`，未覆盖英语音素专项探针 + 7 类短板音素 `/ɔɪ tʃ f aɪ ʊ ɹ ʒ/` 物理与规划修复）**：
      - 先落地 50 句（100 wav 男女、与训练/留出 100% 互斥）专项诊断集 `tools/phone-compare/probes/en_gaps.tsv` 与一键三裁判脚本 `tools/phone-compare/probe_gaps.py`（修复 `compare.py` sidecar `OY`/闪音映射，`13ac936`）。
      - 随后五路并发修复并叠入 Exp 227（`cfbbee5`，唱歌及其他语言完全不变）：
        (1) 朗读 `/ɔɪ/` 改以标定圆唇中后 `[o]` 起音、`[i]` 收尾，45/55 时长 + 45% 过渡（留 ~20% 纯 `[o]`）；
        (2) 朗读 `/tʃ/` 元音前时长 `×0.86`、补 `affricate_closure_delay`（元音后 +15 ms、嘶擦/塞擦后 +25 ms）、元音前提前 16 ms 释沟、声门外展 `t0+0.10·dur .. t1−6/−10 ms`（`ramp_out 22 ms`）、词界 `/tʃ # ʃ/` 短声门气流顿挫 `tsh-sh-dip`；
        (3) 词尾 `/f/` 缩短 `human.rs` 唇齿前腔假底壁 `3.5·k → 2.0·k`（消 5.4 kHz 嘶音号角）、`human_airway.rs` 自支路 `fwd == src && labiodental > 0.5` 补偿 `self_comp ∈ [1.0, 3.2]`、响音后朗读 `/f/` 提前 17 ms / 速度 1.5 内收；
        (4) 朗读 `/w+aɪ/` 对齐男声 `a̠` `TbX = -0.50`、50/50 + 0.50 offglide 斜坡（保 `w-round`）；`/ʊ/` 抬男声 `TbY -0.30 → 0.00`、单元音 `0.8 → 0.68`（`!s.glide_from` 保 `/aʊ/`）、同词 `ʊ̟+ɫ` 协同（`TbY 6.4 / Root -0.35 / LipProt 0.3`）；
        (5) 韵尾 `/ɹ/` 与词尾 `/ʒ/`：修 Exp 224 `durations.rs` `65.0 → 0.065 s` 单位 bug、Klatt 韵尾时长穿透同词 `/ɹ/`、韵尾 `/ɹ/` 前 `/ɔ/` 65% 向 `/o/` 五轴抬圆、同词韵尾 `/ɹ/` 后缩圆唇（`TtX 5.18 / TtY 9.48 / LipProt 0.90`）、`/ʒ/` 缩缝 `TtY +0.055` + 外展 `0.075` + 词尾时长 `×1.40`。
      - **专项 8 组探针（vs Exp 227）**：`oy` HuB **92.5→0.0%** / Whi **19.8→2.4%**，`ch` HuB **35.0→5.0%** / Meta **35.0→0.0%**，`uh` HuB **11.4→2.3%** / Meta **43.2→27.3%**，`zh` HuB **34.2→18.4%**，`ay_w` HuB **19.2→0.0%** / Meta **15.4→0.0%** / Whi **21.6→5.9%**，`r_coda` HuB **79.0→62.9%** / Whi **19.4→12.0%**，`f_final` HuB **40.9→9.1%** / Meta **90.9→18.2%** / Whi **7.1→1.4%**，100 句探针 UTMOS **3.734→3.757 (+0.023, 62/100 胜)**。
  19. **实验 229（`2543048`，残余短板四路收口：`/w/` + 重读松 `/ɪ/` 与后龈 dome + `/ɹ/` 后塞/塞擦延迟 + `/ɑ æ p#ð dʒ θ/`）**：
      - 全限定朗读英语路径（唱歌、live、其他语言不变）：
        (1) `/w/` 收窄圆唇（`LipAp 0.28→0.04, LipProt 1.50, LipWidth 0.00`）、软腭微后下（`TbX 2.15, TbY 7.30`）并清零 `TtCurl`；
        (2) 重读单元音 `ɪ̠`（排除同词韵尾 `/ɹ/` 与弱读 `IH0`）Klatt 固有长 `135→105 ms`（保 `min 40 ms`），后龈 `postalv-dome` 在 `/i ɪ/` 前提前 20 ms 释放（`ramp_out 15 ms`），消去 *river/ship/sheep/hill* 的 `IH/IY→EY`；
        (3) `stop_closure_delay`（`8/12/12 ms`）与 `affricate_closure_delay`（`12 ms`）补上 `/ɹ/` 后闭塞延迟（防塞音吞 69 ms 韵尾 `/ɹ/`）；同时证实单分支无舌下旁支的静态韵尾 `/ɹ/` F3 地板约 ~1.84 kHz，且真人 TSP *boy* 在 Meta 里也常解作 `B AO R`；
        (4) 非句末清塞前 `/ɑ̘/` 上限 `155 ms`（治男女 *bright shop→sharp*，保句末 *chalk.*）、`stop_hold_end` 跳过 `/ð/`（治 *at the*）、`/p # ð/` 保持收窄齿擦并对齐释放（治男 *Help the*）、男声 `/æ̠/` `tbY +0.31→-0.04`、韵尾 `/dʒ/` 降 `LipProt 0.45` + 减半外展 `0.18` + 句末收紧 `EXHALE` 斜坡至 `15 ms`、`/θ/` 缩缝 `TtY +0.20`。
      - **专项 8 组探针（vs Exp 228）**：`r_coda` HuB **62.9→54.8% (−8.1 pp)** / Meta **27.4→24.2%** / Whi **12.0→9.3%**（首破 10%），`oy` HuB **0.0%** / Meta **72.5→65.0% (−7.5 pp)** / Whi **2.4→0.8%**，`zh` HuB **18.4→15.8%** / Meta **10.5→5.3%**，`y_glide` 精确 `0/0/0`，100 句探针 UTMOS **3.757→3.762**。
  20. **实验 230（`c7d64fe`，英语朗读韵律表现力组合：分级肺压 + Yes/No `L* H-H%` + 非重读 F0 谷值释放 + 语篇去重读与长句 3% 阶降）**：
      - 全限定朗读英语路径（唱歌、live、其他语言 100% bit-identical）：
        (1) `stress-breath` 与语调轮廓共享核重音（`*focus*` +0.20 / 核重音 +0.155 / 普通实词 +0.10 / 轻词与重复词 +0.04 / 焦点后与 `pitch_role=4` 0.0 / 感叹正向再 +0.04）；
        (2) Yes/No 疑问句改走 `L* H-H%`（核重音下沉 `0.90×f0×decl`，跨核后所有音节平滑升至 `1.38×f0`）；
        (3) 朗读衰减 `0.10→0.11`，重读元音后接非 offglide 弱读元音时 F0 手势在 `t1` 释放，让 70 ms 斜坡落入弱读谷值；
        (4) 句内重复实词降权（`pitch_role=3/4`），非疑问句末尾泛指副词（`today/tomorrow/now/here/...`，不含 `there`）让出核重音（`pitch_role=4`；疑问句保留时间焦点），3+ 普通前置主重音施加 `3%` 阶降。
      - **表现（vs Exp 229）**：80 句 UTMOS **3.955 → 3.960**（训练 **4.004 → 4.016**，女 **4.033** / **男首次破 4.00 达 4.000**；**38/80 ≥ 4.00 [48%]**），留出 WER 守 **3.33%**（`held-nonsense-female 0.00%`）；14 句语气探针（28 wav）UTMOS **3.849 → 3.865 (+0.016，女 +0.029)**、WER **0.00%**、F0 跨度 **6.37 → 7.25 st (+0.88 st)**、Yes/No 尾升 **+2.98 → +4.38 st (+1.40 st)**；`bench os=2` **38.3%**。
  21. **实验 231 T5（`d13d2c5`，孤立残余短板收口：`every` 核时长与 `/ɹ/` 早释 + `pale` `/eɪɫ/` + `pitcher` 后龈 dome + `paints` `/nts/`）**：
      - 全限定朗读英语路径（唱歌、live、其他语言不变）：
        (1) 词内元音前弱读 `ɚ + ɹ + V`（*every/memory/battery/delivery/mystery/around*）抬高核地板 `40 → 75 ms`、限幅起音 `/ɹ/` `≤ 58 ms`、提前 32 ms 释放 `/ɹ/` 并对后接元音去卷舌/减圆唇（`TtCurl = 0.0, LipProt × 0.3`），避免耳朵/HuBERT 塌缩成 *ever*；
        (2) 暗 `/ɫ/` 前朗读 `/eɪ/` 改 55/45 + `/ɪ/` 收尾 + 45% 过渡（治 *pale → peel*）；
        (3) 高前元音 `/i ɪ/` 后 `/tʃ/` 将 `postalv-dome` 推迟至擦音段起动，并给同词 `/tʃ/` 前重读 `/ɪ/` 加 `+18 ms`（治 *pitcher → picture*）；
        (4) `/n t s/` 同器官交接提前量由 `30 → 12 ms`（治 *paints → pinches*）。
      - **表现（vs Exp 230）**：留出 WER **3.33% → 2.67%**（8/300，历史新低；**男女留出 Nonsense 双双 0.00% [0/142 词]**），训练 **3.31% → 2.98%**，Subset-A 全 80 句 **3.32% → 2.82%**（17/602，历史新低），未见 TSP-B 80 句 **6.72% → 6.56%**；Subset-A HuBERT **9.81 → 9.71%**、Meta **6.07 → 5.97%**（首破 6.0%）；UTMOS 全 80 句持平 **3.960**（训练 **4.018**，女 **4.036** / 男 **4.000**）。
  22. **实验 232（`8cf9a51`，极小平均感知机 POS 标注器 `89.6 KB gz` + 多音字消歧 + 表外动词断句 + 复合名词左重音 + 授权短语动词粒子）**：
      - 纯 Rust 零依赖 16 标签平均感知机（`pos_tagger.rs` + `pos_model.bin`，UD English-EWT 训练，dev `94.74%` / test `95.23%`，`7.4 µs/句`），仅运行于 `to_phrases` 渲染前阶段（唱歌、引读 `word()`、其他语言完全不变）。
      - 覆盖 ~25 组常见英语多音字（*read/live/lead/wind/record/close/bass/...*，18 句 NLP 探针多音字 **12/12 音素全对，WER 1.61% → 0.00%**）；补齐表外 `*-ed` 动词主谓断句与关系从句跳过（长句 UTMOS **3.792 → 3.868 [+0.077]**）；复合名词 `NOUN+NOUN` 左重音（`comp 4.112 → 4.118`）；授权动词粒子（排除 `out` 保护 *"Watch out!"*，`phrasal 3.737 → 3.787 [+0.050]`）。NLP 探针 UTMOS **3.8215 → 3.8410**、WER **1.67% → 1.11%**；14 句语气探针 **3.8653 / 0.00% WER** 不变；Subset-A 80 句（`3.960 / 2.82% WER / 2.67% held WER`）绝对零回归。
  23. **实验 233（`30a0b96`，英语朗读四柱白盒韵律栈：宏观降势 + 微观 F0 动态 + 重音计时节奏 + 句末渐弱收尾，人耳盲听/对比通过）**：
      - 配套落地快速白盒韵律标尺 `tools/prosody-compare/prosody_score.py`（以 23 位真实 TSP 说话人与 300 句 MFA 对齐为参照），四路并发优化后叠合调参（全部限定朗读英语路径，唱歌、live、其他语言与单词引读完全不变）：
        (1) **宏观 F0（`english.rs`、`planner.rs`）**：非逗号内部停顿（主谓/介词/连词）改用 `Intonation::Flat` 维持整句单一降势线；陈述句倾斜拉陡至 `24%`，起音 `×1.58` + 逐重音 `18%` 阶降 + 核重音封顶 `×0.80`（消除 Q4 假弹跳）并加深句末落调；
        (2) **微观 F0（`planner.rs`）**：动态重音升降弧（`SPOKEN_ACCENT_PEAK = 1.072`）、清/浊阻塞音后元音起音微扰（`+7.5% / −4.5%`）、加深重音间弱读谷值；
        (3) **重音计时节奏（`durations.rs`、`planner.rs`）**：多词连读压缩弱读与虚词元音、收紧句末清韵尾元音时长（`EN_FORTIS_PHRASE = 1.12`，上限 `180 ms`）、短音素器官斜坡按时长缩放（地板 `12 ms`）；
        (4) **句末渐弱与发声态（`planner.rs`、`human_voice.rs`）**：放宽句末肺压衰减与响音尾轻度声门外展/柔化收尾。
      - **四柱白盒韵律总差**：**1.175 → 0.589 (−50%)** — MacroF0 **1.308 → 0.102**（同句 F0 相关 `r 0.24/0.31 → 0.47/0.55`、斜率 `−5.70/−5.34` 贴合真人 `−5.87/−5.24 st`、消除 Q4 反弹），MicroF0 **0.979 → 0.223**（`p5–p95 9.29/9.25 st`、`|dF0/dt| 15.80/19.30 st/s`），Rhythm **1.559 → 1.343**（`nPVI-V 54.0 → 59.75` vs 真人 `62.25`），EndVQ **0.855 → 0.690**（`Int Q1–Q4` 衰减 `6.50/5.39 dB` vs 真人 `6.03/6.44 dB`）。
      - **守门与试听**：14 句语气探针 **3.800 / 0.00% WER (0/184)**，18 句 NLP 探针 **3.781 / 0.56% WER (2/360，长句 `4/88 → 0/88`)**，Subset-A 80 句 **3.884 / 4.15% WER**（训练 `3.97%` / 留出 `4.33%`）；`out/hill/exp233-prosody/listen.html` 人耳对比明显更接近真人。
  24. **实验 234（`36b0711`，收口 Exp 231 T3 + 精筛 T2：`/d#h/` 释放对齐外展 + 女声词尾 `/f/` 与 `/ʒ/` + 句末清塞前双元音上限 + 词首清塞后重读前 `/ə/` 保护；附 T1 舌下腔 NO-GO 归档）**：
      - 全限定朗读英语路径（唱歌、live、其他语言不变）：
        (1) 浊塞音 `/b d g/` 后 `/h/` 声门外展改为释爆对齐（`gt0 = t0 + 0.030, strength = 3.0`），治 *and hung → and tongue*、*and hailed → and tailed*；
        (2) 仅女声词尾 `/f/` 唇隙内收放宽 `0.02 → 0.010 cm`；词中 `/ʒ/` 外展 `0.075 → 0.090`，句末 `/ʒ/` 保持 `0.06` 并将 `EXHALE` 对齐音段边界（`0.018 s`）；
        (3) 句末清塞/塞擦前双元音上限 `140 ms` pre-rate（治 *coat/lake*，不碰词中韵尾）；词首清塞 + 同词重读前 `/ə/` 设 `80 ms` 地板（治男女 *birch canoe → birch glue*，不拉长词后弱读 *chicken/gentle/purple* 与虚词 *to*）。
      - **表现（vs Exp 233 `30a0b96`）**：全 160 句 UTMOS 持平 **`3.837`**（Subset-A **`3.884 → 3.887 [+0.002]`**），Whisper **`5.94% → 5.53%`**（72→67/1212，训练 **`3.97% → 3.31%`**、Subset-A **`4.15% → 3.99%`**、未见 TSP-B **`7.70% → 7.05%`**），Meta **`8.04% → 7.96%`**；`en_gaps` `zh` Meta 减半 **`15.8% → 7.9%`**、`ay_w` HuB/Meta 双清零 **`0.0%/0.0%`**。
      - **已证伪/不重开（Exp 231 T1 & T2 消融）**：舌下腔旁支（92 组 Helmholtz + 18 组 1/4 波管）拉低 `/ɹ/` F3 时必然同步压垮 F2（≥−235 Hz），`r_coda` HuB 反升至 66–71%（NO-GO）；全弱读 80 ms 地板 + `long_gap` F0 谷值覆盖（掉 −0.0255 UTMOS）、`wide` +100 ms（掉 −0.202 UTMOS），以及在 Exp 233 上多余的 `alveolar-lips`（反伤 *sweet stone → sweet tone*）均已剔除。
  25. **实验 235（`cf68e14`，英语朗读激进表现力叠合栈：闭相气声 sheen + 男声 1–4 kHz 存在感 + 肺压/F0 解耦 + 内部短停顿压缩 + 语篇韵律，84 卡盲听通过）**：
      - 全限定朗读英语路径（唱歌、live、其他语言与单词引读完全不变）：
        (1) **发声态与男声存在感（`network.rs`、`human_airway.rs`、`human_voice.rs`）**：男声朗读保持 `open_quotient_offset = 0`、加 `MALE_SHARP_ADD = +0.15` 并冻结降压变暗斜率（`MALE_DOWN_SLOPE = 0.0`）；引入闭相 `1.5–4.5 kHz` 湍流 sheen（受声门闭合、浊音门控与 `45–90 ms` 句首斜坡控制）+ 句末后 1/5 粗糙度斜坡（`PHRASE_ROUGH = 0.15`）+ 输出增益回退（`0.62 / 0.60` 防顶 0.75 限幅器）；
        (2) **肺压与 F0 解耦 + 后期阶降与动态重音对齐（`planner.rs`）**：清零 `PRIMARY_BREATH`、加入开元音肺压差 `OPEN_BREATH_SPAN = 0.48` 与韵尾微托 `CODA_BREATH = 0.07`、塑形陡降陈述肺压曲线（`STEEP = [0.06, 0.48, 0.82, 1.0]`，守住 Q3 词中塞擦爆破 >35 dB）；抬陡起音 `STMT_ONSET = 1.72` 与后期阶降 `STMT_STEP_LATE = 0.34`、`22 ms` 乐谱 F0 滑音及动态 `L+H*` 峰值对齐；
        (3) **内部停顿与语篇韵律（`english.rs`、`durations.rs`、`planner.rs`）**：非逗号内部停顿按词尾分配（辅音结尾的轻切口留 40 ms 起音，元音结尾或重主语另加 140 ms）。`Plan pause >50ms` 由 `80% → 30%`，接近真人 `27.3%`。保持柔和元音斜坡与紧密塞音闭塞，细化对比焦点/焦点后去重读与 wh- 问句/列举/选择问语调。
      - **表现（vs Exp 234 `850ae95`）**：四柱白盒韵律总差 **0.574 → 0.437 (−24%；较 Exp 232 `1.175` 降 −62.8%)** — MacroF0 `0.092 → 0.151`（同句相关 `r 0.48/0.54 → 0.53/0.55`、男 RMSE **`2.97 → 2.79`** 精确追平 TSP）、MicroF0 **`0.200 → 0.147`**（男 `|d2F0/dt2|` `905 → 1036` vs TSP `1026`）、Rhythm **`1.368 → 1.011`**（`Dur 2.83/2.82 → 2.72/2.71 s`、`MaxPause 99/123 → 85/104 ms`）、EndVQ **`0.636 → 0.439`**（`HNR mean` 男 `11.72 → 9.83` / 女 `16.14 → 13.36`、女 `HNR drop` `0.67 → 1.80 dB`）；Subset-A Whisper **`3.99% → 3.82%`（23/602；训练 `1.32%` [4/302] 创历史新低！）**，14 句语气探针 **`0.00%` (0/184)**，18 句 NLP `1.11%` (4/360)；`bench os=2` **`38.5%` (`1.03 ms`，零开销增加)**。
      - **已证伪/不重开（Exp 235 消融）**：合并短分句成单短语（训练 WER 飙至 `6.29%`）、丛塞地板 `<40 ms` 或拉快 `READING_RATE 0.90–0.93` + 加速器官（Subset-A WER 飙至 `6.3–16%`）、重音动态 `tension`（倒挂男声句末 HNR drop 至 `−1.6..−2.0 dB`）、削减被动 `pressure→F0` 耦合 `0.45→0.22`（拉平降势且几乎不动 `r(F0,Int)`）、Yes/No 升调提前进短核并去重读 `tomorrow`（`ynq` UTMOS `3.64→3.40`）、用 `oral_min` 门控 sheen（压死闭元音/句末 sheen 并多出 +3 WER）。
  26. **实验 238（`4bbcfa9`）**。英语自动零停顿切口两边均为普通 `/t/` 时，第二个 `/t/` 的起音准备可提前最多 40 ms，与前一闭塞重叠。两个辅音各自保留原时长。7 句 TSP、男女声共 14 条配对录音的闭塞时长误差均缩小。详见[实验 238](log.md#238-preparing-the-second-t-during-the-first-closure)。
  27. **实验 239（引擎 `ad582bd`）**。保留元音前弱读 *the*、显式重读虚词的强式发音、句内对比重音、封闭选择问句的句末降调，以及段落实际起音时间修正。五项叠加后，416 条渲染的 15 个专项分组均通过预设的 Whisper 和 UTMOS 门槛。*the* 专项 51→38/731 个错词；50 个受影响句界的声学间隔误差从 23.70 降至 2.48 ms。详见[实验 239](log.md#239-weak-articles-marked-focus-closed-choices-and-paragraph-timing)。
- **当前基线成绩**（Exp 239，正式报告 `out/hill/exp239/final/prosody_report.json`）
  - **白盒韵律**。总差 **0.435**（MacroF0 `0.151` / MicroF0 `0.151` / Rhythm `0.998` / EndVQ `0.438`），四项均与 Exp 238 持平。计划停顿超过 50 ms 的比例仍为 30%。
  - **Whisper medium.en，beam 5**。Subset-A **3.82%**（23/602），训练 **1.32%**（4/302），留出 **6.33%**（19/300）。语气探针 0/184，NLP 4/360。新增通用句 24 句双声线从 6/450 增至 7/450。
  - **UTMOS22**。Subset-A **3.834**（训练 3.863 / 留出 3.805），语气探针 3.739，NLP 3.654，新增通用句 3.665→3.697。
  - **速度**。将浏览器和测试进程固定到其他 CPU 后，四对交替运行的单核 `os=2` 负载中位数为 Exp 238 **38.25%**、Exp 239 **38.15%**。
  - **唱歌与其他路径**。CSD 英语 `a` 组 50 首合成音频和逐音符报告与 Exp 238 逐字节一致，训练 / 留出评分 0.560 / 0.720。另有 24 条唱歌、live、非英语与直接 IPA 渲染一致。
  - **本轮收口依据**。两种节奏压缩均未在两组 TSP 文本稳定获益。193 对真人闭塞的八个分组均未达到调整阻尼的 +5 ms 门槛。按呼气分组的句尾声源单独有效，叠加对比重音后开发组从 9/94 增至 11/94，保留于实验分支。正式留出 WER 距 3% 目标仍有差距。
  - **已证伪/已结案（Exp 225 同期并行子代理消融）**：纯真人 F0 曲线在 Exp 222 上限仅 `+0.00~+0.025`；`WALL_TRACHEA` 软硬度/质量/阻尼/缩放均在 `±0.006` 内；Ishizaka 颈壁 `−0.008`；动态 `SourceKey::Press/Chink/Fry`（含 `#190` OQ 0.14）均降分或伤 WER；Two-Mass v3 原型（`exp/twomass-v3`）追至 `3.667`（21/40 胜 Exp 222 参数、女声反超），但 WER 仍 `6.3–11.3%`。

## Exp 235 后最新诊断与下一波优化方向（Exp 236+，按投入产出排序）

Exp 233 + Exp 235 已把四柱白盒韵律总差从 Exp 232 的 **`1.175` 压到 `0.437`（−62.8%）**、人耳听感明显接近真人，且 Train WER 创下 **`1.32%`（4/302）** 历史新低。对照 `out/hill/exp235/final_verify2/prosody_report.json` 与逐句 Whisper 拆解，当前剩余短板高度集中，推荐按以下优先级推进 Exp 236+：

### P0 英语词界与塞擦音

- **自动切口的双 /t/**。Exp 236 在 *sheet | to* 测到男女声连续低能量段均为 249 ms，真人为 121 / 57 ms。Exp 237 在另外 7 句 TSP 文本、12 位说话人上复核。共享闭塞使 14 条录音的时长全部更接近真人，但男声释爆损失 3.25 dB，8 个新句的 Whisper 错词从 2/110 增至 5/110。当前实现淘汰。同长度的纯波形剪辑保住了新句 2/110 和配对 TSP 5/122 的基线错词数。Exp 238 采用独立保留第二个 /t/ 起音准备的方案，已并入本分支。
- **词界位置**。Exp 235 的 *slid on* 和 *a narrow* 都在同一短语，音素计划间隔均为 0 ms。实际切口在 *canoe | slid*（200 ms）和 *traveler | discovered*（170 ms）。实验按规划器标出的切口选例，留出集 WER 用于候选冻结后的汇报。
- **词首 /tʃ/ 的局部供气**。Exp 237 在中段重读元音前加强释爆供气，首批新句错词 21/200 → 19/200，收益集中在一个词。换 12 个目标词后两版均为 17/176，另 11 句 TSP 配对文本均为 11/166。当前参数淘汰。三路证据见[实验 237](log.md#237-three-independent-english-reading-experiments)。
- **Exp 240 T3 已否决（不要重开）**：*slid on* / `V # tʃ` 的音素计划与 Exp 234 相同；回归来自 Exp 235 的陡降肺压、开元音 breath 与闭相 sheen 的**响度/声源**交互（男声 *slid* `/ɪ/` 掉 6 dB，功能词 *on* 反而成响音节；`/ɑ/` 的 F2 在两版引擎里本就是滑音）。32 句前瞻套件基线 **44/384**；截断弱读开元音 breath + 鼻腔 sheen 门控 + 塞擦 jet、减轻 jet + 取消跨词 `/n/` 软腭提前、以及跨词高前元音把后龈 dome 提前到闭塞，均未降低错词（50 / 49 / 44）。详见[实验 240 T3](log.md#240-track-3--affricate-binding-and-d--ɑ-no-engine-change)。
- **Exp 241 T3**：局部响度（弱读开元音 breath ×0.55，再给闭音节 strength-2 的 +0.11 肺压）把男声 *slid* `/ɪ/` 从 −23.9 拉回 −21.4 dB，但前瞻转写不动（*slid down* 仍在；Exp 234 本来就是 *slid down*）。已回退。跨词双元音尾 `# tʃ` 的短闭塞（约 28 ms，擦音从闭塞处接上，叶尖在边界上托住）留下：前瞻 **49/366 → 47/366**，只动了 *pay cheap*（男声 *paid* → *pay*）。*pitcher* 与 *fresh/left/rich/each* 字节不变。白盒总差仍 0.435，Subset-A 23/602 → 22/602。详见[实验 241 T3](log.md#241-track-3--a-short-seal-on-diphthong-offglide--tʃ-kept-local-d--open-vowel-loudness-reverted)。
- **仍可做的 P0**：不要再拧全局 breath/sheen、`/tʃ/` 释爆肺压，也不要再为 *slid on* 做弱读开元音的局部响度。`d # ɑ` 听成 *down* 不是这一档响度能翻的（F2 在两版引擎里本就是滑音）。`aɪ/eɪ # tʃ` 里除 *pay cheap* 外（*shy chairs*、*high chin*、*chalk*）这刀也没翻。`fed/glad/read/kid on` 与 `grey/fresh cheese` 等仍干净，不要为它们改全局。深水区里，若局部绑定/切口真有听感或前瞻收益，**个位数错词抖动可记入报告、不单独否决**；系统性塞擦塌缩或新句簇整片翻车仍否。

### 深水区裁判（Exp 241 后）

训练 Whisper 已在 **~1.3%**，白盒总差 **0.435**。再往下主要是 MacroF0 端点、Rhythm 稳态墙、EndVQ / 标记句型 UTMOS。**无伤大雅的 WER 可忽略**：

| 仍硬否 | 可记可不否 |
|---|---|
| 系统性辅音/爆破塌穿（WER 飙数个点，或新句簇整片错） | 训练 / Subset-A 个位数错词抖动（约 ±几词、≤~1 pp） |
| 唱歌护栏破、其他语言 / live 回归 | 已脏句换错法、或与目标无关的偶发 Whisper 噪声 |
| 同句相关 / TSP List 13 明显变差（P1-A） | 白盒或标记句 UTMOS 有复制收益时的附带小伤 |

冻结仍要有独立新句 + 同文本对照；报告里照常写 WER，但**不要再为 ±几词否掉有复制的白盒/自然度刀**。Exp 240 T2 仍关闭：那刀伤的是 EndVQ 与 List 13 相关，不只是 WER。

### P1（白盒最大残余红利 #1）：平滑 Q3→Q4 音高悬崖 + 补齐弱项特殊句型自然度（MacroF0 `0.151 → <0.08`）
- **实测五分位 F0 弧（相对中位 st）**：
  - Synth M: `+3.69, +1.09, +0.56, −0.87, −1.38` vs TSP 11M: `+3.32, +0.90, −0.53, −1.01, −1.66`
  - Synth F: `+3.61, +1.24, +0.76, −0.79, −1.38` vs TSP 12F: `+2.70, +1.45, +0.25, −0.29, −1.62`
- **根因与切口**：当前 Q3 仍偏高（男差 `+1.09 st`、女差 `+0.51 st`），导致 Q3→Q4 出现过陡悬崖（`Q4–Q3 = −1.44/−1.56` vs 真人 `−0.48/−0.55`）。评分器只惩罚高于 `−0.4 st` 的反弹。Exp 235 的 MacroF0 回退来自整句斜率和首尾落差。Exp 237 把陈述句降势前移，Q3、Q4 一起下降，MacroF0 `0.151 → 0.216`，训练错词 `4/302 → 6/302`。后续分别记录五分位落差、整句斜率和同句真人相关系数。
- **Exp 240 T2 已否决（不要重开）**：侧支 `9de8d21` 按 open phase 缩放连读 `STMT_ONSET/DECL/FALL` 把 MacroF0 压到 **0.086**，但 TOTAL 只到 `0.425`、训练 Whisper **4→8/302**、Subset-A **23→28/602**、EndVQ 变差（女声 HNR drop `1.82→0.31`），TSP list 13 同句相关还下降。抹平 `0.18/0.34` 阶降 **移不动** Q3→Q4 悬崖（*canoe* 尾进 *on the* 弱读谷），只会伤相关。详见[实验 240 T2](log.md#240-track-2--sex-scaled-statement-onset-and-declination-not-kept)。
- **Exp 241 T1 已否决（不要重开）**：把句中（declination `0.36–0.55`）核前重音或 Flat 连读末重音乘向 `UNSTRESSED_TROUGH`（`0.86` / `0.78`），弱读谷本身不动。训练 MacroF0 `0.151 → 0.124 / 0.120`，Q3 `+0.58/+0.77 → +0.40/+0.55` 或 `+0.34/+0.48`，Q4 没有再降，但 **不到 `<0.10`**。反弹项在 `−0.4 st` 以下已经是 0，剩下的是女声斜率（只动了 `0.11–0.14 st`）和首尾落差。TSP List 13 同句相关下降（男 `0.487 → 0.479 / 0.474`，女 `0.468 → 0.455 / 0.447`），RMSE 变差。把重音落点直接落到谷底会把 Q4 一起拖下去，只在计划曲线上试过，没有渲染。详见[实验 241 T1](log.md#241-track-1--post-nuclear-unstressed-trough-reverted)。
- **P1-A 不再做弱读谷深度**：MacroF0 的剩余项是端点（女声斜率、Q1–Q4 落差），不是谷。不要重开性别 `STMT_*`、`p(2−p)`、`STMT_STEP_LATE`，也不要再把句中重音乘向谷。
- **特殊句型 UTMOS 洼地**：目前普通陈述句与 wh- 问句已接近 `4.0`（`svo 3.99`、`whq 3.98`、`comp 4.07`），但标记语调句明显偏低——`there` (`3.26`)、`list` (`3.40`)、`ynq` (`3.49`)、`contrast` (`3.50`)、`given` (`3.54`)。Exp 239 已收口对比焦点、封闭选择问与弱读 *the*；`list` 女声在 Exp 239 后升至约 `3.46`，仍低于陈述句。
- **Exp 240 T1 已否决（不要重开）**：托举 Yes/No 肺压并跳过句末 taper、按“F0 高于基线”门控句末粗糙度/sheen、以及给 `<128 ms` 核元音抬 `+2 st`，均未泛化（已知 ynq **−0.059**、新句 ynq **−0.042**；`there1` 峰值升高但新句 **−0.012**）。`list1` 不是“单词列举”通病（6 句新单词列举均值 ~3.70），而是**元音结尾的 Flat 主语切口**（*tree |*，236 ms `/i/` + 200 ms 间隙）+ 句末项落在降调粗糙窗里的特例。详见[实验 240 T1](log.md#240-rising-terminal-decay-and-a-short-final-nucleus-reverted-track-1)。
- **Exp 241 T2 已收口**：Yes/No 的 H% 延长到 L* 之后的韵尾响音（`table` `/əɫ/`），不把升调塞进短核。元音尾 Flat 主语在并列列举前的停顿从 140 ms 收到 100 ms（间隙 200→160 ms）；`canoe | slid` 与无列举的同一切口仍是 140 ms。locative *there* 的降势延长、breath 地板和 1.02×f0 落点均伤新句，未保留。详见[实验 241](log.md#241-post-nuclear-sonorant-h-and-a-list-only-vowel-cut-track-2)。

### P2（白盒最大残余红利 #2，占剩余总差 58%）：打破“语速–可懂度墙”（Rhythm `1.011 → <0.65`）
- **实测差距**：`Dur 2.72/2.71 s` vs TSP `2.14/2.28 s`（仍慢 20–27%）；重读元音中位 `163.8 ms` vs 真人 `110 ms`；弱读元音 `69.2 ms` vs `50 ms`；`Vowel p90/p10 2.86` vs `4.25`；`Mod 5.5–10 Hz 0.06/0.07` vs `0.17/0.16`；`<45 ms` 音素 `0.37%` vs `16.72%`。
- **全局加速仍硬否（Exp 233 & 235）**：整句 `READING_RATE`（`0.90–0.93`）或统一调快器官 `ω` 会把闭塞/爆破压穿（WER 飙到 `6.3–16%`）——那是伤大雅，不是个位数抖动。深水区允许的是**局部**稳态缩短 / 协同 / 阻尼解耦：白盒 Rhythm 有复制收益时，附带 ±几词 Whisper 可留下。
- **物理破局方向**：
  1. **句中重读单元音的稳态与过渡**。上面的 `164 ms` 是整个重读元音的计划时长。实验 236 用同一对齐器测了 7 个可配对词位、男女声共 14 例，合成和真人的元音平均长 `159 / 124 ms`，其中共振峰移动缓慢的中段为 `95 / 23 ms`。局部缩短最多 20 ms 后，新句听写持平，标准节奏差 `1.011 → 1.026`。另一独立候选在 `/k g/` 前提前抬舌，保持计划时长，4 例的稳态段 `141 → 135 ms`（真人 `15 ms`）。这两个候选均未进入默认引擎。详见 [实验 236](log.md#236-where-long-spoken-vowels-spend-their-time-exploratory)。深水区可再推一档局部稳态刀，以 Rhythm / 人耳为主，WER 作报告项。
  2. **跨辅音 V-to-V 协同提前摆位（Anticipatory Coarticulation）**：允许下一元音的舌体/圆唇手势在当前非唇/非舌体主导辅音（如 `/p b m f v t d s z/`）期间提前起动，减少元音边界过渡耗时；
  3. **辅音与元音阻尼解耦**：当前 `set_spoken_english` 全局过阻尼 `ζ = 1.15` 虽平滑了元音但拖慢了舌尖/唇闭合弹起；可试验仅对元音/舌体保持过阻尼，而舌尖/双唇塞擦保持临界阻尼 `ζ ≈ 1.0`，让短音素不再被斜坡墙吞掉。

### P3（发声态与真实人声质感上限）：进一步解耦 `r(F0, Int)` + 生理句末微嘎裂 / 声道底层补全（EndVQ `0.439 → <0.25`）
- **实测差距**：`r(F0, Int)` 仍偏高（`0.69/0.60` vs 真人 `0.45/0.37`）；男声句末 `HNR drop` 在 `STEEP[2] = 0.82` 后回落到 `−0.14 dB`（真人 `+1.10 dB`），女声 `+1.80 dB`（真人 `+2.84 dB`）。
- **切口**：
  1. **恢复男声句末 `HNR drop` 并拉开句末发声态**：单独增强句末后 15% 响音尾的粗糙度/非周期性与气声 sheen（如把 `phrase_tail` 窗口从 `0.72..0.90` 细化为双段：声学渐弱 + 末 120 ms 轻微低开商次谐波/周期倍增 creak，注意避开旧 `fry` 拉高开商到 `0.28` 的坑，参考 [#190](https://github.com/jamesondh/chimera-vocal-synth/issues/190) 的生理开商 `0.10–0.18`）；
  2. **更深层声道与声源物理（中长期天花板）**：
     - **下颌–舌体联动（[#107](https://github.com/jamesondh/chimera-vocal-synth/issues/107)）**：补齐舌体随下颌转角联动并重标音素表，改善大开口重读元音的真实动态共振峰过渡；
     - **锁频双质量自激声带重评（`p1/w2-twomass`）**：在现行韵律与气道基线上重测双质量声带，检验自然起音/收音、阻塞音自动清化与压力相关嘎裂；深水区以 EndVQ / UTMOS / 人耳为主，无伤大雅的 WER 抖动不单独否决，系统性清浊/爆破塌穿仍否。

### P4（跨句与语篇级表现力 + 分支合入收尾）
- **多句/段落级韵律**：基于已有 `pos_tagger.rs`，扩展跨句主题起音重置（paragraph declination）、标点分级停顿（`, ; : — .`）、插入语/括号音域压低与节奏微变，让长段朗读摆脱“每句重新起头”的机械感；可探索暴露轻量风格预设（如中性朗读 / 自然对话 / 讲述强调）。
- **分支合入 `main` 前工程债**：收口 5 个历史遗留非 golden 失败单测（`geometry_continuity`、`lung_port`、`nasal_spans`、`syllables`、`voiced_fricatives`），跑两遍 `CHIMERA_BLESS=1 cargo test --workspace --no-fail-fast` 更新 golden，并补齐 `chimera compare csd`、浏览器 `bun tools/e2e.ts` 与插件 `bun tools/plugin-e2e.ts` 验证。

## 已定与已收尾，不要重开

1. **短语切分（已定）**
   `crates/chimera/src/phonetics/english.rs` 的 `to_phrases` / `phrase_cuts`：重主语（≥3 词
   或带 of）、介词短语、and/but（左 3 右 2）、when/if/because/who/that 从句（0.22 s）与
   3 词下限。按语法保留，不再重跑切分方案。
2. **语调线（已收尾，实验 193–197）**
   - **已合并（193）**：多词 wh- 问句（含缩略 `what's/who's/where's` 与前置介词 `at what time`）
     走 `Intonation::Statement` 降调；yes/no 问句与单词回声问句保持 `Intonation::Question` 升调。
   - **已否决（194/195/197）**：`downstep`（0.95/0.90）、从句延续升调（1.15×）与核重音改位，不再重开。
3. **单音素静态目标微调（收益已近顶，实验 195–198）**
   前元音前清 `/l/` 舌体、`/f/` 唇隙、`/ʌ/` 前移、`/ʊ/` 缩短（195–196）与 `/ə/` 后移
   0.3 cm（198）均已落地。`/ɪ i ɛ æ/` 的静态舌位/时长在 172–187 已证实是零和局，不要再打转。
4. **呼吸组肺压与重读响度（已收尾，实验 199）**
   - **已合并（199）**：`crates/chimera/src/phonetics/planner.rs` 在朗读路径对主重读元音施加
     `STRESS_BREATH = +0.12`（次重读 `+0.06`），夹在 `[breath_a, breath_end]` 内。
   - **已否决，不要重跑**：全局升压（7.6/8.0）、纯句内肺压倾斜（`breathDecline 0.20/0.30`）、
     降非重读元音肺压（`unstressBreath -0.10/-0.14`）、重读首辅音同抬（`stressCons 0.12/0.20`）。
5. **齿擦体尺缩放与去边音嘶声（已收尾，实验 200）**
   - **已合并（200）**：`HumanAirway::new` 的 `1/k³`、`update_noise` 的 `lateral` 衰减与
     `teethRadExp = 0.5` 已是默认气道；`CHIMERA_SPEECH_STYLE` 再传 `noiseScaleK`、`noLatTeeth`、
     `noLatConstr`、`teethRadExp` 会直接报错，避免二次乘算。
   - **已否决，不要重跑**：`teethRadExp 0.8/1.0`（男声词尾 `/t/` 嘶声，`green chair` 变 `shirt`）、
     `noiseScaleK 4`、只缩放 `teethScaleK` 不缩 constriction、`gridSmin`、`teethBranchFix`、`lipProt -0.35`。
6. **实验 201–208 已定/已否决项**
   - 已定（201–203、206–208）：见顶部状态块。
   - **已否决（204），不要重跑**：把 `/θ/` 标定缝隙面积从 `0.15` 缩到 `0.11 / 0.095 / 0.085 cm²`
     不能提高摩擦（流量同降，中段仍 −53~−59 dBFS，≤0.095 还会让 `thrown` 触发嘶声）；
     全帧套用 `s_min` 抛物线（伤 `chicken` 与 `/t/`）；`POSTALV_DOME_TBY = 7.45`（女声在 section 22 夹腭，
     `sibilant_place` 牙齿增益掉到 ×0.077）。
   - **已否决（205），不要重跑**：短语首 `/h/` 收窄到 0.14 cm²——修了男 *hears*，但伤女 *Her*、HH GOP 弱尾变负。
   - **已否决（208 旁路）**：加长非重读送气尾治男 *canoe*（两声都变 *glue*）；16/12 ms 爆破不变。
7. **`/w/` 识别器偏差（见 `ear-vs-phone.zh.md`）**
   识别器容易把听感正常的圆唇 `/w/` 判成 `/l/` 或删掉，不要为了刷识别器去硬改 `/w/`。

8. **实验 209（OW / 女声 AO / creak 联合）已定决策**
   - **保 WER 路径**：英语 `oʊ` 用后圆唇 `u` + 主核 60%，女声 `/ɔ/` 用 bback 抬高圆唇；**不要**与句末 creak 叠用（creak 单独可抬 UTMOS，但联合会把 medium.en 训练 WER 从 ~9.9 拉回 ~11.3）。
   - **暂不并入默认**：在已含 206–207 的 `95a4d05` 上再叠 OW+AO+#203 时 WER 9.27→9.60（NO CLEAR CHANGE），先停在 worktree / 记录里；细节与矩阵见 `log.md` §209 与 `out/hill/exp208/`。
   - **已排除，不要重跑**：#39 压低闭塞期 F0；PMVC 静态 `sinusVol`/`openPhase`/`closureSharp`/`rootShift`；用 mHuBERT-147 L8 当 ladder 裁判（它不单调）。

## 历史方向归档（Exp 208 时期记录，多数已在 Exp 210–235 解决，仅供溯源）

### 1. 男声 *birch canoe*→*glue*（送气/软腭爆破听成 `/g/`）
- 实验 201 已把非重读送气尾收到能发声的 schwa；实验 208 再加长尾段会把女声也推回 *glue*。
- HuBERT 在 208 候选上已是 `B ER CH K AH N UW`，GOP 健康——缺口更像 `medium.en` 把偏长气音软腭听成 `/g/`，
  不是缺 `/k/`。下一步应换物理切口（爆破频谱重心、软腭闭塞噪声、或与 *birch* 的协同），不要再拧 VOT 长度。

### 2. `/h/`、`/θ/` 与残余吞音（Whisper 训练 7.95% 的主力）
- **实测现象**（`out/hill/exp206-208-stack/wer-medium/`）：
  - `/h/`：*hears→fears*、*Her* 丢（205 收窄声门已否决）。
  - `/θ/` 仍弱；*fine punch→hand punch*；*wet bird*；*black chain* 偶发；*One tall cloud…*。
  - *green chair* / *sweet stone* / 女 *dark blue background* 已清。
- **切入点**：针对具体坏句做波形/频谱与计划手势单点诊断（`chimera render` / `chimera track`），
  区分词首、词尾与清浊协同，不要一刀切拉全局爆破或摩擦增益。

### 3. 自然度天花板（UTMOS ~3.42 → 真人 4.21）与已停放的 OW/AO
- **OW/AO**：实验 209 已定位并做了 WER 路径候选（暂不并入；见 log §209）。不要在未重测当前
  `9cfeefd` 基线前把 creak 与 OW/AO 一起叠。
- **中长期**：差距更在声源（1–4 kHz、真实声带、句末 creak、韵律微动态）。历史上有
  `t13/physics-zeyue` 三质量声带原型可对照。

### 4. 分支收尾工程债（合入 `main` 前必处理，与声学实验解耦）
- Exp 238 的未修改对照在两遍 bless 后仍有 12 个失败项。其中 7 项分布在 `geometry_continuity`、`lung_port`、`nasal_spans`、`sound_marks_acoustic`、`syllables`（2 项）和 `voiced_fricatives`，另 5 项来自 `golden_creatures` 和 `golden_phonetics_text`。WASM 测试另有 1 个既有的 IPA 弱元音与韵尾断言失败。
- 分支开发期间在独立 worktree 重生成 golden 后与对照逐一比对，再恢复 git 版本。合入 PR 前统一提交 fixture。
- 新做声学实验时，至少确保 `consonant_artifacts` 持续通过，不新增单测回归。

## 上游 Issues / PRs 调研：尚未尝试的方向（2026-12-04）

对照上游 `jamesondh/chimera-vocal-synth` 的 72 条 issues 与相关 open PRs，以下机制、修复与工具思路在当前分支上**尚未验证或尚未合入**，可供后续 session 直接选题（按投入产出比与对当前短板的贴合度排序）：

### A. 直接命中当前短板的低成本几何与控制切口
1. **按体型前移女声 `/ʃ ʒ/` 缩窄点 +0.6 cm（[PR #192](https://github.com/jamesondh/chimera-vocal-synth/pull/192)）**
   - 当前分支 `crates/chimera/src/phonetics/inventory.rs:193-194` 仍是三体型共用 `TtX = 5.7`，正好撞上方向 1 怀疑的女声 `s_min` 落入 `behind ≈ 3.03` 衰减区问题。
   - PR #192 仅对女声 preset 把 `/ʃ ʒ/` 前移 0.6 cm（`TtX 5.7 → 6.3` 并按 `body.blend` 权重平滑混合、重标 `TtY`），实测女声 `/ʃ/` 质心 `3.10 → 3.67 kHz`、`/ɑʃɑ/` 电平 `+3.1 dB`，`/tʃ dʒ/` 释放同步受益，且男声 bit-identical。与实验 200 的声源级修正互补，尚未测叠加效果。
2. **软腭下垂穿模舌体，封死高后元音+鼻音口腔（[#203](https://github.com/jamesondh/chimera-vocal-synth/issues/203)）**
   - 当前 `crates/chimera/src/anatomy/human.rs:750-751` 的 `v_ang` 未检查舌体碰撞。当软腭下放到 planner 常用的 `0.3–0.45 cm²` 时，高后元音（`/u o ʊ ɯ ɤ/`）口腔最窄截面被压到 `0.004–0.014 cm²`（儿童体型直接封零），直接影响 *moon*、*soon*、*stone* 等词及方向 3 的 `OW / AO`。
   - issue 提供约 33 行二分限角补丁（保留 0.3 cm 间隙，纯口腔音 bit-identical），尚未在英语朗读上实测。
3. **单音素局部 `breath` / 高 `strength` / 鼻化延迟（[#135](https://github.com/jamesondh/chimera-vocal-synth/issues/135)）**
   - 分支差异提醒：本分支合入 t10 后 `/s z/` 的 `TtX` 停在 `6.4`（实验 116），而上游采纳 [#135](https://github.com/jamesondh/chimera-vocal-synth/issues/135) 并盲听 5:0 通过的是 `6.6`。
   - 外部用户不改引擎、仅改 plan 的有效手法（我们在方向 2 的吞音诊断中尚未系统试过）：
     - 对弱擦音（如 `/ʒ v/`）单独施加局部 `breath`（`1.1–2.5`），不动全局肺压；
     - 大幅提高易被协同吞噬辅音的手势刚度 `strength`（如 `/v/` 用 `36`、`/w/` 用 `10`），对抗前后元音拉扯；
     - 鼻化元音延迟到元音过 30% 后再降软腭，防止提前漏入前序塞音出现假 `/m/`。
4. **同部位连续辅音的释放与声门时序（[#140](https://github.com/jamesondh/chimera-vocal-synth/issues/140)）**
   - 原 issue 针对 `[tɾ] [dɾ]` 同部位闭塞合并吞音，其 planner 思路（同部位连续闭塞间插入短释放或提前调整声门开合）同样值得用于排查英语 `green chair` (`/n tʃ/`)、`fed chopped` (`/d tʃ/`)、`fast window` 等相邻齿龈/塞擦集群。

### B. 突破自然度天花板（UTMOS 3.42 → 4.21）与底层诊断
5. **用 Copy-Synthesis 反演做“显微镜”，并核查未动过的底层声道参数（[#174](https://github.com/jamesondh/chimera-vocal-synth/issues/174) / [PMVC-TTS](https://github.com/takuma104/physical-modeling-voice-codec)）**
   - 该项目未修改 CHIMERA 物理引擎，仅通过 `21 通道 × 100 Hz` 连续控制轨驱动即把英文 WER 压到 ~3%，证明当前引擎的物理上限远高于现有规则 planner 的 11.92%。
   - **可直接借用的诊断法**：针对最顽固的 3–5 句训练坏句（*green chair*、*black chain*、*fed chopped corn*、*The juice of lemons*、*The thin road*），对着 TSP 真人录音做局部搜索反演最优控制轨，直观分离“物理气道做不到”与“planner 手势/时序没给对”。
   - **其拟合出但我们尚未探索的底层参数**（`voices/v1.json`）：`sinusVolume`（男 14 / 女 24）、`airway.sealRate = 5.0`、女声高开商/幅值（`openQuotient ≈ 0.853`、`amplitudeScale = 1.4`、`closureSharpness = 0.18`）、男声 `root` 前移 `+0.35`，以及四维连续体型参数化。
6. **下颌–舌体联动缺失（[#107](https://github.com/jamesondh/chimera-vocal-synth/issues/107)）**
   - 当前 `crates/chimera/src/anatomy/human.rs:827` 的舌体中心 `b` 不随下颌转角 `phi` 转动（开大下颌 +0.6 cm 时 `/i/` F1 仅 `337 → 336 Hz`，随髁突转动可达 `449 Hz`）。改动需加一个命名联动比例系数、重标元音与辅音表并验证软腭/硬腭闭塞，属于高影响底层几何修复。
7. **按音段调制声源质量与自激声带路线（[#190](https://github.com/jamesondh/chimera-vocal-synth/issues/190)、[PR #207](https://github.com/jamesondh/chimera-vocal-synth/pull/207)）**
   - **近期最小切片**：[PR #207](https://github.com/jamesondh/chimera-vocal-synth/pull/207) 引入逐音段 `press` 通道动态压紧声带；同理可在英语中试验**句末嘎裂声（phrase-final creak）**，并修正当前 fry 偏高的开商（[#190](https://github.com/jamesondh/chimera-vocal-synth/issues/190) 指出当前拉向 `0.28`，高速摄影实测为 `0.10–0.18`）。
   - **中长期路线**：参数声门叠加受驱声门上阀 → 左右非对称双质量自激声带（Steinecke & Herzel 1995，可与历史 `t13/physics-zeyue` 三质量原型对照评估），让起音/收音、阻塞音自然清化与自然微抖动从物理涌现。
8. **口咽收缩（真实 Twang）与音高联动声道（[#177](https://github.com/jamesondh/chimera-vocal-synth/issues/177)、[#56](https://github.com/jamesondh/chimera-vocal-synth/issues/56)）**
   - 当前 `/a/` 的 F1 上限被卡在男 762 Hz / 女 863 Hz，且元音姿态无 F0 输入；影响高音唱歌护栏与高音重读音节。

### C. 其他待核查问题与新裁判参考
9. **后部辅音独立障碍噪声源（[#167](https://github.com/jamesondh/chimera-vocal-synth/issues/167)）**：软腭/小舌窗口（门牙后 `5.5–9.5 cm`）不仅决定 `/x χ/`，也会联动软腭塞音（`/k g/`）约 3 dB，可与 *work / fork* 词尾 `/k/` 弱化一起排查。
10. **闭塞期跨声门压差导致的 F0 掉音幅度（[#39](https://github.com/jamesondh/chimera-vocal-synth/issues/39)）**：尚未定量核对闭唇/闭塞时 F0 跌落是否超出真人。
11. **替代裁判与客观标尺（[#71](https://github.com/jamesondh/chimera-vocal-synth/issues/71)、[#174](https://github.com/jamesondh/chimera-vocal-synth/issues/174)、[#108](https://github.com/jamesondh/chimera-vocal-synth/issues/108)）**：
    - [#71](https://github.com/jamesondh/chimera-vocal-synth/issues/71)：极简静态 A/B 盲听 + 人类听写页（Bradley–Terry / Elo），直接测人耳可懂度；
    - [#174](https://github.com/jamesondh/chimera-vocal-synth/issues/174)：采用 **mHuBERT-147 layer 8 距离** + **NISQA** 作为声学感知标尺；
    - [#108](https://github.com/jamesondh/chimera-vocal-synth/issues/108)：探索了 ~375 KB 词尾元音时长小模型（需注意仓库的派生数据/版权政策）。

### 推荐的下一波切入顺序（供新 session 直接认领）
> 注：[PR #192](https://github.com/jamesondh/chimera-vocal-synth/pull/192)（实验 212，留出女声 5.33→8.67% 退化）与提高声门气音低通（实验 210 旁路，UTMOS −0.05）均已在本分支结案否决；[#203](https://github.com/jamesondh/chimera-vocal-synth/issues/203) 实测修掉了 `geometry_continuity` 但对英语 WER 持平（见 `log.md` §209）。

## 探针 1（Copy-Synthesis 物理反演显微镜）核心发现（2026-12-04）

在 `out/hill/probe1/` 对齐全部 20 句 Harvard 训练集真人 TSP 录音（`MA01_01..10`、`FA01_01..10`，48 kHz + MFA 音素对齐），构建独立 Rust 解耦消融与 23 通道 100 Hz 滑动窗口反演器，将 **UTMOS 3.46 → 4.26 (+0.80)** 与物理引擎上限彻底拆开：

1. **声源“过纯（电子锯齿味）” + 男声 1–4 kHz 塌陷 = 元音自然度物理天花板（最大短板）**
   - 23 通道 100 Hz 物理反演（`stage2 --clean`，锁 F0/fry）在**辅音上降损 35–55%**（`/p/` `5.28→2.14`、`/ð/` `3.25→1.20`、`/k/` `2.75→1.57`），证明气道本身对辅音仍有大量 planner 余量；但 **15 个最差残余音素里 13 个是重读元音 + `/l/`**（`AH1/AE1/IH1/EH1/IY1/UW1` 仅降 `0.04–0.25`，几乎纹丝不动；`/l/` 仍卡在 `2.19`，缺真实侧音旁支反共振零点）。
   - 自基频（self-pitch）元音中点声源取证（5 男 + 5 女 Harvard，RMS 对齐）揭示直接病因：
     - **全频段 HNR 比真人高 +7.4 ~ +11.8 dB（严重过纯/缺乏气声非周期性）**：`HNR_low (60–1500 Hz)` 男 **+25.0 vs 真人 +16.3 dB**、女 **+34.8 vs +24.0 dB**；`HNR_mid (1.5–4.5 kHz)` 男 **+22.0 vs +14.6 dB**、女 **+25.6 vs +13.8 dB**。
     - **男声 `H1 − A3` 倾斜陡了 +8.6 dB**（`+21.5 vs +12.8 dB`），造成 `60–120 Hz` **+5.9 dB 过闷**，而 `1–2 kHz` **−6.6 dB**、`2–4 kHz` **−3.7 dB** 塌陷。
     - **`glottal_shape` 的 `tension > 0.60` 硬拐点**：跨过 `0.60` 后 2–4 kHz 暴冲 **+11.7 dB**，把 6/10 男声直接顶死在 `0.75` 输出限幅器上（男声 UTMOS 反跌）；未跨拐点的女声（`0.52`）则平滑受益。
2. **“45 ms 斜坡墙”——现行 planner 靠放慢语速掩盖短音素吞噬**
   - 真人 MFA 510 个音素中有 **68 个（13.3%）仅 30–40 ms**（元音中位 70 ms），而 CHIMERA Klatt `@0.88` **0 个音素 <45 ms**（元音中位 130 ms，慢 20–27%）。
   - 因 `planner.rs` 写死约 **50 ms 中位斜坡/提前量**（元音起音下限 40 ms、边音收拢 45 ms、浊擦音 60 ms、塞音闭塞延迟 30 ms），喂入真人时长（`1A`）后 80 个 `<45 ms` 音段里有 **63 个出现 `ramp ≥ duration`**，UTMOS 暴跌 `3.461 → 3.161 (−0.300)`、WER 暴涨 `3.75% → 23.75%`；即使等比拉慢到 CHIMERA 语速（`1F`），真人强弱对比下仍有 34 个 `<45 ms` 音素被吞（UTMOS 仍跌 `−0.177`）。
3. **真人 F0 语调是零物理改动的立竿见影杠杆（女声 +0.153 UTMOS）**
   - 保持 Klatt `@0.88` 时长不动、仅替换为按音素对齐的真人 F0（`1E0 → 1E`），女声 UTMOS **3.454 → 3.607 (+0.153)**、整体 **3.465 → 3.555 (+0.090)**，叠温和声源提亮（`1H`）女声达 **3.624 (+0.170)**；且自然 F0 微动顺带把女声过纯的 `HNR_mid` 从 `16.9` 降到 `11.3 dB`。注意 §214 已否决简单阶梯微 F0 规则，真正起效的是**更低更宽的真实连续语调包络与音域**（女声中位 F0 220 → ~180 Hz、男声 121 → ~96 Hz 及宽幅平滑短语弧）。
4. **清擦音 `/f θ/` 的双重气动缺陷**
   - 声门在清擦音期张开至 `0.33 cm²`，其 `1.7 kHz` 气声源全速泄漏进 `/f/`（`1–2 kHz` 底噪高达 `−65.5 dB`，降声门噪后直降 **−5.3 dB**、`4–8 kHz` 对比度 `+9.0 → +14.3 dB` 并立即治好男 *fine→hand*）。
   - `/θ/` 在 23 通道反演下仍难补齐高频平坦嘶雾，印证 `network.rs` 圆管水力直径 + 固定 `2600 Hz` 低通不适用于唇齿/齿间扁缝擦音。

### 夜间全套并行验证结果与保留原型（实验 220–221，2026-12-05）
- **已合入默认（Exp 220 `a496aa4` + Exp 222 `99e71b9`）**：Grand-Clean 自然度组合 + 齿间 `/θ ð/` 扁缝高频将 UTMOS 推至 **3.671（+0.160 vs exp218）**，训练 WER 守住 **2.98%**，试听见 `out/hill/exp220-grand-clean/listen/` 与 `out/hill/exp222-dental-slit/listen/`。
- **保留在独立分支供试听/后续演化的 2 个原型**：
  1. `p1/w6-superstack`（*Grand-Peak*，`out/hill/p1-wave7/listen/`）：叠加 `vowelSpeed 0.75 + accent 0.18 + breathiness 0.05`，UTMOS **3.679（39/40 胜）**，代价训练 4.64% / 留出 9.00%。
  2. `p1/w2-twomass`（*锁频 Steinecke–Herzel 双质量自激声带*，`out/hill/exp222-twomass-large/`）：零分配、16–192 kHz 全稳、第 3 周期内 <1% 锁频、闭塞自动清化、`CHIMERA_TWO_MASS=1`；正扩大至 200 句在 Exp 220 基线上与参数声门全面对比。
- **已系统证伪、不要重开（详见 `log.md` §221）**：C¹ LF 回返相 $T_a$、锁相白噪气声、侧音 `/l/` 旁支、规则 Fujisaki 弧线、放慢环甲肌滑音、45 ms 斜坡截断、加大声道壁阻尼 / √f 边界层架 / 舌下腔、2× 重音计时节奏、继续压低 `-dV/dt` 残余、`wall_rad`、收窄喉上管（朗读已在 0.80 MRI 区间内）、0.14 外展压 `/v ð/`、1/f 微颤 / AR(1) shimmer / 响音尾 creak、弱读央化。

## 裁判、工具与工作流提醒

- **英语朗读保留标准**。用预设的声学预测、同文本真人对照、独立新句和回归指标决定是否保留。先冻结候选，再汇报留出集。**深水区（见上）**：白盒柱、标记句 UTMOS、人耳与同句相关是主裁判；Whisper 仍必跑、必写入报告，但个位数/无系统性抖动不单独否决。

  1. **Whisper（优先用 `medium.en` CUDA，`beam=5`，80 句仅 ~12 秒；深水区为报告项，硬否见上表）**：
     `~/.cache/chimera-asr/.venv/bin/python tools/asr/speech_wer.py <outdir> --model medium.en --against out/hill/exp222-dental-slit/wer-medium/wer.json`
     （不传 `--model` 时默认兼容旧的 `small.en` greedy CPU；`--against` 会检查模型/beam 一致性）。
  2. **双音素识别器与 GOP**：`tools/phone-compare/compare.py`。
     注意本机没有 `~/.cache/chimera-phone/`：HuBERT 走 `~/.cache/chimera-asr/.venv/bin/python`；
     Meta wav2vec2 可走系统 `python3` + CUDA（RTX 5090）读本地 HF 缓存；
     `compare.py gate` 使用 `tools/phone-compare/alignment.tsv.gz` 与 `~/datasets/tsp/48k`。
  3. **未覆盖英语音素专项三裁判探针（50 句 / 100 wav，与 `sentences.tsv` 100% 互斥）**：
     `python3 tools/phone-compare/probe_gaps.py <outdir> [--group oy,ch,...] [--against <prev/report.json>]`
     自动渲染 `tools/phone-compare/probes/en_gaps.tsv` 并并发跑 HuBERT + Meta wav2vec2 + Whisper `medium.en`（Exp 229 后仅剩 `r_coda` HuBERT 54.8% 受限于单分支气道无舌下旁支，`oy` Meta 65.0% 含真人亦触发的 `B AO R` 偏移）。
  4. **白盒韵律标尺（23 位 TSP 真人 4 柱对照，单次 ~15 秒）**：
     `python3 tools/prosody-compare/prosody_score.py --bin target/release/chimera --outdir <outdir> [--with-guards] [--against <prev/prosody_report.json>]`
     直接测宏观 F0 降势与相关、微观 F0 动态、重音计时节奏（含 `nPVI-V`）与句末响度/HNR 衰减，补齐 UTMOS22 对真实语调与句末渐弱的盲区。
  5. **UTMOS22 strong（自然度参考，非唯一裁判）**：`~/.cache/chimera-utmos/score.py`（CUDA，统一 −23 dBFS）。
     注意它尚未用历史盲听集校准，用来观察整体自然度方向，不单独当保留线。
  6. **唱歌护栏**：`chimera compare csd`（Exp 238 使用经 ZIP CRC 验证的英语 `a` 组 50 对录音与标注，数据取用见 `tools/fetch-csd.sh`）。
  7. **复核**。保留基线与候选的音频、测量窗口和逐句结果，按句子和声音分别检查能否复现收益。
- **开关与构建**：
  - 独立假设从同一提交分配到独立 worktree，各用自己的 Cargo target，并发测量。分别通过护栏后再验证组合。优先用 `CHIMERA_SPEECH_STYLE`（现支持 `PLAN_STYLE` 与 `VOICE_STYLE`）
    或临时开关做对照，复核预设指标与回归护栏后再考虑并入默认并清开关。
  - 改 Rust 后执行 `cargo build --release -p chimera-cli`（需要 `$HOME/.cargo/bin` 在 `PATH` 中），
    确认二进制新于源码后再测；对照前快照基线二进制或基线输出。
- **日志与公共仓库纪律**：
  - `docs/hill-climb/log.md` 最新实验编号为 **241**（T1 否决 / T2·T3 已合入；下一编号 **242**）。
  - 写 commit 与文档不留本机绝对路径或主机名，推前检查 `git grep -nIE 'ts\.net|beelink|/home/|/tmp/claude'`。
- **子代理默认模型**：并发探索、独立 worktree 声学实验或并行排查代码/方案时，**默认使用 `grok-4.7-high-fast` 子代理**（除非任务明确指定其他模型）。
