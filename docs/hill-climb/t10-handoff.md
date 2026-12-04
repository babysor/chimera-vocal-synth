# 开题交接：英语朗读新一波实验（2026-12-04）

本文件接续英语朗读（spoken English, text path）的自然度与清晰度研究。
先读 `AGENTS.md`、`docs/hill-climb/README.md`、`docs/hill-climb/ear-vs-phone.zh.md` 与
`docs/hill-climb/log.md`（从末尾实验 200 及删除 `compare tsp` 的记录看起）。

> 历史文档说明：`docs/hill-climb/exp200-accept.md` 与 `docs/hill-climb/t10-tsp-report.md`
> 都是历史档案，不再代表当前基线。

## 当前分支与基线状态

- **分支与 HEAD**：`t3/exp200-sibilants`，基线 commit `bdb51e9`（已叠入实验 201–203 + 206–208 + 210–211 + 213）。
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
- **当前基线成绩**（`out/hill/exp213-r4/`）：
  - **Whisper `medium.en` (`beam=5`, CUDA)**：训练 **3.64%**（11/302，相对 `e3185e6` 的 4.64% 再降 **−1.00 pp**），
    留出 **7.33%**。Harvard 男 **2.50%**、女 **2.50%**；Nonsense 女 **2.82%**、男 **7.04%**。
  - **剩余 11 个训练错词**：男 *birch canoe→glue*（1）、女 *slid on→slides onto*（2）、男 *of a→of the*（1）、
    男女 *wet→red*（2）、女 *eats→beats*（1，已定位 hiatus 声门塞音）、男 *One tall…warm bell→Runtol…worm bill*（4）。
  - **`OW`/`AO`（实验 209，未并入默认）**：真短板已定位；WER 路径（OW60+女声 AO bback、无 creak）在
    `95a4d05` 上叠测 9.27→9.60，暂留 worktree；细节见 `log.md` §209。
  - **UTMOS22**（40 句训练集，−23 dBFS）：`e3185e6` **3.446** → `bdb51e9` **3.443**；真人 TSP 参考 **4.21 ± 0.17**。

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

## 值得新一波实验探索的方向（按当前实测短板排序）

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
- 当前 `consonant_artifacts`（3/3）和 `chimera-cli` 测试（31/31）全过，但 `crates/chimera`
  有 5 个非 golden 单测在当前分支失败（`0c6f971` 已记录）：
  `geometry_continuity`、`lung_port`、`nasal_spans`、`syllables`、`voiced_fricatives`。
- 本分支的 golden fixture 也尚未 re-bless（分支开发期按规则暂缓，合入 PR 前统一处理）。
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
1. **冲自然度（UTMOS 3.446 → 4.21，当前最大蓝海）**：① 英语朗读韵律轮廓（替换三阶梯帽子：自然下倾、核后连续降调、非末短语延续边界调）+ ~1 st 音段微 F0（固有元音音高、清辅音后抬升、浊闭塞 ~1 st 跌落）；② 开相声门阻尼（扩平均 F1 带宽至 ~80–110 Hz）或动态重读/弱读 `press`（[PR #207](https://github.com/jamesondh/chimera-vocal-synth/pull/207) 思路）；③ 按 [#190](https://github.com/jamesondh/chimera-vocal-synth/issues/190) 把 fry 开商从 `0.28` 改到 `0.12–0.16` 后单独在 `e3185e6` 上重测句末 creak。
2. **补齐音素级诊断显微镜**：给 `render text` 补 F0/能量轨迹导出，联结 `render texts --phones` 与 `tools/phone-compare/alignment.tsv.gz`（1374 句真人 TSP 对齐）出逐音素时长比 / F0 / 频带报表（不当硬门禁），定位与真人的主要差距。
3. **残余 14 个训练错词（WER 4.64% → ~2–3%）**：[#167](https://github.com/jamesondh/chimera-vocal-synth/issues/167) 后部障碍噪声源 + `/tʃ/→/k/` 唇圆度隔离（*birch canoe→glue*）；`sides_close_lead` 补 `/ɹ/`（*small river→lever*）；`/s f/` 与 `/v/` 衔接（*fine punch*、*eats→beats*、*of a*）；以及查清 *One tall…warm bell* 与 *wet→red* 的非 `w-round` 根因。

## 裁判、工具与工作流提醒

- **裁判现状**：`compare tsp` 已删，`docs/hill-climb/README.md` 标明 batch 3 暂无新的硬性保留裁判。
  在指定新裁判前，用多路客观信号交叉验证，**耳朵做最终裁决**：
  1. **Whisper（优先用 `medium.en` CUDA，`beam=5`，80 句仅 ~12 秒）**：
     `~/.cache/chimera-asr/.venv/bin/python tools/asr/speech_wer.py <outdir> --model medium.en --against out/hill/exp213-r4/wer-medium/wer.json`
     （不传 `--model` 时默认兼容旧的 `small.en` greedy CPU；`--against` 会检查模型/beam 一致性）。
  2. **双音素识别器与 GOP**：`tools/phone-compare/compare.py`。
     注意本机没有 `~/.cache/chimera-phone/`：HuBERT 走 `~/.cache/chimera-asr/.venv/bin/python`；
     Meta wav2vec2 可走系统 `python3` + CUDA（RTX 5090）读本地 HF 缓存；
     `compare.py gate` 使用 `tools/phone-compare/alignment.tsv.gz` 与 `~/datasets/tsp/48k`。
  3. **UTMOS22 strong（自然度参考，非唯一裁判）**：`~/.cache/chimera-utmos/score.py`（CUDA，统一 −23 dBFS）。
     注意它尚未用历史盲听集校准，用来观察整体自然度方向，不单独当保留线。
  4. **唱歌护栏**：`chimera compare csd`（本机 `~/datasets/` 下暂无 CSD，需先运行 `tools/fetch-csd.sh`）。
  5. **听感对比**：每个有希望的改动必出 A/B 对比 wav 到 `out/hill/<exp>/listen/` 供人耳试听。
- **开关与构建**：
  - 一次一假设、一个物理原因；优先用 `CHIMERA_SPEECH_STYLE`（现支持 `PLAN_STYLE` 与 `VOICE_STYLE`）
    或临时开关做对照，确认收益与听感后再并入默认并清开关。
  - 改 Rust 后执行 `cargo build --release -p chimera-cli`（需要 `$HOME/.cargo/bin` 在 `PATH` 中），
    确认二进制新于源码后再测；对照前快照基线二进制或基线输出。
- **日志与公共仓库纪律**：
  - `docs/hill-climb/log.md` 最新实验编号为 **215**，新实验从 **216** 起（写前仍 `grep '^### '` 确认）。
  - 写 commit 与文档不留本机绝对路径或主机名，推前检查 `git grep -nIE 'ts\.net|beelink|/home/|/tmp/claude'`。
- **探索协助**：有明确物理假设或想并行排查代码/方案时，可调用 `grok-4.7-high-fast` 子代理做探索。
