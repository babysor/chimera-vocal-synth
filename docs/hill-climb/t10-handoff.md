# 开题交接：英语朗读新一波实验（2026-12-04）

本文件接续英语朗读（spoken English, text path）的自然度与清晰度研究。
先读 `AGENTS.md`、`docs/hill-climb/README.md`、`docs/hill-climb/ear-vs-phone.zh.md` 与
`docs/hill-climb/log.md`（从末尾实验 200 及删除 `compare tsp` 的记录看起）。

> 历史文档说明：`docs/hill-climb/exp200-accept.md` 与 `docs/hill-climb/t10-tsp-report.md`
> 都是历史档案，不再代表当前基线。

## 当前分支与基线状态

- **分支与 HEAD**：`t3/exp200-sibilants`，基线 commit `0c6f971`。
- **已合入本分支的内容**：
  1. 丢失的 `t10/integrated`（至实验 199）保留下来的英语朗读改动（`1360a3f`）。
  2. **实验 200（已并入默认气道，开关已清理）**：声门上湍流按 `1/k³` 缩放（女声 ×1.37、儿童 ×2.47），
     边音 `/l/` 不再驱动门牙与中线嘶声，门牙辐射频带平直化（`teethRadExp = 0.5`）（`fd84697`、`25c8925`、`f39d4ad`）。
  3. **已移除说话人裁判（`cc59565`）**：`chimera compare tsp`、`tools/tsp/`、`docs/speech-comparison.md`
     已删除。TSP 的 MFA 对齐与下载脚本移至 `tools/phone-compare/alignment.tsv.gz` 和
     `tools/phone-compare/fetch-tsp.sh`，供 `compare.py gate` 与真人 `gop` 继续使用。
  4. **中文舌尖元音 `ɿ` 重标定（`0c6f971`）**：修复 `1360a3f` 先标元音后标 `/s/` 导致的错位，
     英语目标未变。
- **当前基线成绩**（合并后英语朗读路径，40 条训练句 = 20 句 × 男女声；文件在 `out/hill/exp200/` 与 `out/hill/utmos/`）：
  - **Whisper `small.en` greedy**（`tools/asr/speech_wer.py`）：训练总词错率 **11.92%**
    （Harvard 男 8.75%、女 11.25%；nonsense 男 9.86%、女 18.31%）；留出集 **14.0%**（只报不选）。
  - **双音素识别器**（40 条训练句，新版 `to_arpa` + `compare.py gop`）：
    - Meta wav2vec2 (`facebook/wav2vec2-lv-60-espeak-cv-ft`)：PER **0.099**（espeak 参考，3 句含 `UNK`）。
    - HuBERT int8 (`hubert-phoneme-en-int8`)：PER **0.164**。
    - 重点音素 GOP（`out/hill/exp200/phone/gop-{meta,hubert}-now.json`）：
      - 明显短板：**`CH` (`/tʃ/`, n=12)** Meta 中位 **−0.10**（58% < 0）/ HuBERT **+1.43**（33% < 0）；
        **`JH` (`/dʒ/`, n=6)** Meta +2.53（p10 −0.77）/ HuBERT +2.20（p10 −6.43，33% < 0）；
        **`OW` (n=18)** Meta +2.57（33% < 0）/ HuBERT +1.51（39% < 0）；
        **`AO` (n=22)** Meta −0.02（50% < 0）/ HuBERT +1.39（27% < 0；真人本身偏软，见 `tools/phone-compare/README.md`）；
        **`TH` (`/θ/`, n=6)** Meta +2.76（p10 −2.05）/ HuBERT +4.06（33% < 0）。
      - 已大幅改善并健康的辅音：`L`（Meta 48/48 全对，GOP +5.50 / +6.74）、`Z`（Meta 0 错，GOP +3.05 / +3.44）、
        `S`（GOP +4.84 / +5.52）、`SH`（GOP +3.98 / +5.09，双后端 0% < 0）。
  - **UTMOS22 strong（自然度参考，统一响度至 −23 dBFS）**：
    - 当前 **3.42 ± 0.19**（女 3.44、男 3.40；实验 200 合并前 k3 为 3.18，40 句中 35 句提升；语速 1.0 倍为 3.40）。
    - TSP 1378 条真人录音参考：**4.21 ± 0.17**（女 4.27、男 4.14，第 5 百分位 3.88）。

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
6. **`/w/` 识别器偏差（见 `ear-vs-phone.zh.md`）**
   识别器容易把听感正常的圆唇 `/w/` 判成 `/l/` 或删掉，不要为了刷识别器去硬改 `/w/`。

## 值得新一波实验探索的方向（按当前实测短板排序）

### 1. 塞擦音 `/tʃ/ (CH)` 与 `/dʒ/ (JH)`（头号辅音短板）
- **实测现象**（`out/hill/exp200/wer-now.run.log` + `phone/hubert-now.log` + GOP）：
  - `CH` 是双后端最差辅音（Meta GOP 中位 −0.10、58% < 0；HuBERT +1.43、33% < 0）。
  - 典型坏例：女声 `black chain` → Whisper `black gin` / HuBERT `B L AE K JH IH N`；
    `green chair` → 男声 HuBERT `K EH`（Meta `JH ER`），女声整段丢掉 `CH`；
    `fed chopped corn` → 男女 `chopped` 均丢 `CH`；
    `The juice of lemons` → 男女 HuBERT 读成 `D R UW (P) S`（塞擦变塞音）。
- **物理与计划切入点**：
  1. 先在当前二进制上复核女声（`scale = 0.9`）的 `ʃ/tʃ/dʒ` 缩窄点网格落点：
     读 `crates/chimera/src/anatomy/human.rs` 与 `voice/human_airway.rs:355-425`。此前诊断显示
     女声 `s_min` 跳后一格落在 `behind ≈ 3.03` body-cm（男声 `2.49`），撞上
     `1.0 - smooth(2.6, 4.0, behind)` 衰减区，且前腔长度反超男声。确认当前代码上是否仍存在。
  2. 查 `crates/chimera/src/phonetics/planner.rs` 里塞擦音的闭塞/摩擦段占比、释放时序、清浊切换与
     协同发音（特别是紧跟鼻音或塞音时：`green chair`、`black chain`、`fed chopped`）。

### 2. 辅音弱化、词尾吞音与极短音节（Whisper 11.92% 剩余错误的主力）
- **实测现象**：
  - `/θ/` 偏弱：`The thin road` 中 HuBERT 直接丢 `TH`（`DH AH IH N OW D`），Whisper 在男声听成 `fears`；
    此前逐音拆解也看到合并后男声 `/θ/` 绝对电平下降 ~5.6 dB。
  - 连读与词尾塞音/弱元音被吞：`birch canoe` → Whisper `birch glue`（HuBERT `K N UW`）；
    `steady work faced us` → `face test/dust`（`work` 丢 `ER`、`faced us` 合并）；
    `long fork` 丢 `K`；`chicken leg is a rare dish` → `is our dish`；
    `fast window ... sweet stone` → `first window ... switch tone`。
  - 与 `ear-vs-phone.zh.md` 早前耳朵点名的 `work` 缺 `/k/` 一致。
- **切入点**：针对具体坏句做波形/频谱与计划手势单点诊断（`chimera render` / `chimera track`），
  区分词首、词尾与清浊协同，不要一刀切拉全局爆破或摩擦增益。

### 3. 元音 `AO / OW` 与自然度天花板（UTMOS 3.42 → 真人 4.21）
- **短期**：核查 `OW`（`bowls`、`rope`、`stone`）与 `AO`（`walks` → `locks`、`corn`、`tall`）的错误里，
  哪些来自双元音滑移/时长不足，哪些是 G2P 音标差异，哪些是声学目标问题。
- **中长期（跨过电子感→真人声源）**：当前 UTMOS 3.42 离真人 4.21 仍有 ~0.8 差距；
  更深层的差距在声源本身（1–4 kHz 能量、真实声带振动、句末 creak、韵律微动态），
  不在参数化声门里硬凑。历史上有 `t13/physics-zeyue` 三质量声带原型（不在本机分支列表里，
  若要续做需先从远端/历史找回状态）。

### 4. 分支收尾工程债（合入 `main` 前必处理，与声学实验解耦）
- 当前 `consonant_artifacts`（3/3）和 `chimera-cli` 测试（31/31）全过，但 `crates/chimera`
  有 5 个非 golden 单测在当前分支失败（`0c6f971` 已记录）：
  `geometry_continuity`、`lung_port`、`nasal_spans`、`syllables`、`voiced_fricatives`。
- 本分支的 golden fixture 也尚未 re-bless（分支开发期按规则暂缓，合入 PR 前统一处理）。
- 新做声学实验时，至少确保 `consonant_artifacts` 持续通过，不新增单测回归。

## 裁判、工具与工作流提醒

- **裁判现状**：`compare tsp` 已删，`docs/hill-climb/README.md` 标明 batch 3 暂无新的硬性保留裁判。
  在指定新裁判前，用多路客观信号交叉验证，**耳朵做最终裁决**：
  1. **Whisper**：`~/.cache/chimera-asr/.venv/bin/python tools/asr/speech_wer.py <outdir> --against out/hill/exp200/wer-now/wer.json`
     （严禁修改 `tools/asr/`）。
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
  - `docs/hill-climb/log.md` 最新实验编号为 **200**，新实验从 **201** 起（写前仍 `grep '^### '` 确认）。
  - 写 commit 与文档不留本机绝对路径或主机名，推前检查 `git grep -nIE 'ts\.net|beelink|/home/|/tmp/claude'`。
- **探索协助**：有明确物理假设或想并行排查代码/方案时，可调用 `grok-4.7-high-fast` 子代理做探索。
