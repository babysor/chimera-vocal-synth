> `chimera compare tsp` 和 `tools/tsp/` 已于 2026-12-04 删除（log.md，"Between batches: the speakers' judge is removed"）。下文用到它们的步骤只能在 `f39d4ad` 或更早的提交上跑。
>
> 这是丢失的 `t10/integrated`（`9c009b2`，实验 199 已收）留下的交接，不是本分支的声音，也不是本分支的保留线。
> 本分支要验收的是 [exp200-accept.md](exp200-accept.md)。齿擦三项已并进默认气道。`CHIMERA_SPEECH_STYLE` 还在，只管语速、声门上区和其它计划参数；`noiseScaleK`、`noLatTeeth`、`noLatConstr`、`teethRadExp` 会报错，避免在默认气道上再乘一次。
> 实验 199 及之前已保留的英语朗读改动，已由 `1360a3f` 叠到本分支。文中的音素错误率和 TSP 0.757 仍是丢失那棵树的数字，不是这支引擎的成绩。
> `out/hill/t10-now/` 的测量文件没有收回来。判别器在 [tools/phone-compare](../../tools/phone-compare/README.md)（2026-12-03 的最后一版全文，含 `to_arpa` 和 `gop`）。TSP 报告里还在的那一份是实验 199 之前的训练分 0.676，见 [t10-tsp-report.md](t10-tsp-report.md)。

# 开题交接：英语朗读下一步（女声齿擦音与塞擦音物理声学、爆破音分化与声源）

在这个仓库（`/root/chimera-vocal-synth`）里接续英语朗读（spoken English, text path）的
自然度与清晰度研究。先读 `AGENTS.md`、`docs/hill-climb/README.md`（Cross-check 与
Local intelligibility screens）、`docs/hill-climb/ear-vs-phone.zh.md`、
`t10-tsp-report.md`（最新 `t10/integrated` TSP 基线，不要看旧的 Nov-21 `out/hill/best/tsp/report.md`）
以及 `out/hill/t10-now/sib_phys.tsv` / `gop_rivals.json`。

## 已定与已收尾，不要重开

1. **短语切分（已定）**
   `crates/chimera/src/phonetics/english.rs` 的 `to_phrases` / `phrase_cuts`：重主语（≥3 词
   或带 of）、介词短语、and/but（左 3 右 2）、when/if/because/who/that 从句（0.22 s）与
   3 词下限。按语法保留，不再重跑切分方案。
2. **语调线（已收尾，试验 193–197）**
   - **已合并进默认（193）**：多词 wh- 问句（含缩略 `what's/who's/where's` 与前置介词
     `at what time`）走 `Intonation::Statement` 降调；yes/no 问句与单词回声问句保持
     `Intonation::Question` 升调。单测在 `crates/chimera/tests/english.rs`。
   - **已否决清理（194/195/197）**：`downstep`（0.95/0.90）、从句延续升调（1.15×）与
     核重音改位均已否决或论证不做，不再重开。
3. **单音素静态目标微调（收益已近顶，试验 195–198）**
   前元音前清 `/l/` 舌体、`/f/` 唇隙、`/ʌ/` 前移、`/ʊ/` 缩短（195–196）与 `/ə/` 后移
   0.3 cm（198，commit `394959c`）均已落地。`/ɪ i ɛ æ/` 的静态舌位/时长在 172–187
   已证实是零和局，不要再在静态目标上打转。
4. **呼吸组肺压与重读响度（已收尾，试验 199，commit `9c009b2`）**
   - **已合并进默认（199）**：`crates/chimera/src/phonetics/planner.rs` 在朗读路径
     （`!sung && !open_end`）对主重读元音施加 `STRESS_BREATH = +0.12`（+0.86 cmH₂O，
     次重读 `+0.06`），严格夹在 `[breath_a, breath_end]` 内不扰动起止斜坡，峰值 0.728
     未触 0.750 限幅；所有 trial 开关已清理，落地默认与听感对 `after_stress12` 16/16 字节一致。
   - **实测结果**：
     - 双 CTC（658 句全量训练）：Meta-int8 `3190 → 3094 / 16198`（`0.1969 → 0.1910`，
       **−0.0059**，近 2 倍保留线；M `0.1904→0.1837`，F `0.2035→0.1983`）；HuBERT
       `3479 → 3490 / 16661`（`0.2088 → 0.2095` 基本持平，intended misses `4359 → 4340` −19）。
     - 升级版 GOP（`compare.py gop`）：Meta-int8 加权 `frac<p10` `0.2511 → 0.2447`（中位
       `+3.995 → +4.013`，`W` `+2.83 → +3.29`）；HuBERT `0.3464 → 0.3428`（`+4.430 → +4.445`）。
     - Whisper `medium.en` beam 5：训练 `30/302 (9.93%) → 25/302 (8.28%, −1.65 pp)`，留出
       `32/300 → 33/300`。
     - TSP（对照 `out/hill/t10-now/tsp/score.json`）：`voice` 诊断显著改善（女 `1.27→1.07`，
       男 `1.06→0.90`；1–2 kHz +1.0 dB、2–4 kHz +0.8 dB），`sibilants`/`formants`/`spectrum`
       同步改善；但辅音相对重读元音电平（`level`）整体降 ~1.1 dB，使 TSP 总分 `0.676 → 0.757`。
     - 耳朵已确认（`out/hill/listen/e199-breath/`）。
   - **已对照否决，不要重跑**：
     - 全局升压（`pressure 7.6 / 8.0`）：HuBERT 明显变差（+35 / +48），8.0 连 Meta 也变差（+4）。
     - 纯句内肺压倾斜（`breathDecline 0.20 / 0.30`）：双 CTC 持平略差（+3/+10、+13/+26），
       且削弱句首冠词→句尾实词的重读对比。
     - 降非重读元音肺压（`unstressBreath −0.10 / −0.14`）：HuBERT 显著变差（+62 / +80，加重弱元音删除）。
     - 重读音节首辅音同抬（`stressCons 0.12 / 0.20`）：HuBERT 显著变差（+46 / +87）。

## 判别器现状（刚升级，务必用新版口径）

- `tools/phone-compare/compare.py` 已完成两项升级：
  1. `to_arpa` 补齐 espeak 变体映射（`ɻ, ɐ, ɪɹ, ɑːɹ` 等），Meta-int8 真人错率降至 0.067（与 HuBERT 0.069 齐平）。
     注意：绝对错率基线因此高于 `screen197.json` 的旧口径，所有试验必须以**同二进制 zero 对照**为准。
  2. `compare.py gop --sidecars`（CTC forward-backward core-frame GOP，对照 `out/hill/gop/real-{meta-int8,hubert}.json`）：
     用修复后的 `--sidecars` 跑全量训练集，`IY` 已不再是负中位（Meta `+2.71` `frac 0.065`，HuBERT `+3.05` `frac 0.320`；
     旧 `out/hill/gop/REPORT.md` 的 −2.3 是修复前对齐产物）。当前双后端共同确认的真实 GOP 短板为
     **`W`, `CH (tʃ)`, `JH (dʒ)`, `SH (ʃ)`, `Z`**（及 `AE/EY`）。

## 值得下一步做的研究（按预期收益与性价比排序）

### 1. 女声齿擦音与塞擦音的物理声学（首选，TSP 与 GOP 共同指向的最大实测短板）
- **最新实测现状**（`t10-tsp-report.md` 及 199 后 `out/hill/breath199/tsp_stress12/report.md`）：
  - 男声总分已达 **0.314**（199 后 0.384，接近真人 0.277），而女声高达 **1.038**（199 后 **1.130**）。
  - 女声扣分前七几乎全是齿擦音/塞擦音：
    - `level ʃ`：−6.98 vs −17.80 / −19.00 dB（**弱 11–12 dB，cost 5.54 / 6.27**）
    - `level tʃ`：−8.76 vs −17.58 / −18.98 dB（**弱 9–10 dB，cost 4.88 / 5.81**）
    - `centroid z`：7072 vs 5067 Hz（**低 2.0 kHz，cost 4.04**）
    - `duration z`：0.95 vs 0.57（cost 2.78）
    - `centroid ʃ`：4045 vs 3376 Hz（cost 2.07）
    - `centroid s`：7414 vs 5785 Hz（**低 1.6 kHz，cost 2.04**）
    - 男声同步存在 `level ʃ`（−8.88 vs −13.30 dB）与 `level tʃ`（−10.86 vs −14.22 dB）偏弱 3.5–4.5 dB。
- **已查明的物理根因（`out/hill/t10-now/sib_phys.tsv` & `gop_rivals.json`）**：
  1. **女声 `ʃ / tʃ / dʒ` 的 `s_min` 离散跳格 + `w_dist` 衰减 + 前腔反而比男声长！**
     - `sib_phys.tsv` 实测：男声 `ʃ / tʃ` 缩窄点距门牙 `behind = (teeth_s - s_min) / scale = 2.49` body-cm
       （`w_dist = 1.00`，`teeth_gain = 2.84e-6`）；而女声 `ʃ / tʃ / dʒ` 缩窄点跳后一格，
       **`behind = 3.03` body-cm**，撞上 `crates/chimera/src/voice/human_airway.rs:396` 的
       `1.0 - smooth(2.6, 4.0, behind)` 衰减区间，导致 **`w_dist` 被砍到 `0.77`**、`teeth_gain` 降到 `2.10e-6`！
     - 更致命的是女声 `ʃ` 前腔长度 **`Lfront = 3.978 cm`（`f_qw = 2200 Hz`）反而长于男声 `3.886 cm`（`f_qw = 2252 Hz`）**！
       这直接同时解释了女声 `ʃ/tʃ/dʒ` 质心偏低（3376 vs 4045 Hz）和电平偏弱 10+ dB。
  2. **GOP 混淆对手完全印证**：`out/hill/t10-now/gop_rivals.json` 显示：
     - `CH (tʃ)` 最高对手是 `dʒ (54), t (49), ʃ (17)`（Meta）与 `T (50), JH (27), K (25), SH (15)`（HuBERT）——
       摩擦段弱了 9–10 dB，听起来像裸 `/t/` 或弱浊塞擦！
     - `JH (dʒ)` 最高对手压倒性是 `d`（Meta 46 / HuBERT 48）——同样是摩擦段太弱，像裸 `/d/`！
  3. **女声 `s / z` 质心低 1.6–2.0 kHz（5785 / 5067 vs 7414 / 7072 Hz）**：
     - 女声 `s` 的 `Lfront = 2.19 cm`（`f_qw = 3995 Hz`，`f_front = 4845 Hz`），说明前腔/辐射低频过重或缩窄点相对牙齿仍偏后；
     - 女声 `z` 除了前腔外，还有 `v_jet = 2136` vs `s` 的 `3445 cm/s`（`top = 5960 Hz`）及 `voiced z = 0.74 vs 0.33`（强浊音基频把质心往下拽）和 `duration z = 0.57 vs 0.95`。
- **第一步动手建议**：
  1. 先拆解 **`ʃ / tʃ / dʒ` 的解剖与离散网格问题**（读 `crates/chimera/src/anatomy/human.rs` 与 `voice/human_airway.rs:355-419`）：
     - 查清为何女声（`scale = 0.9`）的 `ʃ/tʃ/dʒ` `s_min` 在相同 `ttX = 5.70, ttY = 9.51` 下落到了 `behind = 3.03`（比男声 2.49 后退 0.54 body-cm，导致 `Lfront` 反而大于男声）；是 `n_or` 网格量化边界、腭形缩放还是舌叶接触几何？
     - 检查 `teeth` 障碍源在女声体尺 `k = 0.9` 下的增益/阻抗辐射缩放：为何相同 `wt=1.0` 的 `s` 女声 `level_re_vowel = -10.23` 而男声 `-4.87`（**女声所有齿擦音系统性比男声低 5 dB**！见 `sib_phys.tsv`：`s` −10.2 vs −4.9，`ʃ` −14.9 vs −9.6，`tʃ` −15.9 vs −10.1）——查 `Re²` 湍流公式里面积/流速/管径随 `k` 的缩放幂次（`airway/network.rs`）以及女声口腔段面积/唇辐射与 `k²` 的耦合！
  2. 一次改一个物理根因（先修女声系统性 −5 dB 或 `ʃ/tʃ/dʒ` 前腔与 `w_dist`），用 trial 开关验证：
     - 必查：`compare tsp`（目标：女声总分从 1.13 显著下压，`level ʃ/tʃ` 与 `centroid ʃ/s/z` 同步贴近真人，且男声不退化）、双 CTC、升级版 GOP（重点盯 `CH / JH / SH / Z`）、Whisper `medium.en` beam 5、`consonant_artifacts`（防 `/f θ/` 误触发嘶声或点击）以及 `out/hill/listen/` 听感对。

### 2. 爆破音位置分化 & 极短重读元音被吞
- **现象**：TSP worst tokens 显示部分 `/t p d/` 爆破尖峰比真人响 30–40 dB（如 −2.0 vs −45.7 dB），
  而耳朵在 `ear-vs-phone.zh.md` 又点名词尾 `work` 缺 `/k/`；同时少量重读元音（`ɪ ɔ ɛ aɪ ʊ`）
  实测被压缩到 30–50 ms（真人 100–260 ms）。
- **切入点**：用 `chimera track record` 与 `--phones` 抓 worst tokens 的几条录音做单点诊断
  （服从 README 的 *Local intelligibility screens*），区分词首/词尾/清塞音释放机制，
  不要一刀切改全局爆破增益。

### 3. 中长期天花板：声源模型（`t13/physics-zeyue` 三质量声带）
- 199 的重读肺压抬升已把中高频元音缺口补回 ~1 dB，但男女声 1–2 kHz 仍低 ~9–10 dB、2–4 kHz 仍低 ~6–7 dB。
- `t13/physics-zeyue` 分支（commit `05e4716`）已有 `CHIMERA_FOLDS=body-cover` 原型，
  尚未解决的实际卡点写在该 commit 说明里：男声下限 105–115 Hz 落不到朗读句末 ~91 Hz、
  缺随音高升压导致女声上限 ~254 Hz、无 jitter/shimmer/句末 creak。若目标转向跨过
  「电子感→真人声源」，从那条分支继续，不在参数化声门里硬凑。

## 规矩与工作区提醒

- **一次一假设、一个改动**，先 trial 开关默认不变，有证据且耳朵确认再落地并摘开关。
- **构建与二进制**：改 Rust 后单独 `cargo build --release -p chimera-cli`，确认
  `ls -l target/release/chimera` 新于源码；跑对比前先快照旧二进制（避免覆盖）。
- **判分**：服从 `docs/hill-climb/README.md` Cross-check（双 CTC 音素错率任一降 ≥ 0.003，
  或 Whisper medium.en beam 5 训练词错降 ≥ 2 点；small.en 只筛不留；留出只报告不选；
  同时报告升级版 `compare.py gop` 与 `compare tsp`；耳朵做最终裁决）。
- **Whisper 提速提示**：容器内 CUDA 驱动未初始化（`system not yet initialized`），直接跑
  `speech_wer.py` 会用 64 线程争抢 CPU 耗时 4 分钟；自测筛选时用 `~/.cache/chimera-asr/.venv/bin/python`
  + 12 进程 × `cpu_threads=4` 跑完 `small.en + medium.en (beam 5)` 仅需 ~34 秒（正式验收仍以 `speech_wer.py` 逻辑等价为准，严禁修改 `tools/asr/`）。
- **用户常驻规则**：没明确要求就不要跑测试套件（skip test unless asked）；`docs/hill-climb/log.md`
  写新条目前先 `grep '^### '` 确认末尾编号（目前最新为 **199**，下一条从 **200** 起）。
- **工作区现状**：当前在分支 `t10/integrated`（最新 commit `9c009b2`），工作区仍包含并行线的未提交改动，
  提交时用 `out/hill/dof/stage_hunks.py` 精准暂存自己的 hunk，不要回滚或误提交他人改动。
  批次收尾 re-bless golden 时，`golden/phonetics-phrases.json` 的 `"What time is it?"` 会因 193 变化，
  且所有朗读音频/计划 golden 会因 199 的 `stress-breath` 手势更新。
