# 1987 Beijing Danxian *The Eight Immortals Celebrate Longevity* — End-to-End AI Archival Restoration
# 1987 年北京单弦群曲《八仙庆寿》全流程数字修复工程

[English (Overview, Heritage Value & AI Architecture)](#english) | [简体中文（完整工程文档与五阶段目录地图）](#简体中文)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Archival%20Pipeline-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![VRAM](https://img.shields.io/badge/Consumer%20GPU-4.5GB%20VRAM%20(RTX%204060)-76B900?logo=nvidia&logoColor=white)](#english)
[![Colab V8.9](https://img.shields.io/badge/Google%20Colab-V8.9%20GPU-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb)
[![Colab Demo](https://img.shields.io/badge/Google%20Colab-Demo%20CPU-386641?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb)
[![AI for Good](https://img.shields.io/badge/AI%20for%20Good-Cultural%20Heritage-E63946)](#-why-danxian-matters-to-humanity)
![Overview of All 12 Masters — V4.2 Restoration / 12位先生近景中景全览图](Gemini_校勘与画面/画质修复_人话看图区/00_12位先生近景中景全览图.jpg)

---

<a id="english"></a>

## Executive Overview

This open-source repository documents the full end-to-end engineering pipeline, restoration scripts, acoustic experiments, textual collation, and SOTA visual benchmarks dedicated to rescuing a rare 1987 live recording of ***The Eight Immortals Celebrate Longevity* (*Ba Xian Qing Shou*, 《八仙庆寿》)**—a landmark ensemble performance of Beijing **Danxian** (单弦) and **Chaqu** (岔曲) featuring twelve legendary masters.

* **Archival Source**: 1987 Live Ensemble Danxian *The Eight Immortals Celebrate Longevity* (Performers: Wang Furen, Zhang Xuekai, Li Ji'an, He Jianfeng, Cheng Xuewen, Pang Guisheng, Gao Yin, Gao Jialan, Hu Yumin, Gu Linduo, Li Zhongshan; *Sanxian* accompaniment: Liu Baoguang).
* **Unified Master Timeline**: Origin `0.000000 s`, total duration `17:08.04` (`1028.04 s`), frame rate `25 fps`, total `25,701` frames, `4:3` aspect ratio (`1280×960`, `SAR 1:1`, `BT.709 TV`).

---

## 🎭 Why Danxian Matters to Humanity

**Danxian** (单弦, *Paiziqu*) and its foundational vocal genre **Chaqu** (岔曲) represent a pinnacle of Northern Chinese narrative singing and a recognized National Intangible Cultural Heritage. Interweaving classical poetic meter, the intricate phonology of traditional Beijing dialect, and live *Sanxian* (three-stringed lute) and *Bajiaogu* (octagonal drum) accompaniment, Danxian captures centuries of urban history, literary allusion, and improvisational theater in a uniquely compact musical form.

From a global perspective, Danxian is far more than a regional art—it is a **living fossil of human oral literature and acoustic diversity**. Across the world, irreplaceable analog recordings of endangered folk traditions are silently decaying on aging magnetic tapes while their master practitioners pass into history. This 1987 ensemble recording unites a constellation of master artists whose vocal nuance and stage craft can never be recreated. Restoring it is not merely an act of nostalgia; it is an urgent intervention to preserve an irreplaceable branch of humanity's shared cultural and linguistic genome.

---

## 🤖 Feasibility of AI-Assisted Cultural Heritage Restoration

Historically, broadcast-grade restoration of degraded VHS/analog archival footage—covering video de-artifacting, super-resolution, acoustic dereverberation, 3D soundstage reconstruction, and dialect-accurate textual collation—required institutional budgets, proprietary studios, and specialized post-production teams. Niche folk art archives were routinely left behind.

Initiated by a single enthusiast, this repository proves that **modern AI has fundamentally lowered the technical barrier to archival-grade restoration**. Rather than relying on a single black-box tool, this project orchestrates a **multi-AI engineering workflow** (combining **ChatGPT/Codex**, **Gemini**, and **Claude** for architecture reviews, code generation, QA auditing, and libretto collation) alongside **2025–2026 SOTA open-source restoration models** (`HYPIR-SD2`, `FlashVSR-v1.1`, `SeedVR2-3B/7B-SHARP`, `ReF-LDM`, and `4xNomos8kDAT`):

* **Surgical Analog Artifact Repair**: Automated frame-level repair of `590` top-edge VHS magenta tape-bleed frames and motion-compensated RAW YUV lossless injection across `5` VHS snow-dropout zones (`36` frames total), combined with empirical chroma-shift alignment (`dx=1, dy=-4`).
* **V4.2 Cinema-Grade Visual Pipeline**: Eliminates classic AI "plastic wax face" and ghosting artifacts by reading native `yuv420p` frames through strict forward-backward optical-flow gating (`FB < 0.65px`) and single-pass `1024×768` `HYPIR-SD2` continuous spatial diffusion step modulation (`face_t=196` for close-ups, `face_t=112` for medium shots, `face_t=88` for wide shots, `body_t=165` for garments), paired with a custom `65³` faithful LUT (`baxian_T4_bright_faithful.cube`) and 35mm film grain.
* **Consumer-GPU Accessibility**: Runs at `~1.2 s/frame` using only `4.5 GB VRAM` on a consumer **RTX 4060**, enabling full 25,701-frame overnight rendering in `~8.5 hours`.
* **Acoustic & Philological Precision**: Includes multi-round vocal/accompaniment balancing, inter-phrase noise suppression, interactive 3D auditorium seat-switching web prototypes (`hall.js` / `stage.js` / `play.js`), time-coded dynamic HF compensation markers (`12:45`), and rigorously collated dual-font ASS/SRT subtitles (`272` dialogue lines, `14` solo entrances).

---

## 📊 Engineering Scale & Why Open-Source Automation Matters

This project is backed by intensive, iterative local experimentation rather than a lightweight demo. Since initiating the local restoration workspace on **December 16, 2026**, frame-level extraction, multi-model A/B benchmarking, audio stem iterations, and intermediate staging have accumulated:

* **Local Working Dataset**: `83.1 GB` (`89,307,103,075 bytes`)
* **Asset Granularity**: `52,137` files across `5,696` experiment and batch directories

Following Git best practices, all raw media masters, lossless audio stems, model weights, and virtual environments remain in local storage via `.gitignore`, while this repository preserves **100% of the production scripts, benchmark logs, calibration LUTs, collated subtitles, review docs, and curated QA frames**.

> **The Real Engineering Bottleneck**: Manually coordinating 52,000+ intermediate files across five evolutionary stages and multiple AI agents exposes the limits of ad-hoc scripting—fragile directory coupling, high disk I/O overhead, and manual cross-stage handoffs. This exact pain point drives our next goal: leveraging advanced AI coding agents (such as **OpenAI Codex**) to refactor these battle-tested scripts into a unified, checkpoint-resumable, low-redundancy open-source CLI toolkit.

---

## 🧭 Quick Navigation for English Reviewers

*(Directory names preserve the original Chinese structure to maintain 100% path compatibility across local scripts and agent handoffs.)*

| What to Inspect | Direct Repository Path |
|---|---|
| **Before / After Visual Gallery (All 12 Masters + 3-Way Comparisons)** | [`Gemini_校勘与画面/画质修复_人话看图区/`](Gemini_校勘与画面/画质修复_人话看图区/) |
| **3-Way Side-by-Side Comparisons (Raw vs. Earlier vs. V4.2 Final)** | [`Gemini_校勘与画面/画质修复_人话看图区/02_三方同框对比图_原片vs旧版vs终极版/`](Gemini_校勘与画面/画质修复_人话看图区/02_三方同框对比图_原片vs旧版vs终极版/) |
| **2025–2026 SOTA Model Benchmarks & V4.2 Scripts (`HYPIR-SD2`, `LUT`)** | [`Gemini_校勘与画面/画面_Zerg竞赛/`](Gemini_校勘与画面/画面_Zerg竞赛/) |
| **VHS Snow Patching, Chroma Alignment & Chorus Scripts** | [`齐唱精修/`](齐唱精修/) |
| **Magenta Bar Fix, Audio Pipeline & 3D Hall Interactive Source (`hall.js`)** | [`试制一版/`](试制一版/) |
| **Collated Dual-Font ASS/SRT Subtitles & `12:45` Audio Event Table** | [`Gemini_校勘与画面/字幕/`](Gemini_校勘与画面/字幕/) |

---

## ☁️ Cloud Portability, Call for Contributors & Global Vision

This 1987 recording of *The Eight Immortals Celebrate Longevity* is not merely a regional artifact of China—it is a **rare audiovisual treasure belonging to all of humanity**. Its artistic density, acoustic nuance, and historical irreplaceability deserve more than a single enthusiast's local machine; they deserve collective care, stronger compute, and open-source longevity.

### 1. Google Colab rendering and recovery
* [Run V8.9 on L4 or A100](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb). A new runtime needs cells 1, 2, 3 and 6. Keep all switches off to resume the original V8.9 A render. The optional close-up profile saves to its own directory and starts at chunk 083 on first use.
* [Assemble a demo on CPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb). The notebook joins consecutive completed chunks and adds the corresponding audio from the supplied video. It does not publish the result.
* **Modular CLI & Shardable Pipeline**: Refactoring the five-stage experimental directories into a unified, fault-tolerant CLI tool so the `25,701` frames can be cleanly split into independent time-coded shards, processed in parallel across multiple machines, and losslessly reassembled.

### 2. Call for Contributors & High-Performance Compute
We warmly welcome developers, restoration engineers, cultural researchers, and enthusiasts with **higher-performance GPUs (e.g., RTX 4090/5090, A100/H100, or cloud compute credits)** to join this open-source preservation effort:
* **Distributed Compute & Benchmarking**: Contribute GPU cycles for parallel shard rendering or benchmark emerging video/audio restoration models on our standardized reference frames.
* **Pipeline Engineering**: Help build one-click Google Colab notebooks, automated temp-frame garbage collection, and reproducible CI/validation scripts.
* **Acoustic & Philological Refinement**: Assist with Beijing dialect collation, dynamic frequency restoration (`12:45` muffled segment), and 3D auditorium spatial audio modeling.

### 3. Inspiration for Future Heritage Preservation
Every technical hurdle tackled here—VHS tape bleed, dropout frame injection, preserving authentic elderly facial textures without AI "plastic smoothing," and balancing solo vocals against traditional instruments—is language- and border-agnostic. By uniting **human cultural stewardship, multi-AI engineering, and community-powered cloud compute**, we hope this repository sparks a broader global movement to rescue the fading masterpieces of human civilization before time erases them.

---

<a id="简体中文"></a>

# 1987 年北京单弦群曲《八仙庆寿》全流程数字修复工程

> **底本信息**：1987 年实况单弦群曲《八仙庆寿》（王辅仁、章学楷、李吉安、何剑峰、程学文、庞贵生、高吟、高家兰、胡玉民、谷麟铎、李仲山，三弦伴奏刘宝光）。  
> **母版统一时间轴**：起点 `0.000000 s`，总时长 `17:08.04`（`1028.04 s`），帧率 `25 fps`，总计 `25,701` 帧，画面 `4:3`（`1280×960`，`SAR 1:1`，`BT.709 TV`）。

---

## 项目初心、文化价值与 AI 工程实证

* **为什么是单弦？** 单弦（牌子曲）及其核心曲牌岔曲是国家级非物质文化遗产，融合古典诗词格律、传统京味音韵与三弦、八角鼓的独特声腔。从全人类的视角看，它不仅是北方曲艺的明珠，更是**人类口头文学与声学多样性的活化石**。1987 年这场《八仙庆寿》罕见地汇集了十二位前辈名家，抢救这段损毁老影像，是在为全人类留存一段不可再生的声音与文化基因。
* **AI 赋能的可行性**：过去，广播级老影像修复、声场重建与唱词校勘高度依赖专业机构与高昂资金。本项目由一名单弦爱好者发起，深度借助 **AI（ChatGPT/Codex、Gemini、Claude）** 协作完成架构评审、脚本编写调试、审片核查与唱词校勘，并结合 2025–2026 前沿开源视觉模型，在消费级显卡（RTX 4060）上跑通了电影级修复全流程，证明了现代 AI 已极大降低个体参与非遗数字化抢救的技术门槛。
* **本地工程规模实证**：自 **2026 年 12 月 16 日**启动本地实验以来，针对本片逐帧拆解、多模型竞赛评测、分轨音频精修与中间态归档，本地工程目录已累积 **`83.1 GB`（`89,307,103,075` 字节）**、**`52,137` 个文件**、横跨 **`5,696` 个实验与批次子目录**。面对如此高密度的帧级资产与多阶段交接，手工管理已逼近人力上限——这也正是本项目开源化、并希望借助更强 AI 编程工具（如 **OpenAI Codex**）将其进一步重构为自动化、可断点续传开源管线的直接动因。

---

## 一、快速入口（来个人就能看懂）

| 我想做什么 | 直接点这里 |
|---|---|
| **V8.9 全片渲染与断线续跑** | [打开 Colab（L4 / A100）](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) · [运行说明](colab/README.md) |
| **合并已完成片段** | [打开 CPU Demo](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb)，复制画面流并配上对应的原片声音。 |
| **V8.5 A 组与历史试片** | [V8.5 笔记本](colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb) · [设计记录](colab/README_V8_MEGA_COOK_A100终极方案.md) |
| **历史 V7.0 真·视频 SOTA 方案（已被 V8.0 全面超越）** | [`colab/README_V7_真视频电影级SOTA_修复上传运行方案.md`](colab/README_V7_真视频电影级SOTA_修复上传运行方案.md) |
| **看历史 V4.2/V4.3 审片对比画廊（12 位先生对照基线）** | 👉 [`Gemini_校勘与画面/画质修复_人话看图区/`](Gemini_校勘与画面/画质修复_人话看图区/) |
| **直接把画面发给 GPT 审片挑刺** | 👉 [`Gemini_校勘与画面/画质修复_人话看图区/04_给GPT的画面核查Prompt.md`](Gemini_校勘与画面/画质修复_人话看图区/04_给GPT的画面核查Prompt.md) |
| **看定稿双字体字幕、谱词校勘表与 12:45 音频事件表** | 👉 [`Gemini_校勘与画面/字幕/`](Gemini_校勘与画面/字幕/) 与 [`Gemini_校勘与画面/交接.md`](Gemini_校勘与画面/交接.md) |
| **看 Gemini 交付区人话总目录** | 👉 [`Gemini_校勘与画面/00_从这里看起_总入口.md`](Gemini_校勘与画面/00_从这里看起_总入口.md) |
| **让 GPT 重整整个工程目录前必读（防断链/防误删）** | 👉 [`给GPT的工程整理必读注意点.md`](给GPT的工程整理必读注意点.md) |

---

## 二、全项目目录地图（按工程演进阶段整理）

为保证本地所有脚本、音频工程与 Codex 交接路径 100% 兼容不失效，本仓库保留全部真实工程目录结构，并在此按**五个演进阶段**整理索引（大型音视频母版、无损音频、AI 模型权重与虚拟环境由 `.gitignore` 留在本地硬盘，仓库内完整保留全部代码、字幕、校勘表、参数配置、文档与精选高清审片图）：

### 阶段 0：项目顶层设计方案与评审文档（根目录）
- `八仙庆寿_修复与三维声场方案_v0.1_供Antigravity审查.md` / `v0.2.md` / `v0.3_Swarm共识_供Astra评审.md` / `v0.3.1_整合Astra评审与首轮实测.md`
- `八仙庆寿_Claude审查原文_v0.1.md` / `八仙庆寿_v0.3_评审与高质版核验.md` / `八仙庆寿_v0.3.1_首轮实测复核与制作建议.md`
- `八仙庆寿_P15_顶部品红条候选时码.csv` — 原始 P15 全片 590 帧顶部磁带品红条逐帧定位表
- `给Gemini.md` — 早期任务说明
- *(本地大文件，已忽略)* `八仙庆寿 高质版/176699367-1-160.mp4`（原始 P15 母源）、`中国曲艺音乐集成 北京卷（上册）.pdf`

### 阶段 1：首轮 P15 听校与三维礼堂声场试制
- [`试听与对比_Round1_P15/`](试听与对比_Round1_P15/) — P15 首轮音频听校对比说明与参数记录
- [`试制一版/`](试制一版/) — 画面顶部品红条修复脚本 `工程/video.py`（产出 `picture.mp4`）、首轮音频修复 `工程/sound.py`、封装脚本 `工程/assemble.py` 及三维礼堂换座交互源码（`hall.js` / `stage.js` / `play.js`）

### 阶段 2：多轮音频精修、间隙降噪、伴奏听校与响度定标
- [`精修混音版/`](精修混音版/) — 分轨混音与声场精修脚本及测量 JSON
- [`间隙降噪版/`](间隙降噪版/) — 唱腔间隙底噪抑制脚本与测量记录
- [`听校修订/`](听校修订/) — 听校反馈驱动的参数修订脚本与记录
- [`伴奏听校版/`](伴奏听校版/) — 三弦伴奏与人声平衡专项听校工程
- [`响度修订版/`](响度修订版/) — 响度统一与动态控制修订脚本

### 阶段 3：齐唱精修、五处雪花补帧、曲牌字幕与进场提示版
- [`齐唱精修/`](齐唱精修/) — 核心传统画面与齐唱工程：
  - `工程/grade.py` & `工程/edge.py`：色度偏移实测（`dx=1, dy=-4`）与裁边脚本
  - `工程/补帧/repair.py` & `manifest.json`：**五处 VHS 雪花损伤区**（零基帧 `336–350`、`3118`、`19644`、`21866`、`23269–23286`）运动补偿补帧源码与清单
  - `工程/entrances.py` / `chorus.py` / `重建/`：14 次领唱进场定位、齐唱修复与非线性重建代码
- [`合成试看版/`](合成试看版/)、`行楷字幕版/`、`八仙庆寿成片/` — 各阶段合流封装与字体试看版
- [`进场提示版/`](进场提示版/) — 本轮交接唯一基准底版（含 `进场时刻.csv`、外挂双 ASS/SRT 底稿与无损音频对齐基线）

### 阶段 4：Gemini 交接任务包
- [`Gemini_交接/`](Gemini_交接/) — 完整任务书 [`00_给Gemini的任务.md`](Gemini_交接/00_给Gemini的任务.md)、[`01_文件路由.md`](Gemini_交接/01_文件路由.md)、[`routes.json`](Gemini_交接/routes.json)、底稿与 12:45 听校说明

### 阶段 5：Gemini 最终校勘、字幕与 V4.2 AI 电影级画质修复（核心成果区）
- [`Gemini_校勘与画面/00_从这里看起_总入口.md`](Gemini_校勘与画面/00_从这里看起_总入口.md) — 交付区人话总入口
- [`Gemini_校勘与画面/字幕/`](Gemini_校勘与画面/字幕/) — **已验收锁定**：
  - `八仙庆寿 · 行楷.ass` / `八仙庆寿 · 汇文明朝.ass`（272 Dialogue，全角正体`（合）`，14 次进场，两处用户锁定词已改）
  - `八仙庆寿 · 唱词.srt`、`统一时间表.csv`、`校勘表.csv`、`校勘说明.md`
  - `12分45秒听记与事件标记.md`、`12分45秒事件表.csv`（供 Codex 做 12:45 原带偏闷段动态高频补偿）
  - `渲染抽检/`（12 张无字底版实烧双字体 QA 截图）
- [`Gemini_校勘与画面/画质修复_人话看图区/`](Gemini_校勘与画面/画质修复_人话看图区/) — **最新 V4.2 电影级画质审片画廊**：
  - `00_看图指南与方案说明.md` — V4.2 技术升级人话说明
  - `00_12位先生近景中景全览图.jpg` — 12 位表演者近景/中景一图总览
  - `01_全部近景与中景_12位先生全览/` — 17 张 `1280×960` 无黑边完整单图（覆盖全部 12 位先生 + 李仲山双特写 + 全景衣服纹理版 + 2 处雪花区防回退）
  - `02_三方同框对比图_原片vs旧版vs终极版/` — 6 张三联对照图 + 1:1 局部放大条
  - `04_给GPT的画面核查Prompt.md` — 专给 GPT 核查画面的挑刺 Prompt
- [`Gemini_校勘与画面/画面/`](Gemini_校勘与画面/画面/) — 第一轮保守传统 C2 绿幕修复报告、实测指标与可复现脚本
- [`Gemini_校勘与画面/画面_Zerg竞赛/`](Gemini_校勘与画面/画面_Zerg竞赛/) — 2025–2026 SOTA 模型竞赛（HYPIR-SD2、FlashVSR-v1.1、SeedVR2-3B/7B-SHARP、ReF-LDM、4xNomos8kDAT）全部原创实验与生产脚本及 65³ 亮绿幕 LUT

---

## 三、V4.2 终极画质修复方案亮点（相比前版 V3 的关键突破）

1. **彻底消除“塑料浴帽”与背后人物残影**：废弃会放大 VHS 边缘光晕的 SPAN 预超分与多次时间降噪源，直读原始 P15 原生 `yuv420p` + 590 帧品红条修复 + 36 帧五处雪花 RAW YUV 无损注入 + 严格前向-后向一致门控 3 帧光流（`FB < 0.65px`），李仲山发丝与背后刘宝光轮廓零残影。
2. **还原真实 35mm 面部肌理（非磨皮蜡像）**：全场景非绿幕高光柔化救回过曝脸颊/额头层次，改用单遍无缝 `1024×768` `HYPIR-SD2` 连续空间扩散步长调制（特写 `face_t=196` 释放真实皮肤毛孔与发丝，中景 `face_t=112` 锁死零变脸与程学文净面无须），叠加 35mm 柯达微颗粒与轻度眼神光。
3. **远景务实策略**：全景（`is_wide`）重点强化长袍布料纹理与人物边缘（`body_t=165`），远景极小人脸保守稳妥（`face_t=88`），杜绝诡异鬼脸与右端八角鼓幻觉。
4. **色彩与广播规格严守**：纯 65³ `baxian_T4_bright_faithful.cube` LUT 保住鲜亮翠绿幕布与红润气色；单帧约 `1.2 s`（RTX 4060 仅占 `4.5 GB` 显存），全片 25,701 帧可一夜自动跑完（约 8.5 小时）。

---

## 四、云端算力演进、诚邀共建与人类共享愿景

1987 年这段《八仙庆寿》实况影像，**不光是中国曲艺的瑰宝，更是整个人类文明共同的声音与影像精华**。面对这样一份不可再生的艺术遗产，仅靠个人单机与业余时间远远不够，它值得更强的算力支持与更多同道的共同守护。

### 1. Google Colab 渲染与续跑
* [V8.9 全片](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) 支持 L4 和 A100。新运行时按 1 → 2 → 3 → 6 运行。原版续跑保持所有开关关闭。近景优先版使用单独目录，首次切换会从 083 重新渲染。
* [CPU Demo](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb) 可以按编号合并已完成的连续分段，配上对应的原片声音，另存到 Drive。
* **五阶段脚本重构为可分片 CLI 工具**：借助 AI 编程工具（如 OpenAI Codex）将本地实验目录重构为低冗余、支持按时间段切片（Sharding）的标准化命令行管线，使全片 `25,701` 帧既能抗云端断连，又能轻松分发至多台电脑并行渲染、无损合流。

### 2. 诚邀更多同好与高性能设备加入共建
本项目完全开源、非营利，诚挚欢迎开发者、影像修复工程师、曲艺研究者以及**拥有高性能电脑/高显存显卡（如 RTX 4090/5090、A100/H100 或云端算力）的同好**加入协作：
* **算力接力与模型评测**：协助认领分段渲染任务，或在统一基准帧上测试更新一代的开源音视频修复模型。
* **工程与云端化开发**：共同完善 Google Colab 一键脚本、临时帧自动回收与自动化质量巡检（QA）流程。
* **声场与文史精校**：参与 12:45 偏闷段高频动态补偿、三维礼堂声场迭代以及京味唱词、曲牌的深入考据。

### 3. 对全球濒危文化遗产抢救的启发性
本工程所攻克的 VHS 磁带品红条、雪花坏帧无损注入、杜绝老年艺术家“AI 磨皮变脸”以及传统弹唱声场重建等难题，不受语种与地域限制。我们期待以 **“人类审美与文史考据 + 多 AI 工程协作 + 社区与云端算力共建”** 的开源范式，吸引更多开发者把前沿算力投向那些正在消逝的人类文明精华。

---

## 版权与开源声明 / License & Copyright

* **代码与文档**：本仓库中所有原创修复脚本、配置文件、评测记录与技术文档均开放用于学习、复现与非营利性文化遗产数字化研究。
* **原始影像版权**：1987 年《八仙庆寿》原始演出与录像版权归属各位艺术名家及其原录制/版权方所有。本仓库不包含任何原始音视频母版文件，仅作为非营利性的文化保护技术交流与研究归档。
