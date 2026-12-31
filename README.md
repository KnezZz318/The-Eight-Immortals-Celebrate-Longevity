# 1987 Beijing Danxian *The Eight Immortals Celebrate Longevity* — End-to-End AI Archival Restoration
# 1987 年北京单弦群曲《八仙庆寿》全流程数字修复工程

[English (Overview, Heritage Value & AI Architecture)](#english) | [简体中文（完整工程文档与五阶段目录地图）](#简体中文)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Archival%20Pipeline-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![V4.2 VRAM](https://img.shields.io/badge/V4.2%20RTX%204060-4.5GB%20VRAM-76B900?logo=nvidia&logoColor=white)](#v42)
[![Colab V8.9](https://img.shields.io/badge/Google%20Colab-V8.9%20GPU-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb)
[![Colab Demo](https://img.shields.io/badge/Google%20Colab-Demo%20CPU-386641?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb)
[![AI for Good](https://img.shields.io/badge/AI%20for%20Good-Cultural%20Heritage-E63946)](#heritage)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗_Hugging_Face-Open_Dataset-FFD21E?style=flat)](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration)

**V8.9 A** · L4 / A100 · 1280 × 960 · 25 fps · 25,701 frames · 17:08.04 · [Demo & releases / 演示与发布](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases)

**V8.9 + R2** · [字幕与章节 / Subtitles and chapters](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_Subtitles.ipynb) · [音频修复与混流 / Restore audio](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_V89.ipynb) · [清点与发布 / Handoff and release](docs/HANDOFF.md)

[Original English introduction](#introduction) · [当前进度](#status) · [画质实测](#review) · [工程目录](#project-map) · [交接手册](docs/HANDOFF.md) · [AI Agent 入口](AGENTS.md)

## 🤗 Open Dataset & Downloads · 开放数据集与资源下载

The complete restoration assets are publicly available on Hugging Face.
No registration, access request or personal Google Drive permission is required.

本项目的公开修复资源现已托管于 Hugging Face，无需登录、申请访问权限或联系作者获取 Google Drive 授权。

**[🤗 Explore the Dataset · 浏览完整数据集](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration)**

| Resource · 资源 | Description · 说明 | Download · 下载 |
|---|---|---|
| 🎬 Restored Film | V8.9 + R2 行楷字幕完整版 | [MP4](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/resolve/main/watch/V89_R2_xingkai.mp4?download=true) |
| 🎞️ Silent Master | 无字幕、无声画面母版 | [MP4](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/resolve/main/masters/master-silent.mp4?download=true) |
| 🎵 Restored Audio | R2 无损修复音轨 | [FLAC](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/resolve/main/audio/Baxian_R2_consensus.flac?download=true) |
| 📝 Subtitles | ASS、SRT 字幕及章节 | [Browse](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/tree/main/subtitles) |
| 🎥 Video Chunks | 全部 322 个修复视频分段 | [Browse](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/tree/main/chunks) |
| 📦 Source Materials | 原始视频、LUT、补丁及时间码 | [Browse](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/tree/main/baxian_colab_input) |
| 🎧 Audio Sources | 原始音轨及 R1 修复音轨 | [Browse](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/tree/main/baxian_audio_r1) |
| 🔍 Checksums | SHA-256 文件完整性校验 | [Download](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/resolve/main/SHA256SUMS?download=true) |

### Download All Resources · 一键下载全部公开资源

~~~bash
pip install -U huggingface_hub
hf download KnezZz/baxian-qingshou-restoration --repo-type dataset --local-dir ./Baxian_Resources
~~~

**Dataset revision / 数据集版本**

[`b006ba1d`](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration/tree/b006ba1d868933a4cfddb9eae913d5cd61844299)

Please refer to the dataset card for attribution and licensing information.

各项资源的使用范围及署名要求详见[数据集许可说明](https://huggingface.co/datasets/KnezZz/baxian-qingshou-restoration)。

---

![Overview of All 12 Masters — V4.2 Restoration / 12位先生近景中景全览图](Gemini_校勘与画面/画质修复_人话看图区/00_12位先生近景中景全览图.jpg)

*V4.2 reference gallery · Eleven singers and one sanxian accompanist / V4.2 历史对照图，十一位演唱者与一位三弦伴奏。*

---

<a id="english"></a>

## V8.9 · Restoration notes and handoff

At 04:25.60 the camera is pulling back. Watch the lead singer’s eyes and the outline of the sleeve against the green curtain. A restoration can sharpen a single frame while making a performer’s expression change from one frame to the next. This is why we review the source, the previous render and the candidate at normal speed as well as frame by frame.

| What the project preserves | Current working specification |
|---|---|
| Performance | Eleven singers and one sanxian accompanist. See the full credits below. |
| Timeline | P15, 25,701 frames at 25 fps, 17:08.04, starting at frame 0 |
| Picture | 1280 × 960, 4:3, square pixels, BT.709 limited range. The silent master keeps subtitles separate. |
| Full render · 29 Dec 2026 UTC | 000–082 from V8.5 A and 083–321 from standard V8.9 A. All 322 video files have matching CSV logs. The silent master and the P15 viewing copy are present. [Full inventory](docs/checkpoints/full-321.csv) |
| Sound and captions | R2 consensus is available as a separate viewing copy. [Typeset captions on CPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_Subtitles.ipynb) using the reviewed lyrics and a private font bundle. The MP4 has fixed captions. The MKV retains the video bitstream, R2 FLAC and two selectable subtitle tracks. |

### How the picture and sound are restored

The picture pipeline handles five damaged tape sections on the original timebase. It compares motion in both directions across five frames before reducing noise. FlashVSR processes the whole stage. DAT helps preserve the outlines of distant figures. The face pipeline tracks performers through movement, checks for occlusions and uses HYPIR on aligned crops. The compositor returns the restored faces to the source geometry and applies the color grade.

Standard V8.9 uses 512-pixel face crops for medium shots and close-ups. The optional close-up profile returns to 448 for medium shots and blends toward 512 as each face grows from 68 to 82 pixels wide in the 608-pixel working image. This profile writes to a separate directory. In the inspected crops, framing and lip edges could look clearer while individual hairs, eyelid contours and eye reflections could look exaggerated. The face reference scores are diagnostic. They cannot validate invented detail.

The CPU demo joins existing video streams and pairs them with the corresponding sound from P15. The [audio restoration work](colab/baxian_audio/README.md) tracks the edited R1 and experimental R2 versions separately. Review voice and sanxian at matched loudness, including the muffled passage near 12:45, before choosing a soundtrack.

### Reviewing the finished picture and reproducing a render

- [Export a demo on CPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb) with `START=0` and `END=107` for the [historical demo](docs/checkpoints/demo-107.csv). It requires the input recording and the completed chunks.
- [Resume on a GPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb). In a fresh runtime, run cells 1 → 2 → 3 → 6. Leave all switches off for the documented run. Switching on `CLOSE_FIRST` starts a separate profile at 083 on first use.
- [Prepare a handoff on CPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb). Review the index before sharing it. Keep the recording, identity logs and restricted files with authorized collaborators. See the [handoff guide](docs/HANDOFF.md) and [agent instructions](AGENTS.md).

> **About the original project introduction below**
> The V4.2 timings, RTX 4060 memory figure and local archive size describe the earlier experiments. V8.9 uses a different pipeline. The reported hardware results do not predict the time or memory needed for a new run. The historical quality claims reflect the original review. See the [current shot-by-shot findings](#review) for remaining artifacts.

<a id="introduction"></a>

## Executive Overview

This open-source repository documents the full end-to-end engineering pipeline, restoration scripts, acoustic experiments, textual collation, and SOTA visual benchmarks dedicated to rescuing a rare 1987 live recording of ***The Eight Immortals Celebrate Longevity* (*Ba Xian Qing Shou*, 《八仙庆寿》)**—a landmark ensemble performance of Beijing **Danxian** (单弦) and **Chaqu** (岔曲) featuring twelve legendary masters.

* **Archival Source**: 1987 Live Ensemble Danxian *The Eight Immortals Celebrate Longevity* (Performers: Wang Furen, Zhang Xuekai, Li Ji'an, He Jianfeng, Cheng Xuewen, Pang Guisheng, Gao Yin, Gao Jialan, Hu Yumin, Gu Linduo, Li Zhongshan; *Sanxian* accompaniment: Liu Baoguang).
* **Unified Master Timeline**: Origin `0.000000 s`, total duration `17:08.04` (`1028.04 s`), frame rate `25 fps`, total `25,701` frames, `4:3` aspect ratio (`1280×960`, `SAR 1:1`, `BT.709 TV`).

---

<a id="heritage"></a>

## 🎭 Why Danxian Matters to Humanity

**Danxian** (单弦, *Paiziqu*) and its foundational vocal genre **Chaqu** (岔曲) represent a pinnacle of Northern Chinese narrative singing and a recognized National Intangible Cultural Heritage. Interweaving classical poetic meter, the intricate phonology of traditional Beijing dialect, and live *Sanxian* (three-stringed lute) and *Bajiaogu* (octagonal drum) accompaniment, Danxian captures centuries of urban history, literary allusion, and improvisational theater in a uniquely compact musical form.

From a global perspective, Danxian is far more than a regional art—it is a **living fossil of human oral literature and acoustic diversity**. Across the world, irreplaceable analog recordings of endangered folk traditions are silently decaying on aging magnetic tapes while their master practitioners pass into history. This 1987 ensemble recording unites a constellation of master artists whose vocal nuance and stage craft can never be recreated. Restoring it is not merely an act of nostalgia; it is an urgent intervention to preserve an irreplaceable branch of humanity's shared cultural and linguistic genome.

---

<a id="v42"></a>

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

<details>
<summary>Original Colab roadmap before the V8.9 notebooks shipped</summary>

### 1. Roadmap Toward Google Colab & Distributed GPU Compute
* **Google Colab**. The full V8.9 A picture run is complete. The video runner checks for at least 20 GB of total GPU memory before rendering. Use an L4 or A100 for rendering. Cell 7 and the handoff notebook can run on CPU.
* **Unlocking Heavier SOTA Models**: While the current V4.2 pipeline (`HYPIR-SD2`) runs efficiently on a consumer RTX 4060 (`4.5 GB VRAM`), migrating to cloud GPUs and high-VRAM workstations will allow full-length evaluation and rendering using heavier temporal diffusion and restoration models (such as `SeedVR2-7B-SHARP` and next-generation video foundation models) without VRAM bottlenecks.

</details>

---

<a id="简体中文"></a>

## 1987 年北京单弦群曲《八仙庆寿》全流程数字修复工程

> **底本信息**：1987 年实况单弦群曲《八仙庆寿》（王辅仁、章学楷、李吉安、何剑峰、程学文、庞贵生、高吟、高家兰、胡玉民、谷麟铎、李仲山，三弦伴奏刘宝光）。
>
> **母版统一时间轴**：起点 `0.000000 s`，总时长 `17:08.04`（`1028.04 s`），帧率 `25 fps`，总计 `25,701` 帧，画面 `4:3`（`1280×960`，`SAR 1:1`，`BT.709 TV`）。

修复这场演出时，全景要让观众看清台上十多位演员的身段，近景要保住领唱者的神情。镜头拉远后，原片有时只给一张脸留下二三十个像素的宽度。放大能让观众看见更多细节，也可能凭空多出一条眼线、几根白发，甚至改变演员唱词时的神情。

这个项目以 P15 录像为时间基准，将画面修复、唱腔与三弦听校、唱词校勘、字幕制作分开保存。**先保住人的动作、表情和声音，再决定可以多清楚。** 近景看眼神、口型和年龄感，中景看自然程度，远景看服饰、身段、遮挡与幕布轮廓。

<a id="status"></a>

## 现在可以看到什么

**V8.9 A 全片已完成画面计算。** 2026 年 12 月 29 日（UTC）最后一段和两份成片已写入 Drive。另已完成 R2 音轨及独立观看版，发布前还需复核字幕、声画和授权。正式发布以 [Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) 为准。

| 项目 | 已核对的状态 |
|---|---|
| 完整时间轴 | 25 fps，25,701 帧，17:08.04，4∶3，目标输出 1280 × 960。编号从 0 开始 |
| 已保存 | 000–321 共 322 段，视频合计 2,469,261,796 字节，另有 322 份同号 CSV。最后一段 21 帧 |
| 版本来源 | 000–082 沿用 V8.5 A。083–321 来自 V8.9 A 原版全 512，本次未启用近景优先 |
| 两份成片 | 无声画面母版 2,468,989,061 字节，原声观看版 2,486,360,956 字节。原声版保留 P15 音轨作对照 |
| R2 观看版 | 2,494,393,168 字节，音频为 R2 consensus 的 AAC 192 kb/s 版本。Drive 文件摘要与混流报告一致 |
| 验证范围 | [清点表](docs/checkpoints/full-321.csv)与[运行快照](docs/checkpoints/full-321.json)核对了文件名、大小和进度。Cell 7 检查成片，交接工具检查分段并生成 SHA-256，仍需人工审听和审看 |

| 要做的事 | 入口 | 是否需要 GPU |
|---|---|---|
| 看公开 Demo 或下载说明 | [Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) · [发布与授权说明](docs/HANDOFF.md) | 否 |
| 用自己已有的分段导出 Demo | [打开 CPU 合并笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb) | 否 |
| 按文件编号交给下一位维护者 | [生成交接包](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb) · [校验脚本](colab/handoff.py) | 否 |
| 继续修复画面 | [打开 V8.9](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) · [操作说明](colab/README.md) | L4 或 A100 |
| 从零制作 V8.5 A 前缀 | [V8.5 笔记本](colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb) · [历史设计记录](colab/README_V8_MEGA_COOK_A100终极方案.md) | 是 |
| 复核已有两份成片 | [V8.9 笔记本](colab/Baxian_Qingshou_V89_MegaCook.ipynb)单独运行 Cell 7 | 否 |
| 处理 P15、R1 并配到 V8.9 母版 | [一键修复与混流](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_V89.ipynb) · [音频工程](colab/baxian_audio/README.md) | 初次训练用 GPU。已有 R2 可用 CPU 混流 |
| 给 R2 成片加字幕 | [制作行楷发布版和双字幕收藏版](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_Subtitles.ipynb) · [字幕包说明](colab/README.md#subtitles) | CPU |
| 听校、对词或审片 | [字幕与校勘](Gemini_校勘与画面/字幕/) · [历史画廊](Gemini_校勘与画面/画质修复_人话看图区/) · [贡献指南](CONTRIBUTING.md) | 否 |

> 仅克隆 GitHub 不会取得完整源片、全部权重或 Drive 中的渲染结果。缺少材料时，请先读[接手所需文件](docs/HANDOFF.md)。没有原片也可以审查公开资料、运行无权重测试、提交文档或代码修正。

## 先验收，缺段时再续跑

已有这两份成片时，用新版视频笔记本的 **Cell 7** 单独验片。音频修复也不需要运行视频 Cell 6。只有在重建工程或清点发现缺段时才需要以下步骤。

1. **找到原来的 Drive。** 确认先前任务已停。新运行时按 Cell 1 → 2 → 3 → 6。若原环境仍在且输入、权重、挂载都就绪，只运行 Cell 6。
2. **续接原版时，Cell 6 所有选项关闭。** 日志应显示全片、原版全 512、`runs_v89/flashvsr4x_hypir512`。`PREVIEW_ONLY` 会在几段试片后退出。`CLOSE_FIRST` 会用独立目录，首次从 083 重做。
3. **让程序找第一处缺口。** 前 83 段在 V8.5 A 中核对，复制后记录摘要。后续分段按视频帧数和日志验证。输出先在本地编码，再复制到 Drive。只存了一半的文件不作完成依据。
4. **读对进度。** `321` 是最后的文件编号，显示进度时它是第 322 段。`progress.json` 记录最近一次任务，试片 ETA 只算试片，换卡后用本轮平均速度重新估算。断线会失去临时环境，已同步的 Drive 文件可继续使用。

### 用已完成的画面导出 Demo

CPU 笔记本默认从 000 连续读取到第一处缺段。固定 `START=0`、`END=107` 可复现早期 Demo 的 5 分 45.60 秒。只看换版后的部分用 `83–107`，正好 80 秒。程序直接复制视频流，按帧号在原片上定位音频并编码为 AAC，校验帧数和时长后另存到 `demos/`。**观看版配的是原片声音。** R2 候选观看版由音频笔记本另存，字幕单独交付。

## 画面怎样修复

```mermaid
flowchart LR
  P["P15 + 损伤表 + 5 份补丁"] --> T["25 fps 时间轴与损伤处理"]
  T --> D["5 帧运动补偿降噪"]
  D --> B["FlashVSR 全画面"]
  D --> F["检测、跨帧跟踪与对齐"]
  F --> W["小脸与远景 DAT"]
  F --> H["中近景 HYPIR"]
  B --> M["遮挡、轮廓与色彩合成"]
  W --> M
  H --> M
  M --> C["80 帧 MP4 + 逐帧日志"]
  C --> R["无字幕画面母版"]
  C --> V["Demo + 原片声音"]
```

### 1. 把时码、磁带损伤和声音放在同一条时间轴上

每个完整分段占 3.2 秒。第 `i` 段覆盖 `[80i, min(80i+80, 25701))`，最后的 `321` 只有 21 帧。禁止把尾段补成 80 帧。首帧按 0 计，听校、口型、字幕和补帧都用同一套编号。

输入准备使用[品红条候选表](八仙庆寿_P15_顶部品红条候选时码.csv)、裁边与色度校正、五处 YUV 补丁。工作区宽 608 像素。五处损伤为 **336–350、3118、19644、21866、23269–23286**。第五处专门拆开处理，保留 23270，清理 23277–23286 的水平磁迹，补 23269 和 23271–23276。RIFE 不可用时须记录备用插帧路径并复核动作。

### 2. 先处理整幅舞台，再决定哪里值得补细节

- **时域降噪**用中心帧前后各两帧，以双向光流的一致性判断邻帧是否可信。错位或刚被遮挡的区域不宜直接平均。随后处理散点和过亮区域。
- **全画面**走 FlashVSR v1.1。分块推理时带上下文，最后只交付本段有效帧。模型名中的 4× 指内部超分路线，最终交付规格固定为 1280 × 960。
- **远景**根据连续帧中人脸的像素宽度控制 4xNomos8kDAT 的参与程度。小脸区域逐渐交给 HYPIR。衣服与绿幕交界还会参考源图结构，抑制轮廓错位和过度磨平。远景含 DAT 计算，人数少也可能耗时。

### 3. 让同一张脸在运动中保持一致

检测后使用运动补偿和全局匹配建立轨迹，配合 ParseNet、68 点和遮挡检查，尽量避免快速摇镜时换人或遮挡时把脸贴到衣袖上。分段两侧尽可能带入 8 帧人脸上下文。对齐后用 SD 2.1 + HYPIR，借助光流在潜空间双向平滑，再把低频色彩、五官结构和原片对齐。

| 选项 | 人脸生成 | 适用场景 |
|---|---|---|
| 原版 V8.9 A | 中近景统一用 512。脸宽约 22–32 像素时逐渐增加人脸处理权重 | 保持已有前段与已完成的全片一致 |
| 近景优先 | 中景恢复 V8.5 A 的 448 生成、提示词和较高的源片贡献。对每条轨迹平滑脸宽，在 68–82 像素之间过渡到 512。关闭最后的额外眼部增强 | 中景眼线、瞳光或发丝过强时，独立比较并审片 |

这里的宽度都按 608 像素工作画面计算。ArcFace 将结果与源片及参考库比对，写入诊断日志。照片年代、灯光和姿态都会改变分数。**这些分数不能证明身份或细节真实。** 暗部、侧脸、闭眼、嘴形和眼镜要回到原片及相邻帧判断。

### 4. 合成、封装与交付

按脸部遮挡顺序将修复结果反投影，保护衣领、眼镜和绿幕边缘，再应用 LUT 与颗粒。083 起的前 25 帧逐渐改变部分合成权重，避免直接叠化相邻时刻造成双影。完整任务合并后保存无声画面母版和原声观看版。Cell 7 检查规格、五处损伤、切换点和尾帧。

<a id="review"></a>

## 实际效果与仍需解决的问题

下表区分成片抽看与人脸模块对照。没有无损同机位真值，不能把生成纹理认作历史事实。

| 精确位置 | 已观察到的效果 | 接手后如何复核 |
|---|---|---|
| 082 → 083，04:25.60 | 抽查接缝两侧连续帧，未见明显跳色。中央人物拉远时仍有重影 | 原速循环接缝前后各 1 秒，盯住脸侧、袖口和幕布竖褶 |
| 089，04:44.80 起 | 舞台大全景中，有脸部泛白、衣纹被抹平和边缘拖影风险 | 用原片同帧确认人物外形，避免以小脸锐度作为通过条件 |
| 094，05:00.80 起 | 放大的人脸对照中，512 版眼睑与唇线更清楚，也出现原片难以证实的亮发丝和眼线 | 对比原片、原版和近景优先版，重点看眨眼、神情与发际线 |
| 095、098 | 模块测试中，095 仍模糊，098 镜框和发丝较清楚。收敛中景增强也会损失部分镜框细节 | 每次改动同时看这两段，检查改善一段是否损伤另一段 |
| 约 12:45、15:31 | 前者是音频偏闷听校点，后者是第五处画面损伤 | 在全片对照 P15、R1 与 R2 听校，逐帧检查雪花区，保留时间点和原片对照 |

### 运行记录

| 硬件与样本 | 本次测得 | 解读 |
|---|---|---|
| A100 80GB，V8.9 原版试片 083 | 80 帧用时 301.76 秒，峰值显存日志 39.6 GB，66 帧被判为远景 | 含首段开销 |
| L4，原版全片任务截至 107 | 本次新渲染 1,760 帧，平均 5.8621 秒/帧。107 单段用时 578.61 秒，其中 DAT 用时 353.76 秒 | 该段 80 帧均为远景，DAT 约占 61% |
| L4，最后一次续跑 307–321 | 1,141 帧，平均 6.0681 秒/帧。`last_chunk=321`，`remaining_in_range=0` | 此次只计最后 15 段，不含最后封装 |

各组记录的镜头与工作量不同，不能据此计算两张卡的速度比，也不能由卡型推断身份还原质量。视频入口按总显存 20 GB 做保守预检，T4 会在加载权重前停止。达到预检线仍可能因可用显存不足失败。推理期间程序会尝试减少批量、缩短时序窗口或改用更小的块，复现实验请保留实际窗口和布局。

## 声音与唱词

[音频路线](colab/baxian_audio/README.md)保留 P15、R1 和 R2 候选的区别。先听开头的低频轰鸣、唱腔起音与三弦拨弦，再在相同响度下比较去削波和高频修复，尤其检查 12:45 段落。R2 为候选母带，44.1 kHz、24 位、双声道，每声道 45,336,564 个采样。模拟损伤验证分数不能替代实际听感。

打开[完整音频笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_V89.ipynb)，选 L4，保留 `AUTO / MEGA / consensus` 后全部运行。它复用音频断点，输出等响盲听、FLAC、报告及独立的 R2 候选观看版。混流直接复制视频流，逐一核对时间轴、压缩视频数据和输出文件摘要。原声观看版保留作对照。

[字幕与唱词校勘](Gemini_校勘与画面/字幕/)保留双字体 ASS、SRT、统一时间表和校勘记录。修订唱词请写明时间码、所据音节和异文来源。导出前核对 14 次进场与全角正体“（合）”，保留无字幕母版以供重新排版。

[字幕成片笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_Subtitles.ipynb)保留 167 条唱词、12 位演职人员报幕、14 次领唱提示和 41 条器乐标记。曲牌按时间表单列，片头与 12 段曲牌可按章节跳转。行楷版使用暖白领唱、淡金合唱，曲牌和“（合）”用汇文明朝正体。字幕生成与封装请见[版式脚本](colab/style_subtitles.py)和[封装脚本](colab/mux_subtitles.py)。

## 从哪里读代码

| 文件 | 负责的工作 |
|---|---|
| [render_v89.py](colab/render_v89.py) · [render_v85.py](colab/render_v85.py) | 路径、保护前缀、分段续跑、试片隔离和原声封装 |
| [v80_megacook_a100_titan.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v80_megacook_a100_titan.py) | V8.9 共用主引擎。按 `--v89` 和 `--close-first` 查分支 |
| [v70_video_cinema_sota.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v70_video_cinema_sota.py) | 光流降噪、检测关联、语义解析和编码辅助 |
| [v89_quality.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_quality.py) · [v89_runtime.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_runtime.py) | 景别过渡、眼口与轮廓保护、分块窗口和合成 |
| [交接工具](colab/handoff.py) · [回归测试](colab/tests/) | 分离索引和受限材料、核验哈希、检查续跑与边界 |
| [交接任务包](Gemini_交接/) · [历史工程总入口](Gemini_校勘与画面/00_从这里看起_总入口.md) | 原有任务、校勘历史、旧版本和目录说明 |

维护者先看 [AGENTS.md](AGENTS.md)、[机器可读快照](docs/checkpoints/full-321.json) 和 [贡献流程](CONTRIBUTING.md)。[工程目录地图](#project-map)列出了历次交付。完整历史记录可在[前一版 README](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/dfa91e452235cdea6274088ee2eea4ae2928100a/README.md) 查阅。未经核对不要重命名老工程目录。

<a id="project-map"></a>

## 全项目目录地图

**早期工程规模**　从 2026 年 12 月 16 日开始的本地实验，曾统计到 83.1 GB（89,307,103,075 字节），共 52,137 个文件、5,696 个目录。统计包含中间结果、模型缓存和各阶段试验，本次全片与分段的大小单独列在[交接快照](#status)中。

旧工程沿用原目录名。[工程整理注意点](给GPT的工程整理必读注意点.md)说明哪些文件被脚本或交接记录引用。以下各阶段从最初的方案评审排到 V4.2，当前 V8.9 入口见[上方操作表](#status)。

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
- [`进场提示版/`](进场提示版/) — 早期音频与字幕的基准底版（含 `进场时刻.csv`、外挂双 ASS/SRT 底稿与无损音频对齐基线）

### 阶段 4：Gemini 交接任务包
- [`Gemini_交接/`](Gemini_交接/) — 完整任务书 [`00_给Gemini的任务.md`](Gemini_交接/00_给Gemini的任务.md)、[`01_文件路由.md`](Gemini_交接/01_文件路由.md)、[`routes.json`](Gemini_交接/routes.json)、底稿与 12:45 听校说明

### 阶段 5：Gemini 校勘、字幕与 V4.2 画质修复
- [`Gemini_校勘与画面/00_从这里看起_总入口.md`](Gemini_校勘与画面/00_从这里看起_总入口.md) — 交付区人话总入口
- [`Gemini_校勘与画面/字幕/`](Gemini_校勘与画面/字幕/) — **已验收锁定**：
  - `八仙庆寿 · 行楷.ass` / `八仙庆寿 · 汇文明朝.ass`（272 Dialogue，全角正体`（合）`，14 次进场，两处用户锁定词已改）
  - `八仙庆寿 · 唱词.srt`、`统一时间表.csv`、`校勘表.csv`、`校勘说明.md`
  - `12分45秒听记与事件标记.md`、`12分45秒事件表.csv`（供 Codex 做 12:45 原带偏闷段动态高频补偿）
  - `渲染抽检/`（12 张无字底版实烧双字体 QA 截图）
- [`Gemini_校勘与画面/画质修复_人话看图区/`](Gemini_校勘与画面/画质修复_人话看图区/) — **V4.2 历史画质审片画廊**：
  - `00_看图指南与方案说明.md` — V4.2 技术升级人话说明
  - `00_12位先生近景中景全览图.jpg` — 12 位表演者近景/中景一图总览
  - `01_全部近景与中景_12位先生全览/` — 17 张 `1280×960` 无黑边完整单图（覆盖全部 12 位先生 + 李仲山双特写 + 全景衣服纹理版 + 2 处雪花区防回退）
  - `02_三方同框对比图_原片vs旧版vs终极版/` — 6 张三联对照图 + 1:1 局部放大条
  - `04_给GPT的画面核查Prompt.md` — 专给 GPT 核查画面的挑刺 Prompt
- [`Gemini_校勘与画面/画面/`](Gemini_校勘与画面/画面/) — 第一轮保守传统 C2 绿幕修复报告、实测指标与可复现脚本
- [`Gemini_校勘与画面/画面_Zerg竞赛/`](Gemini_校勘与画面/画面_Zerg竞赛/) — 2025–2026 SOTA 模型竞赛（HYPIR-SD2、FlashVSR-v1.1、SeedVR2-3B/7B-SHARP、ReF-LDM、4xNomos8kDAT）全部原创实验与生产脚本及 65³ 亮绿幕 LUT

## 公开资源与使用范围

项目原创代码的许可见 [LICENSE](LICENSE)。演出、录音录像、人物资料、字体和第三方模型各有来源，请分别确认使用、复制和分发范围。发布 Demo 与公开可重建全片的全部分段是两件事。人脸特征、匹配日志和私有链接需要单独审查。请通过 [Issues](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/issues) 说明希望参与的工作，不要公开粘贴账号、密钥、私人联系方式或未授权素材。
