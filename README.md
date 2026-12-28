# 1987 年北京单弦群曲《八仙庆寿》数字修复

**The Eight Immortals Celebrate Longevity · Beijing Danxian**　[English](#english) · [演示与发布](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) · [交接手册](docs/HANDOFF.md) · [AI Agent 入口](AGENTS.md)

这台演出的难处，在于全景要看清台上十多位演员的身段，近景又要看清领唱者的神情。镜头拉远后，原片有时只给一张脸留下二三十个像素的宽度。放大能让观众看见更多细节，也可能凭空多出一条眼线、几根白发，甚至改变演员唱词时的神情。

这个项目以 P15 录像为时间基准，将画面修复、唱腔与三弦听校、唱词校勘、字幕制作分开保存。**先保住人的动作、表情和声音，再决定可以多清楚。** 近景看眼神、口型和年龄感，中景看自然程度，远景看服饰、身段、遮挡与幕布轮廓。

**演唱**　王辅仁、章学楷、李吉安、何剑峰、程学文、庞贵生、高吟、高家兰、胡玉民、谷麟铎、李仲山。**三弦伴奏**　刘宝光。署名沿用本项目的底本记录。

## 现在可以看到什么

**Demo 准备中。** [公开发布页](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases)用于放置通过审查的演示与版本说明。下表是 2026-12-28 的交接快照。以后接手时应重新扫描文件，勿把这个数字当成实时进度。

| 项目 | 已核对的状态 |
|---|---|
| 完整时间轴 | 25 fps，25,701 帧，17:08.04，4∶3，目标输出 1280 × 960。编号从 0 开始 |
| 已保存 | 000–107 共 108 段，8,640 帧，00:00.00–05:45.60，约占全片 33.6%。视频共 835,307,392 字节，另有 108 份同名 CSV |
| 版本来源 | 000–082 沿用 V8.5 A。083–107 来自 V8.9 A 原版。近景优先是后续可选方案，本批没有启用 |
| 下一段 | 当上述文件均通过检查时，从 108 开始，帧 8640。余 214 段、17,061 帧 |
| 验证范围 | [逐段目录清单](docs/checkpoints/demo-107.csv)来自 Drive 文件名及字节数。已抽查画面和接缝。仍需打包校验、逐段审看和全片验收 |

| 要做的事 | 入口 | 是否需要 GPU |
|---|---|---|
| 看公开 Demo 或下载说明 | [Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) · [发布与授权说明](docs/HANDOFF.md) | 否 |
| 用自己已有的分段导出 Demo | [打开 CPU 合并笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb) | 否 |
| 按文件编号交给下一位维护者 | [生成交接包](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb) · [校验脚本](colab/handoff.py) | 否 |
| 继续修复画面 | [打开 V8.9](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) · [操作说明](colab/README.md) | L4 或 A100 |
| 从零制作 V8.5 A 前缀 | [V8.5 笔记本](colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb) · [历史设计记录](colab/README_V8_MEGA_COOK_A100终极方案.md) | 是 |
| 继续音频修复 | [音频工程](colab/baxian_audio/README.md) · [当前主分支笔记本](colab/baxian_audio/Baxian_Audio_MEGA_GPU.ipynb) | 训练需要 |
| 听校、对词或审片 | [字幕与校勘](Gemini_校勘与画面/字幕/) · [历史画廊](Gemini_校勘与画面/画质修复_人话看图区/) · [贡献指南](CONTRIBUTING.md) | 否 |

> 仅克隆 GitHub 不会取得完整源片、全部权重或 Drive 中的渲染结果。缺少材料时，请先读[接手所需文件](docs/HANDOFF.md)。没有原片也可以审查公开资料、运行无权重测试、提交文档或代码修正。

## 从断连处接着做

1. **找到原来的 Drive。** 确认先前任务已停。新运行时按 Cell 1 → 2 → 3 → 6。若原环境仍在且输入、权重、挂载都就绪，只运行 Cell 6。
2. **续接上述 Demo 时，Cell 6 所有选项关闭。** 日志应显示全片、原版全 512、`runs_v89/flashvsr4x_hypir512`。`PREVIEW_ONLY` 会在几段试片后退出。`CLOSE_FIRST` 会用独立目录，首次从 083 重做。
3. **让程序找第一处缺口。** 前 83 段在 V8.5 A 中核对，复制后记录摘要。后续分段按视频帧数和日志验证。输出先在本地编码，再复制到 Drive。只存了一半的文件不作完成依据。
4. **读对进度。** `107` 是文件编号，显示进度时它是第 108 段。`progress.json` 记录最近一次任务，试片 ETA 只算试片，换卡后用本轮平均速度重新估算。断线会失去临时环境，已同步的 Drive 文件可继续使用。

### 用已完成的画面导出 Demo

CPU 笔记本默认从 000 连续读取到第一处缺段。固定 `START=0`、`END=107` 可输出这次的 5 分 45.60 秒。只看换版后的部分用 `83–107`，正好 80 秒。程序直接复制视频流，按帧号在原片上定位音频并编码为 AAC，校验帧数和时长后另存到 `demos/`。**观看版配的是原片声音。** 精修音轨与字幕需要单独混流和验收。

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
| 原版 V8.9 A | 中近景统一用 512。脸宽约 22–32 像素时逐渐增加人脸处理权重 | 保持已有前段与正在渲染的全片一致 |
| 近景优先 | 中景恢复 V8.5 A 的 448 生成、提示词和较高的源片贡献。对每条轨迹平滑脸宽，在 68–82 像素之间过渡到 512。关闭最后的额外眼部增强 | 中景眼线、瞳光或发丝过强时，独立比较并审片 |

这里的宽度都按 608 像素工作画面计算。ArcFace 将结果与源片及参考库比对，写入诊断日志。照片年代、灯光和姿态都会改变分数。**这些分数不能证明身份或细节真实。** 暗部、侧脸、闭眼、嘴形和眼镜要回到原片及相邻帧判断。

### 4. 合成、封装与交付

按脸部遮挡顺序将修复结果反投影，保护衣领、眼镜和绿幕边缘，再应用 LUT 与颗粒。083 起的前 25 帧逐渐改变部分合成权重，避免直接叠化相邻时刻造成双影。完整任务合并后保存无声画面母版和原声观看版。Cell 7 检查规格、五处损伤、切换点和尾帧。

## 实际效果与仍需解决的问题

下表区分成片抽看与人脸模块对照。没有无损同机位真值，不能把生成纹理认作历史事实。

| 精确位置 | 已观察到的效果 | 接手后如何复核 |
|---|---|---|
| 082 → 083，04:25.60 | 抽查接缝两侧连续帧，未见明显跳色。中央人物拉远时仍有重影 | 原速循环接缝前后各 1 秒，盯住脸侧、袖口和幕布竖褶 |
| 089，04:44.80 起 | 舞台大全景中，有脸部泛白、衣纹被抹平和边缘拖影风险 | 用原片同帧确认人物外形，避免以小脸锐度作为通过条件 |
| 094，05:00.80 起 | 放大的人脸对照中，512 版眼睑与唇线更清楚，也出现原片难以证实的亮发丝和眼线 | 对比原片、原版和近景优先版，重点看眨眼、神情与发际线 |
| 095、098 | 模块测试中，095 仍模糊，098 镜框和发丝较清楚。收敛中景增强也会损失部分镜框细节 | 每次改动同时看这两段，检查改善一段是否损伤另一段 |
| 约 12:45、15:31 | 前者是音频偏闷听校点，后者是第五处画面损伤，均超出当前 Demo | 全片阶段分别听校和逐帧检查，不据当前 Demo 宣称已解决 |

<details>
<summary>历史对照图 · V4.2 基线，非 V8.9 成片</summary>

![早期 12 位演职人员局部对照](Gemini_校勘与画面/画质修复_人话看图区/00_12位先生近景中景全览图.jpg)

</details>

### 运行记录

| 硬件与样本 | 本次测得 | 解读 |
|---|---|---|
| A100 80GB，V8.9 原版试片 083 | 80 帧用时 301.76 秒，峰值显存日志 39.6 GB，66 帧被判为远景 | 含首段开销 |
| L4，原版全片任务截至 107 | 本次新渲染 1,760 帧，平均 5.8621 秒/帧。107 单段用时 578.61 秒，其中 DAT 用时 353.76 秒 | 该段 80 帧均为远景，DAT 约占 61% |

两组记录的镜头与工作量不同，不能据此计算两张卡的速度比，也不能由卡型推断身份还原质量。出现显存不足时程序会尝试减少批量、缩短时序窗口或改用更小的块，复现实验请保留实际窗口和布局。

## 声音与唱词

[音频路线](colab/baxian_audio/README.md)保留 P15、R1 和 R2 候选的区别。先听开头的低频轰鸣、唱腔起音与三弦拨弦，再在相同响度下比较去削波和高频修复，尤其检查 12:45 段落。R2 为候选母带，44.1 kHz、24 位、双声道，每声道 45,336,564 个采样。模拟损伤验证分数不能替代实际听感。

[字幕与唱词校勘](Gemini_校勘与画面/字幕/)保留双字体 ASS、SRT、统一时间表和校勘记录。修订唱词请写明时间码、所据音节和异文来源。导出前核对 14 次进场与全角正体“（合）”，保留无字幕母版以供重新排版。

## 从哪里读代码

| 文件 | 负责的工作 |
|---|---|
| [render_v89.py](colab/render_v89.py) · [render_v85.py](colab/render_v85.py) | 路径、保护前缀、分段续跑、试片隔离和原声封装 |
| [v80_megacook_a100_titan.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v80_megacook_a100_titan.py) | V8.9 共用主引擎。按 `--v89` 和 `--close-first` 查分支 |
| [v70_video_cinema_sota.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v70_video_cinema_sota.py) | 光流降噪、检测关联、语义解析和编码辅助 |
| [v89_quality.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_quality.py) · [v89_runtime.py](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_runtime.py) | 景别过渡、眼口与轮廓保护、分块窗口和合成 |
| [交接工具](colab/handoff.py) · [回归测试](colab/tests/) | 分离索引和受限材料、核验哈希、检查续跑与边界 |
| [交接任务包](Gemini_交接/) · [历史工程总入口](Gemini_校勘与画面/00_从这里看起_总入口.md) | 原有任务、校勘历史、旧版本和目录说明 |

维护者先看 [AGENTS.md](AGENTS.md)、[机器可读快照](docs/checkpoints/demo-107.json) 和 [贡献流程](CONTRIBUTING.md)。历史五阶段目录地图与英文技术沿革可在[前一版 README](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/dfa91e452235cdea6274088ee2eea4ae2928100a/README.md) 查阅。未经核对不要重命名老工程目录。

## 公开资源与使用范围

项目原创代码的许可见 [LICENSE](LICENSE)。演出、录音录像、人物资料、字体和第三方模型各有来源，请分别确认使用、复制和分发范围。发布 Demo 与公开可重建全片的全部分段是两件事。人脸特征、匹配日志和私有链接需要单独审查。请通过 [Issues](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/issues) 说明希望参与的工作，不要公开粘贴账号、密钥、私人联系方式或未授权素材。

<a id="english"></a>

## English

This project restores a 1987 Beijing Danxian ensemble performance from a single archival recording. The reference timeline is 25,701 frames at 25 fps. The working demo covers chunks 000–107, ending at 05:45.60. Those files were inventoried, not accepted as a finished master. The public demo and any cleared material will be linked from [Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases).

Start with the [handoff guide](docs/HANDOFF.md). The GPU notebook needs the P15 input package and the V8.5 A prefix. Leave every switch off to resume the standard V8.9 render. The optional close-up profile starts a separate run at chunk 083. The CPU demo notebook joins existing chunks without re-encoding the picture and uses the original recording for audio. Please report artifacts with a version, chunk number, frame range and source comparison. Generated facial detail needs human review.
