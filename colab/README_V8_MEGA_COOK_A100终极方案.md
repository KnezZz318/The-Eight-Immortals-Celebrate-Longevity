# 1987《八仙庆寿》MEGA COOK · V8.5 运行说明与 V8.0 设计记录

> **核心引擎**：`Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v80_megacook_a100_titan.py`  
> **一键 Colab Notebook**：`colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb`  
> **GitHub 打开直达链接**：`https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb`

---

## 一、V7.0 实测复盘：为什么那 3 处让你不满意，以及 V8.0 如何 100 倍根治

| 你刚才指出的 V7.0 问题 | 实测查明的真正根因 | V8.0 MEGA-COOK 根治方案 |
| :--- | :--- | :--- |
| **1. 李仲山眼睛和嘴很奇怪（+ 右颊黄斑）** | ① `KEEP` 使用 1024 词表离散 FFHQ 码本，强行把中国老先生唱腔口型吸附出西方假白牙、怪异斜眼和嘴角暗沟；<br>② `4xNomos8kDAT` 把原片 `f23395` 嘴角旁的 VHS 白噪点锐化成黑色暗钩；<br>③ 未按张眼度门控的眼神亮点打在了半眯眼皮上，全局 LAB 拉伸造成右颊色块。 | ① **永久删除 `KEEP` VQGAN 码本！**<br>② 换装**无码本连续扩散**：**`HYPIR-512 Temporal`**（你亲自点赞的「李吉安 `对比04` & 李仲山 `对比05`」同源 35mm 引擎 + 双向光流隐空间防闪）与 **`SVFR-3D`**（CVPR 2025 3D Stable Video Diffusion + 内置 Glint360k 身份锁）同台打擂！<br>③ 改用**零振铃去噪 Lanczos4** 喂入对齐框 + **高光黄斑色度滚降** + **脸宽自适应拉普拉斯无缝融合** + **EAR>0.24 张眼门控眼神**。 |
| **2. 15:31 雪花区 5 过渡仍然怪异** | 过去所有版本都把 `f23269–23286`（18 帧 / 0.72 秒）整段扔掉强行补帧！但逐帧核查原带后发现：**`f23270` 原本就 100% 完好**，**`f23277–23286`（连续 10 帧）只是叠加了 1–2% 横向白色磁迹线，底下的李仲山和刘宝光完全真实清晰！** | 保留真实 `f23270` + 用**两遍运动补偿方向性磁迹清洗**保留全部 10 帧真实 `f23277–23286`，RIFE 只需补 **`f23269`（1 帧 = 0.04s）** 和 **`f23271–23276`（6 帧 = 0.24s，比 V7.0 缩短 3 倍）**，保住 100% 真实唱腔口型与自然过渡！ |
| **3. 程学文白衣中景“没啥区别呀”** | ① V7.0 `FlashVSR` 仅跑 2× 而非原生 4× 满血分辨率；<br>② 中景人脸原片极糊（40px 宽），V7.0 的 `id_gate` 直接拿高清脸和极糊原片算 ArcFace，把 70%–100% 修复成果误杀回模糊原片；<br>③ `embeddings.npz` 此前被 `.gitignore` 忽略，导致 Colab 侧 `1987Bank=0`。 | ① 全画面引擎升级为 **50 亿参数 3D 视频大模型 `DOVE-5B`（NeurIPS 2025 · CogVideoX1.5-5B，比 FlashVSR 大近 4 倍）** 与 **原生 4× 4K 超采样 `FlashVSR-v1.1 FULL`（`2432×1824 → 1280×960`）**！<br>② 全片所有非远景中近景人脸（`fw ≥ 26px @608`）全部独立裁切为 **`512×512` 满分辨近景轨**，彻底拉齐到「李吉安 `对比04` / 李仲山 `对比05`」的 35mm 标准！<br>③ 改为**同尺度模糊结构相关性 + 12 位先生 `1987Bank` 清晰对清晰审计**，绝不误杀中景清晰度！ |

---

## 二、上传方案（0 重传！沿用你已传好的 147.3 MB 原料包）

- 你已经在 Google Drive 根目录传好了 **`MyDrive/baxian_colab_input/`**（147.3 MB），**V8.0 直接复用，1 字节都不用重传！**
- 全部 ~18 GB 顶级大模型权重（`DOVE-5B`、`HYPIR-SD2`、`SVFR-3D`、`FlashVSR-v1.1`、`ParseNet`、`RIFE`、`4xNomos8kDAT`、`buffalo_l`）由 **Colab A100 机房内网高速直拉，0 消耗你的本地流量**！

---

## 三、V8.5 在 L4 或 A100 上运行

[打开最新版 Colab](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V80_MegaCook_A100_Titan.ipynb)。保留文件名中的 V80 和原输出目录，兼容已有试片。

**直接出全片** 运行 Cell 1 → 2 → 3 → 6，完成后用 7 检查。4A、4B 和 5 均可跳过。默认 A 组，保留 HYPIR 的细节和锐度。

已经用旧版准备好模型的运行时，确认没有其他渲染正在运行，再新建一格执行下方命令。末尾的 A 可以换为 B、C 或 D。续跑同一全片时保持原组。

```python
!git -C /content/baxian pull --ff-only origin main && python -u /content/baxian/colab/render_v85.py A
```

1. **Cell 1–3** 挂载 Drive，验证 FlashVSR 与 SVFR 往返导入，准备模型。A–D 共用 FlashVSR 4×，默认跳过 DOVE 下载。
2. **Cell 4A** 对照三段各 60 帧的试片。A 用 HYPIR，B 用 SVFR，C 融合两者。D 在 512 像素人脸上正反各跑 32 步，并按原片约束嘴形、眼睑和轮廓。D 耗时更长。对照图和 MP4 在 `MyDrive/baxian_colab_output_v80/showdown_v85/`。三个共享画面缓存约占 664 MB。
3. **Cell 4B、5** 将 `CHOICE` 设成选中的组，生成 14 段试片。用 `PLAY_CLIP` 选片播放。重点对照快速开口、闭眼、发缘与遮挡。关键点差值只用于定位，不能单独判定真实表情。
4. **Cell 6、7** 在 6 中独立设置 `FULL_CHOICE`。整片 25,701 帧，每 80 帧一块，共 322 块。每块完成后查看 `chunks_80/progress.json` 中的 GPU、平均秒数和预计剩余小时。不同镜头耗时差别较大。输出位于 `MyDrive/baxian_colab_output_v80/runs_v85/<模型组合>/`。保留无声母版，另存封装原片 AAC 的观看版，不含后期精修音轨。用 7 检查母版帧数、规格和五处雪花区。

### 断线后续跑

如果已经连续完成前 57 段，Cell 6 可设 `FULL_CHOICE = 'A'`、`PROTECT_FIRST = 57`。这会在任何渲染开始前检查 `chunk_000` 至 `chunk_056` 的视频帧数和对应 CSV。若检查失败，程序会停止并指出文件。其余已完成分段也会照常跳过。首次渲染保持 `PROTECT_FIRST = 0`。

如果已运行过 Cell 1–3，且旧渲染进程已停止，可新建一个单元格执行以下命令，代替 Cell 6。不要同时执行两者。

```python
!git -C /content/baxian pull --ff-only origin main && python -u /content/baxian/colab/render_v85.py A --protect-first 57
```

远景保留原来的 4xNomos8kDAT 和每帧推理。对相同尺寸、精度及设备，程序在本段复用移位窗口的注意力掩码，结束后释放。日志中的 `DAT 10/80` 表示完成了该段 80 帧远景中的 10 帧。`mask builds` 和 `hits` 分别统计掩码生成和复用次数。若两者一直为零，当前模型没有进入这条缓存路径。最新分段的 `wide_frames`、`stage_seconds.dat` 和 `chunk_seconds` 会保存在 `progress.json`，可用于比较同类镜头。

先确认旧任务是否还在运行，避免两个进程同时写同一目录。若运行时已被回收，重跑 Cell 1–3。试片中断时回到 4A 或 4B。全片中断直接回到 6，选择上次的组。可以换 GPU，保持分块长度和源文件不变。已通过检查的试片和分块会跳过，未落盘的部分需重算。

[Colab 运行时说明](https://research.google.com/colaboratory/faq.html)列出了资源和时长限制。计算单元余额不能保证运行时一直在线。
