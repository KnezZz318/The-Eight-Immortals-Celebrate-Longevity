# 八仙庆寿 · MEGA COOKING Audio GPU

[在 Colab 中打开完整笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/audio-mega-r1/colab/baxian_audio/Baxian_Audio_MEGA_GPU.ipynb)

选 GPU，点「全部运行」，授权挂载含有音频的 Google Drive。笔记本包含全部运行代码。默认 MEGA 模式会进行三次自监督训练，多尺度去削波，并导出九段等响盲听页与全长候选母带。运行会使用 Colab 计算额度。

## 本场输入

仅适用本次 P15 与 R1 的时间轴和电平。仓库只提供代码，运行者需持有下列私有文件。校验失败时不会替换输入。

```text
MyDrive/baxian_audio_r1/
  P15.m4a
  R1.flac.001
  R1.flac.002
```

也可使用合并后的 R1.flac。P15 是从原片无重编码提取的 AAC。R1 已在本地完成音色修整、局部电平回调及 01:24.83 附近的同音节修补。不要对输入预先做响度归一化。

## 参数和取舍

| 模式 | 网络训练 | 多尺度迭代 |
|---|---|---|
| MEGA | 3 个种子，各 4,000 步，每批 32 个窗 | 96 轮 |
| CHECK | 1 个种子，1,250 步，每批 24 个窗 | 80 轮 |

神经网络从本录音中过载较少的窗口学习，训练目标是额外人为削波之前的波形。按 10 秒区块拆分训练与验证，另排除试听区。多尺度算法在 1024、2048 和 4096 点窗中交替估计，分别约束正负过载平台。两条路径都从 P15 中声道出发，使用有上限的局部复频谱比修正 R1。默认 consensus 根据两种估计的一致程度加权。原始演出没有可用的干净参考，验证分数只描述模拟损伤。

默认写入 `MyDrive/baxian_audio_r1/results/MEGA_版本号/`。建议预留 1.5 GB。

- `listen.html` 下载后用 Chrome 或 Edge 打开。按 B 盲听，数字键 1 至 4 切换。开场过门与报幕保留作对照。
- `Baxian_R2_consensus.flac` 是 44.1 kHz、24 位、双声道的全长候选。每声道 45,336,564 个采样，对齐 25,701 帧、25 fps 的无声视频。
- `report.json` 记录验证、等响差异、响度、真峰值、192 kb/s AAC 回测和文件校验值。
- `models/`、`blocks/` 用于续跑。每 250 步保存一次训练状态。区块校验失败会自动重算。中断后重新运行相同版本和设置即可，恢复训练时随机批次可能不同。

将 FULL_LENGTH 关闭可以先看试听页。EXPORT 可选 solver 或 learned 以导出单独路径。改变导出路径会复用已完成的区块。仅当强音更干净、长腔自然且三弦起音仍清楚时才选 R2。

## 复核

在有 PyTorch、NumPy、SciPy、FFmpeg 的环境执行 `python test_restore.py --aac` 可测试多尺度算法。内嵌模块和同目录 Python 文件对应。该笔记本不修改视频、字幕或输入音频。
