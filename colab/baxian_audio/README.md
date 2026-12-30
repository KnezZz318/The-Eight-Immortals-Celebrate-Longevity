# 八仙庆寿 · MEGA COOKING Audio GPU

[V8.9 全片音轨修复与混流 · 在 Colab 打开](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_V89.ipynb)　｜　[仅音频的独立笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_MEGA_GPU.ipynb)

首次选 L4，保留 `AUTO / MEGA / consensus`，点击「全部运行」，挂载存放音频和母版的 Drive。第一次训练消耗 GPU 额度。两个单元分别检出主分支音频代码和执行[全片流程](finish_v89.py)。不用运行视频 Cell 6。预留运行时本地 9 GB、Drive 5 GB。中断后确认旧任务已停，再按原设置运行。

| 任务 | 行为 |
|---|---|
| AUTO | 核对同版本同方案的 FLAC 和报告，缺少结果时训练或续跑，再混流 |
| AUDIO_ONLY | 输出全长音频和听校结果，可在没有视频母版时使用 |
| MUX_ONLY | 仅使用已有、通过报告摘要校验的 FLAC，缺失时会停止。可用 CPU |

混流固定使用 `MyDrive/baxian_colab_output_v80/runs_v89/flashvsr4x_hypir512/八仙庆寿 · 无字画面母版_V89.mp4`，对应 A 组原版全 512。保留原片声音的观看版和独立近景版均不改动。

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

写入 `MyDrive/baxian_audio_r1/results/MEGA_<代码摘要>/`，CHECK 使用独立目录。脚本按五个算法模块的文件内容计算摘要，同版本可复用检查点。保留启动时显示的 Git 提交号，便于接手人还原环境。

- `listen.html` 下载后用 Chrome 或 Edge 打开。按 B 盲听，数字键 1 至 4 切换。开场过门与报幕保留作对照。
- `Baxian_R2_consensus.flac` 是 44.1 kHz、24 位、双声道的全长候选。每声道 45,336,564 个采样，对齐 25,701 帧、25 fps 的无声视频。
- `report.json` 记录验证、等响差异、响度、真峰值、192 kb/s AAC 回测和文件校验值。
- `models/`、`blocks/` 用于续跑。每 250 步保存一次训练状态。区块校验失败会自动重算。中断后重新运行相同版本和设置即可，恢复训练时随机批次可能不同。
- `v89/V89_Baxian_R2_consensus.mp4` 是另存的 AAC 192 kb/s 候选观看版。旁边的 JSON 记录视频流、FLAC 和输出文件 SHA-256。程序检查帧包数、尺寸、帧率、采样和时长，混流前后压缩视频内容必须相同。同名文件内容不一致时停止。

EXPORT 可选 solver 或 learned 以导出单独路径。更换路径可以复用区块。原始算法只对受支持的时频范围作有限修正，开头约 64.7 秒、01:24.83 和 12:45 附近保留 R1 处理。请比较这些位置与前后的衔接。强音更干净、长腔自然且三弦起音仍清楚时再采用 R2。

### 在本地或命令行复现

使用 Python 3.11 以上、FFmpeg 和 ffprobe。训练环境还需要 CUDA 版 PyTorch、NumPy、SciPy。把 `/path/to/MyDrive` 替换为可读取的素材根目录，工作目录与素材分开。

```bash
python colab/baxian_audio/finish_v89.py --drive /path/to/MyDrive --work ./work --mode AUTO --profile MEGA --choice consensus
```

[独立笔记本](Baxian_Audio_MEGA_GPU.ipynb)保留原有内嵌算法，关闭 `FULL_LENGTH` 可只做试听。它不负责视频混流。

## 复核

仓库根目录运行 `python -m unittest discover -s colab/tests -p test_audio_v89.py` 验证混流、时间轴、候选校验和防覆盖。运行 `python colab/baxian_audio/test_restore.py --device cpu --aac` 用模拟信号检验去削波与 AAC 往返。实际听感仍需对照原始录音。
