# 《八仙庆寿》交接与发布手册

[返回项目首页](../README.md) · [CPU 导出](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb) · [快照](checkpoints/demo-107.json) · [逐段目录](checkpoints/demo-107.csv)

维护者可能长期离线。目标是让另一位合作者用自己的账号、自己的 Drive 和一台新运行时完成核验与续跑。不要把项目建立在共享登录密码、旧虚拟机或一个人电脑里的缓存上。

## 选存储位置

| 位置 | 放什么 | 如何交给下一个人 |
|---|---|---|
| [GitHub Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) | 代码标签、审查通过的 Demo、版本说明、公开索引及校验值 | 固定该次发布对应的 Git 提交、数据版本和已知问题。[单个附件须小于 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) |
| [Hugging Face Datasets](https://huggingface.co/new-dataset) | 可公开的资源目录、逐段校验表、允许再分发的样片或分段 | 建议用团队名下的 `baxian-qingshou-restoration`，以 [Dataset Card](https://huggingface.co/docs/hub/datasets-cards) 解释来源、处理方法、授权和限制。在 Release 中记录实际数据集提交号 |
| 限定访问的 Drive 或团队存储 | 续跑包、P15、逐人匹配日志、允许交接的参考资料和音频训练状态 | 只给指定合作者。让接手人另存、校验、独立测试。另留一份离线备份。[Drive 共享设置](https://support.google.com/drive/answer/2494822) |
| 权重原始发布页 | SD 2.1、HYPIR、FlashVSR、DAT、ParseNet、RIFE、InsightFace 等第三方资源 | 记录上游地址、版本、实际文件摘要和许可。Cell 3 可重新下载，勿默认随素材包分发 |

公开 Demo 不等于已获准分发完整录像。即便去掉声音，连续 MP4 分段仍能重新拼出原演出。每一类素材应记录来源、可公开范围、署名、允许用途与限制。发布前另查仓库中已有的审片图、字幕、参考素材与 `_performer_refs/embeddings.npz`。仓库的代码许可不能代替这些材料的发布依据。

## 第一步 · 生成可恢复的交接包

打开 [CPU 交接笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb)。确认目标文件夹未共享，选好方案，填入最后一个连续完成的文件编号。Demo 快照用 `LAST=107`、`CLOSE_FIRST=False`。不要一边打包一边替换这批文件。预留一份输入与已算分段的额外空间。

也可在项目根目录使用 Python 3.11+ 和 FFprobe 操作。把示例路径替换为挂载目录，目标必须是一个新目录。

```bash
python colab/handoff.py pack --drive /content/drive/MyDrive --dest /content/transfer-107 --last 107
python colab/handoff.py verify /content/transfer-107/restricted
```

近景优先版在 `pack` 命令末尾增加 `--close-first`。脚本只读取指定文件，不调用 GPU，不改变共享权限。默认示例的 `/content/` 随运行时回收，使用命令行时须在结束会话前复制到受限存储。笔记本版直接写入自己的 `MyDrive/baxian_private_handoffs/`。

```text
交接目录/
├── index/                             可单独审查后公开
│   ├── README.md                      数据集说明初稿
│   └── chunks.csv                     分段起止帧、MP4 字节数与 SHA-256
└── restricted/                        仅限获准参与者
    ├── manifest.json                  文件清单与逐文件 SHA-256
    └── MyDrive/
        ├── baxian_colab_input/
        │   ├── 176699367-1-160.mp4
        │   ├── baxian_T4_bright_faithful.cube
        │   ├── 八仙庆寿_P15_顶部品红条候选时码.csv
        │   └── patches/               manifest.json 与 5 个 YUV
        └── baxian_colab_output_v80/
            ├── runs_v85/flashvsr4x_hypir512/chunks_80/           000–082
            └── runs_v89/flashvsr4x_hypir512/chunks_80/           083–107
```

- 两个分段目录都要有 `chunk_000.mp4` 这种形式的视频和 `id_logs/chunk_000.csv` 这种形式的同号日志。无人脸时允许仅有表头。日志参与续跑检查，勿删除或用空文件伪造。
- 工具会核查补丁范围、长度、视频规格、帧包数和日志结构，读取复制件并比对 SHA-256。中途失败的目录不要发布，解决缺件后换一个空目标重试。摘要用于确认传输一致性，仍需独立保存可信清单并人工检查内容。
- 为节省空间，只存一套前 83 段。接手后 Cell 6 重新核对和复制。近景优先方案把后半段目录名改为 `flashvsr4x_hypir512_close`。
- 临时文件、过期进度、模型缓存、预览备份和 `.prefix_manifest.json` 不随包复制。单独保存一份运行环境、日志和原始 `progress.json` 作为实验记录。笔记本生成的 `export-tool-commit.txt` 标记打包工具版本，不能据此推断每段的渲染提交。

## 第二步 · 公开索引，分开发放原始材料

1. 从[新建数据集页面](https://huggingface.co/new-dataset)创建数据仓库。先设为私有，以便检查。选择明确的管理账号，安排至少一位接替维护的人。
2. 将 `index/` **里面的两个文件**上传到数据集根目录。补齐资料来源、可用范围、时间轴、方案名、授权说明、局限与项目链接。若获准公开部分视频，另建 `samples/` 或 `chunks/`，写清编号和许可证。不要直接上传打包目录的上一级。
3. 发布前检查所有提交记录及分享权限。若私密材料曾误传，先处理暴露问题，用干净的公开仓库发布。记录数据集 URL、提交号和公开文件的校验值。[官方上传说明](https://huggingface.co/docs/hub/datasets-adding)
4. 在 GitHub 创建 Demo Release，注明哪几段、什么音轨、是否有字幕、已知问题和数据集地址。把真实发布链接写回版本化 JSON。未发布时保留 `null`。用未登录窗口检查公开文件，并确认私人文件不能匿名访问。

可选命令行流程如下。只对已审查的 `index` 目录使用。把 `ORG` 换成你有权限的命名空间，`DATA_COMMIT` 换成实际的 40 位数据版本。登录凭据不要写进仓库、笔记本或截图。[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
hf auth login
hf upload ORG/baxian-qingshou-restoration ./index . --repo-type dataset
hf download ORG/baxian-qingshou-restoration --repo-type dataset --revision DATA_COMMIT --local-dir ./public-copy
```

## 第三步 · 用接手者自己的账号恢复

1. 在另一处目录收齐 `restricted/`，使用 `python colab/handoff.py verify 路径/restricted`。包内没有本地私有路径依赖。媒体通过授权渠道取得，GitHub 和公开索引本身不足以续跑。
2. 把 `restricted/MyDrive/` **内的两个文件夹**放到接手人的 MyDrive 根。不要多套一层 MyDrive。已有同名进度时，先备份并比较摘要，避免覆盖不同版本。不要让两台 GPU 同时写同一个目录。
3. 如果只想合并 Demo，先在 CPU 上重建 V8.9 的前缀副本。以下命令在已挂载 Drive 的 Colab 中执行，需要项目克隆到 `/content/baxian`，且输出目录是新副本。正常 GPU 续跑的 Cell 6 会自动完成这一步。

```python
import runpy
api = runpy.run_path("/content/baxian/colab/render_v89.py")
api["_seed_prefix"](close_first=False)
```

4. GPU 续跑用 [V8.9 Notebook](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) 运行 1 → 2 → 3 → 6。对 107 快照，应看到标准方案、108 段已跳过、17,061 帧待处理。若显示 239 段，先核对方案、挂载和目录。若显示 4 段，检查 `PREVIEW_ONLY`。
5. 接手验收以一段新视频和同号日志写入、再次启动能跳过该段为准。对 107 快照，检查 107 → 108 的动作连续、色彩和嘴形，再决定是否长时间运行。

## 另外交接的资料

**音频。** 画面打包工具不会带走 `baxian_audio_r1/`。把 P15.m4a、R1.flac 或两份分卷、选定的 `results/MEGA_版本号/` 分开备份。保留 `models/`、`blocks/`、`report.json`、候选 FLAC、盲听结论和参数。只有试听 MP3 无法恢复训练。详见[音频说明](../colab/baxian_audio/README.md)。

**来源和环境。** 保存实际项目提交、Python、PyTorch、CUDA、驱动、GPU、FFmpeg、pip freeze、四个上游项目的提交、实际下载文件的 SHA-256。Cell 2 默认更新 main，Cell 3 的上游模型也可能变化。需要重现历史运行时须固定项目和上游版本，不能把现在的 main 当作旧批次的精确环境。

| 组件 | 获取来源 |
|---|---|
| 视频超分 | [FlashVSR_plus](https://github.com/lihaoyun6/FlashVSR_plus) · [FlashVSR v1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) |
| 人脸生成 | [HYPIR](https://github.com/XPixelGroup/HYPIR) · [HYPIR 权重](https://huggingface.co/lxq007/HYPIR) · [SD 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) |
| 检测、语义与远景 | [InsightFace](https://github.com/deepinsight/insightface) · [KEEP / ParseNet](https://github.com/jnjaby/KEEP) · [4xNomos8kDAT](https://huggingface.co/Phips/4xNomos8kDAT) |
| 雪花区 | [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) · [RIFE 模型来源](https://huggingface.co/Bash2X/RIFE-Models) |

**工程。** 单独离线保存大体积源文件、听校基准、旧实验和授权凭据。检查[保护路径](../给GPT的工程整理必读注意点.md)。安排一位人员独立复原，一位人员负责审片，记录验收结论、所用提交、已知缺件和下一项操作。切勿把账号令牌和密钥写入交接包。
