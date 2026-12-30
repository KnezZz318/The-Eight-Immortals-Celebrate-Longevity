# 《八仙庆寿》交接与发布手册

[返回项目首页](../README.md) · [CPU 导出](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb) · [历史 Demo 快照](checkpoints/demo-107.json) · [历史 Demo 目录](checkpoints/demo-107.csv)

**全片已算完，先保存成果。** 2026-12-29 的 Drive 清点记录显示，V8.9 A 原版全 512 目录已有 000–321 共 322 对 MP4 和同号 CSV。`progress.json` 记录 `last_chunk=321`、`remaining_in_range=0`。000–082 沿用 V8.5 A，083–321 使用 V8.9 A。最后一段为 21 帧，全片共 25,701 帧，25 fps，时长 17:08.04。这次清点核对了文件名、大小与进度，逐段校验请执行下文的打包步骤，画面和声音还需人工验收。

先从 `MyDrive/baxian_colab_output_v80/runs_v89/flashvsr4x_hypir512/` 单独备份以下两份文件。**交接脚本只打包输入和分段，不包含这两份成片。** 已有版本可直接验收，无需重新渲染。

| 文件 | 本次清点字节数 | 用途 |
|---|---:|---|
| `八仙庆寿 · 无字画面母版_V89.mp4` | 2,468,989,061 | 无声，供精修音轨和字幕合成 |
| `八仙庆寿 · 原声观看版_V89.mp4` | 2,486,360,956 | 配 P15 原声，供对照，未使用 R2 |

## 选存储位置

| 位置 | 放什么 | 如何交给下一个人 |
|---|---|---|
| [GitHub Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) | 代码标签、审查通过的 Demo、版本说明、公开索引及校验值 | 固定该次发布对应的 Git 提交、数据版本和已知问题。[单个附件须小于 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) |
| [Hugging Face Datasets](https://huggingface.co/new-dataset) | 可公开的资源目录、逐段校验表、允许再分发的样片或分段 | 建议用团队名下的 `baxian-qingshou-restoration`，以 [Dataset Card](https://huggingface.co/docs/hub/datasets-cards) 解释来源、处理方法、授权和限制。在 Release 中记录实际数据集提交号 |
| 限定访问的 Drive 或团队存储 | 续跑包、P15、逐人匹配日志、允许交接的参考资料和音频训练状态 | 只给指定合作者。让接手人另存、校验、独立测试。另留一份离线备份。[Drive 共享设置](https://support.google.com/drive/answer/2494822) |
| 权重原始发布页 | SD 2.1、HYPIR、FlashVSR、DAT、ParseNet、RIFE、InsightFace 等第三方资源 | 记录上游地址、版本、实际文件摘要和许可。Cell 3 可重新下载，勿默认随素材包分发 |

两份成片各自都超过 GitHub Release 的单附件上限。获准公开时，建议把大文件放到 Hugging Face，在 GitHub 给出固定版本链接。连续的无声分段同样可以还原整场演出。请分别记录原片、修复版、音频、字幕、参考材料和模型的来源、署名、允许用途及再分发范围。仓库 [MIT 许可](../LICENSE)适用于自有软件，不能据此给所有媒体和第三方权重套用 MIT。只发布代码和索引时，在发布说明中写清开放范围。

## 第一步 · 生成可恢复的交接包

打开 [CPU 交接笔记本](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Handoff.ipynb)。确认目标文件夹未共享，用 CPU 运行，填 **`LAST=321`、`CLOSE_FIRST=False`**，授权挂载 Drive。编号从 0 开始，填 107 只会导出早期 Demo。打包期间勿替换输入，预留输入和分段副本所需的空间。看到 `Verified.` 后，在 `MyDrive/baxian_private_handoffs/v89-321-随机后缀/` 找到结果。

也可在项目根目录使用 Python 3.11+ 和 FFprobe 操作。把示例路径替换为挂载目录，目标必须是一个新目录。

```bash
python colab/handoff.py pack --drive /content/drive/MyDrive --dest /content/transfer-321 --last 321
python colab/handoff.py verify /content/transfer-321/restricted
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
            └── runs_v89/flashvsr4x_hypir512/chunks_80/           083–321
```

- 两个分段目录都要有 `chunk_000.mp4` 这种形式的视频和 `id_logs/chunk_000.csv` 这种形式的同号日志。无人脸时允许仅有表头。日志参与续跑检查，勿删除或用空文件伪造。
- 工具会核查补丁范围、长度、视频规格、帧包数和日志结构，读取复制件并比对 SHA-256。中途失败的目录不要发布，解决缺件后换一个空目标重试。摘要用于确认传输一致性，仍需独立保存可信清单并人工检查内容。
- 为节省空间，只存一套前 83 段。接手后 Cell 6 重新核对和复制。近景优先方案把后半段目录名改为 `flashvsr4x_hypir512_close`。
- 临时文件、过期进度、模型缓存、预览备份和 `.prefix_manifest.json` 不随包复制。单独保存一份运行环境、日志和原始 `progress.json` 作为实验记录。笔记本生成的 `export-tool-commit.txt` 标记打包工具版本，不能据此推断每段的渲染提交。

## 第二步 · 上传 Hugging Face Datasets

1. 从[新建数据集页面](https://huggingface.co/new-dataset)创建数据仓库。先设为私有，以便检查。选择明确的管理账号，安排至少一位接替维护的人。
2. 在本机新建干净的发布目录，只复制 `index/`。补齐其中 `README.md` 的底本、处理步骤、帧号、方案、授权范围、局限和项目链接。核对 `chunks.csv` 有 322 行数据，最后一行为 321、25680–25700。它只记录无声分段的摘要，**不含视频和逐段日志，单靠公开索引无法续跑**。
3. 在数据仓库的 **Files and versions → Add file → Upload files** 中把 `index/` **里面的两个文件**上传到根目录，提交后复核。[官方上传说明](https://huggingface.co/docs/hub/datasets-adding)
4. 如已获相应授权，另上传短片到 `samples/`、全片到 `masters/`、允许分发的分段到 `chunks/`，在数据集说明中列出各自的音轨和许可。每个媒体文件单独计算 SHA-256。含媒体时请修改说明初稿中只提供索引的表述。不要上传交接目录、`restricted/`、`id_logs/`、人脸或声纹特征、训练状态、用户凭据和未获授权的模型。
5. 在 **Files and versions** 检查历史提交，记录最终数据提交号。若曾误传私密材料，先限制访问并处理暴露，再从干净目录发布。确认公开范围后才在 **Settings** 切换为公开。用未登录窗口测试下载，并检查受限文件未暴露。

也可在干净的发布目录用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)。先建好私有数据集，将 `ORG` 换成账号或团队名。登录时输入有目标仓库写权限的令牌，不要写进代码。上传后将 `DATA_COMMIT` 换成实际的 40 位数据提交号。最后两条命令只下载索引并核对摘要。

```bash
python -m pip install -U huggingface_hub
hf auth login
hf upload ORG/baxian-qingshou-restoration ./index/README.md README.md --repo-type dataset
hf upload ORG/baxian-qingshou-restoration ./index/chunks.csv chunks.csv --repo-type dataset
hf download ORG/baxian-qingshou-restoration chunks.csv --repo-type dataset --revision DATA_COMMIT --local-dir ./public-copy
python -c "from pathlib import Path; import hashlib; a=Path('index/chunks.csv').read_bytes(); b=Path('public-copy/chunks.csv').read_bytes(); print(hashlib.sha256(b).hexdigest()); raise SystemExit(0 if a==b else '下载内容不符')"
```

## 第三步 · 发布 GitHub Release

1. 在本地运行 `git rev-parse HEAD` 和 `git ls-files`，检查拟发布提交的全部受跟踪文件。GitHub 会为标签提供源码压缩包。请特别核查历史上纳入仓库的 `_performer_refs/embeddings.npz`、审片图、字幕和参考照片。若缺乏公开依据，先处理历史暴露并从审查过的干净源码树发布。仅从附件列表移除文件无法清理源码和历史。
2. 进入 [Releases](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/releases) → **Draft a new release** → 选择或新建标签，例如 `v8.9-demo.1`，目标选择已验收的代码提交。填写标题，先保存为草稿。[GitHub 发布说明](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
3. 附上经审查的 `chunks.csv`，可另附有授权的短片和校验清单。发布说明中写明代码提交、数据集固定链接 `https://huggingface.co/datasets/ORG/baxian-qingshou-restoration/tree/DATA_COMMIT`、索引 SHA-256、帧范围、声音版本、字幕状态、已知问题和复核日期。标注远景涂抹、边缘错位和近景生成细节的风险。
4. 请另一人从草稿对应的提交和数据版本独立下载核对。确认后点 **Publish release**，再用未登录窗口核验。把实际发布地址留给维护者。早期 Demo 的快照保留原样。

## 第四步 · 用接手者自己的账号恢复

1. 在另一处目录收齐 `restricted/`，使用 `python colab/handoff.py verify 路径/restricted`。包内没有本地私有路径依赖。媒体通过授权渠道取得，GitHub 和公开索引本身不足以续跑。
2. 把 `restricted/MyDrive/` **内的两个文件夹**放到接手人的 MyDrive 根。不要多套一层 MyDrive。已有同名进度时，先备份并比较摘要，避免覆盖不同版本。不要让两台 GPU 同时写同一个目录。
3. 如果只想合并 Demo，先在 CPU 上重建 V8.9 的前缀副本。以下命令在已挂载 Drive 的 Colab 中执行，需要项目克隆到 `/content/baxian`，且输出目录是新副本。正常 GPU 续跑的 Cell 6 会自动完成这一步。

```python
import runpy
api = runpy.run_path("/content/baxian/colab/render_v89.py")
api["_seed_prefix"](close_first=False)
```

4. 完整包交接时，另取已备份的两份成片，放回原版方案目录。在 [V8.9 Notebook](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb) 做成片验收，抽查 082 → 083 接缝、五处损伤和尾帧，听校开头、中段及结尾的同步。保留验收结果、命令和文件摘要。
5. 仅在成片缺失需重建或使用较早的包续跑时，用 L4 或 A100 运行 1 → 2 → 3 → 6，标准方案所有开关关闭。完整包通过检查应跳过 322 段，剩余 0 帧。若出现大量待渲染分段，先停止并排查挂载、目录、方案与同号日志。若只显示 4 段，检查 `PREVIEW_ONLY`。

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
