# 《八仙庆寿》V8.9 运行指南

[全片渲染与断线续跑 · GPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_V89_MegaCook.ipynb)　｜　[合并已有片段 · CPU](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/Baxian_Qingshou_Demo.ipynb)

## 全片已经算完

- 验片时打开上方 V8.9 笔记本，用 CPU **只运行 Cell 7**。默认检查 A 组原版的无声母版和原声观看版。它会生成审查图，保留原 MP4。挂载已就绪时也可运行 `python colab/render_v89.py --validate-only` 只检查规格。
- [音频修复与混流](https://colab.research.google.com/github/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/colab/baxian_audio/Baxian_Audio_V89.ipynb)使用单独的两个单元。首次选 L4，保留 AUTO、MEGA 和 consensus。已生成并验证过 R2 时可以用 CPU 选 MUX_ONLY。
- [交接笔记本](Baxian_Qingshou_Handoff.ipynb)选 `LAST=321`、`CLOSE_FIRST=False`。核对[全片清单](../docs/checkpoints/full-321.csv)和[发布说明](../docs/HANDOFF.md)。

## 断线续跑

仅缺段或重建才需要 GPU。Cell 1 和新版渲染脚本会检查**总显存**，小于 20 GB 时保守停止。T4 不用于本版全片视频。L4 或 A100 仍需留出可用显存。若程序退出，Cell 6 会显示子进程末尾日志。

1. 确认旧任务已停止，避免两个进程同时写入同一个目录。
2. 原运行时仍在、Drive 已挂载且模型已就绪时，只运行 Cell 6。换运行时则依次运行 Cell 1 → 2 → 3 → 6，挂载原来的 Drive 账号。
3. 原 V8.9 A 组保持所有开关关闭。已使用近景优先版时只勾选 `CLOSE_FIRST`。核对 Cell 6 打印的方案和目录。
4. 等待程序检查视频和日志，自动从第一个缺段或不完整分段开始。刚中断且未保存的一段可能重算。Cell 7 用于完成后的可选验片。

首次运行 V8.9 需要 Drive 中的 `baxian_colab_input/` 和 V8.5 A 组完整的 000–082 视频及对应 CSV。输入清单和五处补丁校验见 Cell 1。原片共 25,701 帧，每段 80 帧，最后一段 21 帧。文件从 000 开始编号，进度条从 1 开始。

| Cell 6 选择 | Drive 中 `baxian_colab_output_v80/runs_v89/` 下的目录 | 人脸处理 |
|---|---|---|
| 全部关闭 | `flashvsr4x_hypir512/` | 原版 V8.9，中近景 512 |
| 只选 `CLOSE_FIRST` | `flashvsr4x_hypir512_close/` | 中景沿用 V8.5 A 的 448 生成，近景用 512。按每张脸在 608 宽画面中的宽度，在 68 到 82 像素间逐渐过渡 |

两版都复用 V8.5 A 的 000–082，从 083 起各自保存。切换时请注意算力开销。画面和日志保存在 `chunks_80/`、`chunks_80/id_logs/`。全片完成后在方案目录生成无声画面母版和原声观看版。

## 进度与试片

每次写完一段，`chunks_80/progress.json` 更新本次速度和预计剩余时间。全片模式的 `remaining_in_range` 只计待渲染帧数。试片模式的 ETA 只覆盖本次试片。换卡和不同镜头都会影响速度。

- `PREVIEW_ONLY` 只处理 083、089、094、098，结束后停止。关闭即可复用同方案试片继续全片。
- `HARD_AUDIT` 在试片模式改选 140、165、218、290、292。
- `OVERWRITE_PREVIEW` 备份后重做选中的试片。
- `REVERIFY_PREFIX` 在全片模式重新校验前 83 段的 SHA-256，不重新渲染。

## 合并 Demo

用 CPU 打开上方 Demo 笔记本，运行两个单元。默认从 000 开始，遇到首个缺段停止。指定 `START` 和 `END` 可选取连续片段，包含结束编号。选取 083–107 可得到 80 秒。画面流直接复制，音频取自原视频相同时段，输出到方案的 `demos/`。不会修改源文件或自动发布。
