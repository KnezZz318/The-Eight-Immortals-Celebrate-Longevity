# 《八仙庆寿》接手入口

## 先分清当前任务

阅读 [README](README.md)、[交接手册](docs/HANDOFF.md) 和 [全片快照](docs/checkpoints/full-321.json)。然后核对实际代码提交、Drive 目录和日志。快照只说明登记时的情况。开始工作前检查 `git status --short`，避免覆盖并行的音频、字幕或其他未提交工作。

| 需要完成 | 第一入口 |
|---|---|
| 已完成画面验片 | 新版视频笔记本的 Cell 7 可直接在 CPU 运行，原版 000–321 已有记录，请先核对现有两份成片 |
| 原版全片断线续跑 | [V8.9 操作说明](colab/README.md) 与 [运行器](colab/render_v89.py)。原版所有开关关闭，近景优先使用独立的以 `_close` 结尾的目录 |
| 做 Demo | [CPU 合并](colab/Baxian_Qingshou_Demo.ipynb)。使用连续完成的视频与日志，原声由 P15 截取 |
| 清点资源或迁移 | [CPU 交接](colab/Baxian_Qingshou_Handoff.ipynb) 与 [handoff.py](colab/handoff.py)。不自动上传或公开 |
| 调整画面 | [主引擎](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v80_megacook_a100_titan.py)、[景别和人脸](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_quality.py)、[合成](Gemini_校勘与画面/画面_Zerg竞赛/cinema_sota/v89_runtime.py) |
| 继续音频修复 | [V8.9 全片音轨](colab/baxian_audio/Baxian_Audio_V89.ipynb) 与 [命令行入口](colab/baxian_audio/finish_v89.py)。保留原声观看版和 R1，R2 需先听校 |
| 处理校勘 | [音频模块](colab/baxian_audio/README.md)、[校勘与字幕](Gemini_校勘与画面/字幕/) |

## 保护已有工作

- P15 时间轴固定为 25 fps、25,701 帧，零基编号。每段 80 帧，321 仅 21 帧。检查 000–082 所需 V8.5 A 源文件及 CSV。不得基于最新文件名、试片 ETA 或一份旧进度报告推定完成。
- 复用先看版本、目录、视频和同号日志。原版和近景优先版分别核验。正在渲染时不要更新正在使用的运行时或启动同目录第二个写入进程。
- 近景以口型、眼神和表情为主。中景须防止人造眼线、发丝和不合年龄的面部变化。远景优先保留动作、遮挡和衣服轮廓。审片同时对照原片和前一版，区分人脸局部试算、实际成片与主观反馈。
- 移动文件前读[工程整理注意点](给GPT的工程整理必读注意点.md)。画面任务不要改动底本、听校母带、字幕、历史补丁或 Gemini 交接契约。保留日志和失败样本，使用新目录做试验。
- 不在提交、报告、Issue 中粘贴受限素材、个人 Drive ID、访问令牌、人脸特征或逐人匹配结果。公开与私下交接分开处理。

## 验证与回报

在仓库根运行 `python -m unittest discover -s colab/tests -v`。完整测试需要相应 Python 依赖。仅验证交接逻辑可运行 `python -m unittest discover -s colab/tests -p test_handoff.py -v`。检查 `git diff --check`，按任务列明改动路径后再提交。

反馈请记录代码提交、使用的方案、真正完成的帧范围、缺失段、设备、是否有实片、做过哪些验证和仍待判断的问题。发布新快照时新增版本化 JSON 与 CSV，保留旧快照。说明下一步能否只用 CPU，避免让接手者无意中重算。
