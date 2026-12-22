# 《八仙庆寿》Zerg 极限画质修复 — 断点续传存档（CHECKPOINT & RESUME）

- **存档时间**：2026-12-20 22:02 (UTC+8)
- **暂停原因**：用户主动指示在 Gemini 剩余额度（~8%）耗尽前安全归档停靠，待下一轮额度重置（`2026-12-21 01:18+08`）后无缝全速冲刺终版。
- **Swarm 状态**：所有核心专员均以 `waiting` 状态休眠保留上下文（**休眠 0 消耗，切勿 `kill`**），`E:` 盘所有模型权重、虚拟环境、脚本与已渲染对照图 100% 完整留存。

---

## 一、已 100% 锁定并通过验收的部分（严禁改动）

1. **字幕、校勘、12:45 听记、50 秒弦声听评（全部通过，用户已确认“实唱是对的”“速求寿星是对的”）**
   - 目录：`E:/~Video/八仙庆寿/Gemini_校勘与画面/字幕/`
   - 文件：`八仙庆寿 · 行楷.ass`、`八仙庆寿 · 汇文明朝.ass`、`八仙庆寿 · 唱词.srt`、`统一时间表.csv`、`校勘表.csv`、`校勘说明.md`、`12分45秒听记与事件标记.md`、`12分45秒事件表.csv`、`字幕就绪.md`、`弦声听评.md`
   - *注：仅在最终交接完结时，于 `校勘表.csv` / `交接.md` 补记用户对“速求寿星”的最终确认，不破坏已锁定 ASS/SRT。*

2. **共享 GPU 基础设施与真原生 `1× 608×456` 评测输入**
   - CUDA 环境：`E:\~Video\八仙庆寿\_zerg_venv\Scripts\python.exe`（Python 3.11.9, `torch 2.14.1+cu126`, RTX 4060 8 GB, `triton-windows 3.9.0`, `spandrel`, `diffusers`, `onnxruntime-gpu`, `cv2 5.1.0`）
   - 共享输入（只读）：`E:/~Video/八仙庆寿/Gemini_校勘与画面/画面_Zerg竞赛/_shared_inputs/`（含 `native_608x456` & `mkv_1280x960` 四大压测场景 + 5 处补雪花校验帧 `f341/3118/19644/21866/23275`）
   - 磁盘红线：`C:` 仅剩 ~3 GB，**所有缓存/临时文件必须保持在 `E:`**（`HF_HOME=E:\~Video\八仙庆寿\_hf_cache`、`TEMP=E:\~Video\八仙庆寿\_uv_tmp`）。

---

## 二、用户全部视觉验收铁律（复工后逐条卡死）

1. **近景人物 (`seg5_closeup`)**：用户高度认可 **`T3B` 近景人脸质感**（“人物近景真的可以，可以适当保留与提高”），**必须保留并适度提升**，同时**彻底消除后排三弦先生（刘宝光）眼周的诡异圆圈**（禁用次要人脸圆环蒙版）。
2. **中景白袍 (`seg3_white f10850`)**：
   - 中间白袍老先生为 **程学文**（暂无外部参考图）——**眼睛必须清澈有神（“那是人灵性之眼”）**，零诡异圆圈。
   - **背后一排所有人物（共 5 脸）必须全部修清**（“第一张当中背后的人物太糊了，稍微清晰点”）。
   - 严禁使用 `4xNomosWebPhoto_RealPLKSR` 处理人脸（油画黑洞已淘汰）。
3. **中景挥袖 (`seg4_sleeve f17480`)**：
   - 主角为 **胡玉民**——**必须结合用户提供的《杜十娘》高清历史参考视频 (`BV14v411z7Ky`) 做 AI 参考人脸融合与身份锁定**。
   - **人物面相/头肩轮廓边缘必须清晰利落**（“这个人物面部边缘太模糊了 / 人物面相边缘是需要清晰点，别这么糊”），严禁宽羽化贴片糊边！
4. **大远景 12 人 (`seg2_wide f1450`)**：
   - 彻底消灭远景糊脸（“远景人物面部还是一坨屎”），全部 12 张脸高召回检出并结合外部历史参考 + 本片自参考清晰还原且不失真。
5. **长袍质感与色彩**：
   - **绿幕绝不压暗**（`ΔY_curtain ≈ 0.0000`）；整体略提饱和、红润有气色、有精神气；主要人物保留自然眼神泛光；
   - **长袍颜色准确、丝绸褶皱清晰立体不磨平**。
6. **技术底线**：输出无字干净画质母版 `25 fps`、`4:3`、精确 `25,701` 帧、`start=0`、`17:08.04`、BT.709 TV、0 音轨、0 字幕、5/5 雪花坏帧区零回归；不改任何源目录文件；不生成 HTML/网页。

---

## 三、用户提供的真实历史参考影像（复工直接复用）

- **胡玉明 / 胡玉民**：`https://www.bilibili.com/video/BV14v411z7Ky/`（【单弦】牌子曲 胡玉民《杜十娘》）
- **王辅仁**：`https://baike.baidu.com/item/%E7%8E%8B%E8%BE%85%E4%BB%81/8030797`（若遇防爬验证跳过不强绕）
- **高家兰 (~02:30)、章学楷 (~05:18)、李仲山 (~46:18)**：`https://www.bilibili.com/video/BV1384y157cJ/`（【1994年北京曲艺名家名段录像】）
- **其余演员**：使用 `字幕/统一时间表.csv` 定位本片 1987 年单人入场/独唱特写建立自参考库。

---

## 四、各 Zerg 专员当前进度总表

| 专员 | 当前状态 | 已落盘成果（`E:/~Video/八仙庆寿/Gemini_校勘与画面/画面_Zerg竞赛/`） | 复工待办 |
|---|---|---|---|
| `zerg-openmodel` | **已完成 ✅ (`#110`)** | `team1_openmodel/round2_cloth_edge/`：`4xNomos8kDAT + CrispFold`（零脸部黑斑、长袍褶皱与金字极清）、`4x_NMKD-Siax_200k + CrispFold`、`2xLiveActionV1_SPAN`（15.16 fps 高速生产底板） | 随时按需渲染最终布料底板 |
| `zerg-color-optics` | **已完成 ✅ (`#116`)** | `team4_color_optics/scripts/cinema_optics_gpu.py` (`CinemaOpticsV6GPU`, 17+ fps, 280 MiB VRAM)：`ΔY_curtain ≤ 0.0004` + **2-Pass 轮廓法向锐化 (`∇(G-R)`) 彻底消灭 8–12px 糊边** + 丝绸褶皱强化 + 红润气色 + 眼神高光保护 | 直接嵌入 `zone_compositor.py` |
| `gpu-forge` | **已完成 ✅ (`#113`)** | `fusion_engine/zone_compositor.py`（分区融合引擎，实测抓全 `13/5/6/2` 脸）+ `fusion_engine/verify_master.py`（全套 `ffprobe` + 5 处雪花校验） | 接入 `CinemaOpticsV6GPU` + 冠军人脸层渲染终极融合对照与全片母版 |
| `zerg-diffusion` | **已结案缓存 (`#115`)** | `team2_diffusion/` 已完整缓存 `SeedVR2-3B` (FP8 + Q4_K_M) 与 `FlashVSR-v1.1` 共 12.4 GB 权重。因 `C:` 仅剩 3 GB 导致 Windows 页面文件触发 `os error 1455` 暂阻塞（如用户给 `E:` 添 32 GB 虚拟内存可零重下立即跑通） | 如用户扩充 `E:` 虚拟内存则可重启；否则直接走混合融合冠军 |
| `zerg-ref-bank` | **暂停待续 ⏸️** | `_performer_refs/`（正在拉取 B 站 1994 录像与本片 12 人参考库 + `DMDNet` / `ArcFace`） | 复工首要：完成 12 人参考库、`胡玉民` 参考引导融合 (`seg4_sleeve`) 与 `ArcFace` 身份锁 |
| `zerg-wide-faces` | **暂停待续 ⏸️** | `team5_wide_faces/`（正在跑远中景 12 脸 RetinaFace + 自适应 `CodeFormer/GPEN/GFPGAN` + 紧致面相边缘） | 复工首要：融合 `_performer_refs/`，搞定 `seg2_wide` 12 脸、`seg3_white` 程学文灵性之眼 + 后排 5 脸、`seg4_sleeve` 胡玉民锐利边缘 |
| `zerg-vsr-face` | **暂停待续 ⏸️** | `team3_vsr_face/`（`seg5_closeup`/`seg3_white`/`seg4_sleeve` T3A/T3B 已出，正精修去三弦眼圈 + `seg2_wide`） | 复工首要：锁定去眼圈的 `T3B_v2` 近景冠军（保留并提高近景质感） |
| `zerg-pisasr-diff` | **暂停待续 ⏸️** | `team6_pisasr_diff/`（2025 一步潜空间扩散 SR，轻量低显存） | 复工首要：出 4 景对照图（若 8 GB 无页面文件报错则参与远景/褶皱融合） |
| `visual-director` | **暂停待续 ⏸️** | 等待上述人脸/参考组收卷后统筹终审与 `FINAL_SHOWDOWN/` 融合出片 | 复工后执行终极融合验收、呈送四景 1:1 对照图与 25fps 分屏样片、确认后全片 25,701 帧渲染并更新 `交接.md`/`交接完成.md` |

---

## 五、自然 AI 参考人脸结合技术路线（用户明确要求：严禁强行贴脸，必须自然 AI 引导）

- **严禁做法**：绝不使用生硬换脸（如 `inswapper` 强行贴图）或宽羽化假面贴片，绝不破坏 1987 原片的口型、神态、转头角度与舞台光影。
- **主攻自然 AI 引导路线（复工后直接实测择优）**：
  1. **特征级参考引导人脸修复（`DMDNet` CVPR 2022 / `ASFFNet`）**：把参考影像（胡玉民《杜十娘》、1994 高家兰/章学楷/李仲山，以及程学文等无外部参考演员的**本片自参考特写帧**）编码为多尺度五官身份记忆字典，在神经网络解码层用注意力机制自然引导重建 1987 模糊原帧——**100% 保留原片唱词口型、眼神方向与舞台光线，零接缝、零贴图感**。
  2. **低重绘身份条件扩散（`ControlNet-Tile + IP-Adapter-FaceID-PlusV2 / InstantID`，低降噪 `0.35–0.50`）**：以 1987 原帧结构与光影为锚点，仅用参考人脸嵌入提供真实眉眼鼻唇骨相先验，同时自然长出清晰发际线与面相边缘，天然无糊边、无贴片感。
  3. **多帧时域一致性 + `ArcFace` 身份锁校验**：对重建后的每帧做光流时域防抖与真人余弦相似度校验，确保动态 25 fps 唱歌时口型、眼神、气韵自然连贯。

## 六、下阶段额度重置后一键复工顺序

1. **检查黑板最新 `[checkpoint]` 汇报**（`read_board`）与 `E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\` 各目录已落盘文件。
2. **先跑完 3 个核心人脸/参考任务**（单卡 RTX 4060 有序排队零 OOM）：
   - `@zerg-ref-bank` → 交付 12 人参考库 + **胡玉民 (`seg4_sleeve`) 参考引导融合 (`DMDNet`/Identity-Lock)** + `score_identity.py`
   - `@zerg-wide-faces` → 交付 **`seg2_wide` 12 脸 + `seg3_white` 程学文灵性之眼 & 后排全清 + `seg4_sleeve` 紧致清晰面相边缘**
   - `@zerg-vsr-face` → 交付 **零眼圈精修近景 `T3B_v2`**
   - （可选：`@zerg-pisasr-diff` 若在现有页面文件下可跑通，则补充 1 步扩散远景方案；若用户已为 `E:` 添加页面文件，则同步重启 `FlashVSR-v1.1` / `SeedVR2-3B`！）
3. **一键合体渲染终极对照 (`@gpu-forge` + `@visual-director`)**：
   - 底板布料褶皱：`Team 1 R2` (`4xNomos8kDAT` / `2xLiveActionV1_SPAN + CrispFold`)
   - 近景人脸：`Team 3 T3B_v2`（保留并提升近景、零三弦眼圈）
   - 远/中景人脸：`Team 5` + `Ref-Bank`（胡玉民/高家兰/章学楷/李仲山/王辅仁参考融合 + 程学文灵性之眼 + 后排全清 + 紧致面相边缘）
   - 终极光学锐边与亮彩：`CinemaOpticsV6GPU`（`ΔY_curtain = 0`、2-Pass 法向锐边、丝绸褶皱、红润气色、眼神光保护）
   - 25 fps 光流防抖锁定 → 输出 `FINAL_SHOWDOWN/` 四景 1:1 放大对照图 + 5 秒 25 fps 分屏对比视频交用户最终拍板！
4. **全片 25,701 帧单通渲染与交接闭环**：
   - 渲染 `E:/~Video/八仙庆寿/Gemini_校勘与画面/画面/八仙庆寿 · 无字画面母版_Zerg终极修复.mp4`
   - 通过 `verify_master.py` 全量 `ffprobe` + 5 处雪花区零回归校验
   - 更新 `交接.md`、`交接完成.md` 与 `校勘表.csv`（补记“速求寿星”用户确认）→ 正式交付 Codex 修音合成！


---

## 七、2026-12-21 11:46 断网前最新增量断点（100% 纯离线模型就绪）

- **全套模型已 100% 离线缓存至 `E:\~Video\八仙庆寿\_hf_cache`（零网络依赖）**：
  - `SG161222/Realistic_Vision_V5.1_noVAE` (3.05 GB) ✅
  - `lllyasviel/control_v11f1e_sd15_tile` (1.38 GB) ✅
  - `h94/IP-Adapter-FaceID` (`ip-adapter-faceid-plusv2_sd15.bin` + LoRA, 198 MB) ✅
  - `h94/IP-Adapter` (`CLIP-ViT-H-14` image encoder, `018e402774aeeddd60609b4ecdb7e298259dc729`) ✅
  - `ndtran0101/pisa-sr-diffusers` (3.33 GB) + `sd2-community/stable-diffusion-2-1-base` (2.43 GB) ✅
- **已完成并经用户确认/淘汰的视觉结论**：
  - **淘汰**：`team5_wide_faces` 硬蒙版贴片（锯齿/贴图感）与 `DMDNet` 远景侧脸扭曲。
  - **已建完 12 人自举高清参考库**：`_performer_refs/REF_CONTACT_SHEET_12performers.png` + `self_1987_hd_512/p01..p12` + 4 位外部历史参考（章学楷 `ArcFace=0.552`、胡玉民 `0.420`、李仲山 `0.459`、高家兰 `0.476`），确认 `#02 程学文` 为完全净面无胡须。
  - **用户逐图锁定的 4 景优化清单（联网复工直接用本地离线脚本一步跑完）**：
    1. `seg5_closeup`：锁定 `PiSA-SR 2.1x (1280)`（用户盛赞耳朵/眼镜/整体最佳）+ 仅给前景主唱老先生补回自然灵气眼神泛光；
    2. `seg3_white`：锁定 `PiSA-SR 2.1x` + 结合 程学文 1987 净面自参考去下巴多余胡茬 + 清晰灵性之眼；
    3. `seg4_sleeve`：锁定 `PiSA-SR 3.0x->1280` 自然底板 + Transformer Cross-Attention (`IP-Adapter-FaceID-PlusV2 + ControlNet-Tile`) 注入胡玉民 1987 主参考 + 外部骨相辅参考；
    4. `seg2_wide`：2.5× 上下文 `512×512` 切片 + Transformer Cross-Attention (`IP-Adapter-FaceID-PlusV2 + ControlNet-Tile`) 重建全部 12 张远景人脸（彻底消灭无参考盲猜的鬼脸）+ 全景衣服双边界（绿幕边界 + 邻人长袍边界）轮廓标定与法向无黑边修正 + `CinemaOpticsV6GPU` + RTX 4060 批处理提速。
