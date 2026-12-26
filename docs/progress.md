# 项目开发进度与决策账本

## 当前状态
- **当前阶段**：**Phase 5B（可视化素材库与角色交互工作台 + 跨平台自定义 FFmpeg 路径设置）已完成**（分支 `ai/phase5b-library-and-ffmpeg`），待审查合并与桌面真机体验后推进 **Phase 6（底层性能优化专项 + 真实百分比进度条与 ETA 剩余时间）**
- **本地开发 Agent**：Google Antigravity
- **GitHub 仓库**：已关联 `origin`（`main` 分支受保护，仅允许通过 Pull Request 合并；PR #2 ~ #17 已合并）

## 已完成里程碑
- [x] Phase 1：技术可行性评估、技术栈选型、开源模型核实
- [x] Phase 1 v1.1：整合表情夸张度可调、字幕双维度筛选、主体类别多选、GIF 三层运动包络裁剪
- [x] 开发工作流设计：Antigravity + 独立 `ai/*` 分支 + GitHub 最小权限 + 跨平台 CI
- [x] Phase 2 冒烟测试（PR #2 已合并）：初始化 `pyproject.toml`（`src` 布局 + `dev` 组 `pytest`）、实现 `anime_meme.core.env_check` 与 4 项单元测试并全部通过；修复 `.github/workflows/ci.yml` 与文档围栏问题
- [x] Phase 2 核心基础设施层（PR #3 已合并）：实现 `exceptions.py`、`logging_setup.py`、`config.py`（`SelectionProfile` + `MediaExportProfile` + `AppConfig`）与 `configs/default_config.yaml`，固化 4 项核心产品约束与 `core/` 禁止导入 `PySide6` 守卫测试，38 项单元测试全部通过
- [x] Phase 2 视频流式读取与镜头切分（PR #4 已合并）：实现 `src/anime_meme/core/video/`（`VideoMetadata`、`DecodedFrame`、`SceneSegment`、`probe_video`、`iter_video_frames`、`detect_scenes`），使用 PyAV 动态合成测试视频完成自动化验证，全量 47 项单元测试 0 警告通过
- [x] Phase 2 便宜质检与混合自适应抽帧（PR #5 已合并）：实现 `src/anime_meme/core/vision/`（`QualityConfig`、`FrameQualityMetrics`、`SamplingConfig`、`SampledFrame`、`evaluate_frame_quality`、`compute_frame_motion`、`iter_adaptive_frames`），支持黑屏/白屏/纯色/模糊剔除（保护动漫平涂平静帧）、静止镜头低频保底与剧烈运动峰值补采，全量 54 项单元测试 0 警告通过
- [x] Phase 2 粗去重与静态图编码导出（PR #6 已合并）：实现 `src/anime_meme/core/dedup/`（SHA-256 + 基于 `cv2.dct` 的 64 位 pHash 粗去重器 `CoarseDeduplicator`）与 `src/anime_meme/core/encoding/`（基于 `Pillow>=11.2` 的静态图导出 `save_static_image`，默认 PNG 含 `PngInfo` 元数据，支持 JPEG/WebP/AVIF 与 LANCZOS 等比例缩小），全量 61 项单元测试 0 警告通过
- [x] Phase 2 端到端零 AI MVP 流水线与命令行入口（PR #7 已合并）：新增原画质按时间戳流式回取 `iter_frames_at_timestamps()`、端到端编排 `src/anime_meme/core/pipeline/`（`run_mvp_pipeline` + `manifest.json`）与 CLI（`src/anime_meme/cli.py` + `anime-meme` 命令注册），全量 64 项测试 0 警告通过
- [x] Phase 2.5 零 AI 防漏与转场去重优化（PR #8 已合并）：新增 Top-15% 局部高变化区运动检测、镜头起首稳定等待与中后段保底采样、全局亮暗/对比度对齐（消除淡入黑屏/淡出白屏转场的假运动峰值与半黑抢帧）、粗去重器 64×64 缩略图均值+标准差对齐 Top-5% 局部差分保护、CLI 微调参数与图片 `.gitignore` 防护，全量 70 项测试 0 警告通过
- [x] Phase 3A 跨平台 ONNX 推理与主体多选识别（PR #9 已合并）：新增 `src/anime_meme/core/anime_ai/`（Provider 自动解析与 CPU 回退、模型注册表与按需下载管理器、纯 NumPy/OpenCV Letterbox+NMS+YOLO 检测器与 WD-Tagger v3 推理器）与 `src/anime_meme/core/subject/`（`BoundingBox`、`SubjectDetection`、`FrameSubjectAnalysis`、`OnnxSubjectAnalyzer` 主类别+次标签路由与正脸优先），接入 `run_mvp_pipeline` 与 CLI（`anime-meme models list|download`、`extract --use-ai --subjects --device`），全量 79 项测试 0 警告通过
- [x] Phase 3B 智能居中原图留白与自定义高宽比裁剪（PR #10 已合并）：新增 `src/anime_meme/core/cropping/` 静态智能裁剪引擎，实现人物 `face+head` 实体聚合、4 种多人策略（`primary` / `union` / `index` / `each`）、真实原图背景留白与撞边自动顺移；同步修复拟人化动物（如《日常》坂本先生）误检 `human`/`scenery` 问题并自动重标误检框为 `animal`，全量 89 项测试 0 警告通过
- [x] Phase 3C 动图 GIF 编码与三层动态裁剪闭环（PR #11 已合并）：新增 `src/anime_meme/core/cropping/dynamic.py`（严格区分 `MotionEnvelope` → `CropRegion` → `OutputCanvas` 三层，含去全局平移相位相关、跨步基准帧运动热区与人宠互动自动合框）、`src/anime_meme/core/vision/clip_selector.py`（帧级硬切二次守门防同背景正反打串镜头 + 高召回「短/中纯镜头整段保留、长镜头 35% 重叠滑窗、Top-3% 精细局部运动捕捉」）、`src/anime_meme/core/encoding/animated_encoder.py`（FFmpeg 单进程 `scale=...:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse` 高画质 GIF + Animated WebP / APNG，默认 15 fps / 640px 上限 / 不限体积画质优先，可选 `--max-size-mb` 梯度降级重试）、`src/anime_meme/core/pipeline/gif_pipeline.py` 与 CLI `anime-meme extract-gif`（默认统一筛选 `human,animal` 人物+动物，保留 `--subjects` 高级覆盖），全量 104 项测试 0 警告通过
- [x] Phase 4A 表情夸张程度偏好与精排打分（PR #12 已合并，核心产品约束 1）：新增 `src/anime_meme/core/scoring/`（`EmotionCategory` 9 类情绪枚举、`ExpressionScore`、透明可解释 `EXPRESSION_TAG_LEXICON` 词典、钟形匹配函数 `exp(-(I-P)^2/(2σ^2))` 与 GIF 多帧反差聚合 `aggregate_clip_expression`）；`FrameSubjectAnalysis` 保留全量 `tag_scores` 防前 12 位截断丢失表情标签；接入静图 `run_mvp_pipeline`、动图 `run_gif_pipeline`（含轻量元数据流式精排、PNG/manifest 元数据写入）与 CLI `--expression-preset` / `--expression-preference` / `--emotions`；同步修正静态图 `extract` 默认主体不被误改为 `human,animal`，全量 112 项测试 0 警告通过
- [x] Phase 4B 字幕双维度筛选（PR #13 已合并，核心产品约束 2）：新增核心依赖 `pysubs2>=1.7`（MIT）与可选 `ocr` 组（`rapidocr-onnxruntime>=1.4`，Apache-2.0）；新增 `src/anime_meme/core/subtitle/`，支持「显式外挂 > 显式内嵌轨 `--subtitle-track` > 同目录自动发现（优先 `.ass` 与中文轨）> MKV/MP4 多轨内嵌文本软字幕智能优选（避让 Signs/注释轨、中文标题识别简中>繁中>日文，优雅跳过 PGS 位图）> 零模型传统 CV 底部硬字幕带估算 / 可选 RapidOCR 适配器」；新增 `anime-meme subtitles <video>` 像播放器一样列出全部内嵌轨，以及可选跨平台软字幕烧录 `renderer.py`（`--burn-subtitle` / `--subtitle-font`，先裁剪后渲染白字黑边、GIF 逐帧时间轴同步切台词，默认关闭不改原图）；严格拆分维度 A 与维度 B 并接入静图/动图流水线与三模式软排序；`.gitignore` 新增 `test_*/` 忽略规则，全量 122 项测试 0 警告通过（含 macOS FFmpeg 缺少 `libwebp` 时自动回退 Pillow 原生 Animated WebP 编码保障）
- [x] Phase 4C-1 本地 SQLite 素材库与秒级重裁/重编码（PR #14 已合并）：零新增依赖（使用 Python 标准库 `sqlite3` WAL 模式）；新增 `src/anime_meme/storage/`（`videos` / `characters` / `assets` 三表与索引、`LibraryStore` 幂等入库、番剧/类型/主体/情绪/表情区间/字幕台词/角色名多维组合检索、角色命名合并、软删除恢复与批量导出）与 `src/anime_meme/services/reprocess.py`（不重跑视频扫描与 ONNX 模型，按库内原视频路径+时间戳+检测框秒级重裁静图、重编 GIF/WebP 并支持补烧字幕）；CLI `extract` / `extract-gif` 新增 `--db` 自动入库并新增 `anime-meme library` 全套子命令，全量 126 项测试 0 警告通过
- [x] Phase 4C-2 跨镜头动漫角色聚类（CCIP ONNX）与按人物名称筛选（PR #15 已合并）：零新增 Python 依赖；在 `registry.py` 注册开源模型 `ccip`（`deepghs/ccip_onnx` 的 `ccip-caformer-24-randaug-pruned`，OpenRAIL，按需下载）；新增 `src/anime_meme/core/anime_ai/ccip.py`（384×384 ImageNet 预处理、`CcipOnnxExtractor` 特征提取与 `model_metrics.onnx`/余弦距离矩阵、纯 NumPy 平均连接凝聚层次聚类 UPGMA）与 `src/anime_meme/services/character_clustering.py`（严格跳过纯动物与风景，支持全自动无监督聚类 `cluster_library_characters` 与单张参考图定向认人 `match_library_character_by_reference`，并写入 SQLite `characters` 表）；CLI 新增 `library cluster-characters` 与 `library match-character`，打通按人物名称筛选全集静图与动图，全量 132 项测试 0 警告通过
- [x] Phase 5A PySide6 跨平台桌面 GUI 工作台（PR #16 已合并）：`pyproject.toml` 新增可选 `gui = ["PySide6>=6.7"]` 组与 `anime-meme-gui` 桌面入口（`core/` 始终保持纯 Python 严禁导入 `PySide6`）；新增 `src/anime_meme/ui/`（纯 Python 状态与配置映射 `state.py`、通用后台 `QThread` 与实时日志桥接 `workers.py`、支持拖放视频与自动扫描 MKV 多轨内嵌字幕及同目录外挂字幕的「视频提取工作台」`extract_tab.py`、展示环境与 4 个内置模型一键后台下载的「环境与模型管理」`models_tab.py` 及主窗口 `main_window.py` / `app.py`）；同步落定用户真机反馈 4 项交互优化（勾选「全部」自动联动人物/动物/风景三项、新增表情夸张度 `ExpressionPreset.UNLIMITED`「不区分」模式、未检测到字幕时字幕筛选栏自动置灰并默认按无字幕处理、以及「清空全部非必选项」一键按钮），全量 137 项测试 0 警告通过（含 PySide6 offscreen 冒烟测试）
- [x] Phase 5A 动图主体精细化（PR #17 已合并）：动态表情包全链路禁用风景（`scenery`）主体——GUI 切换动图模式时自动隐藏风景复选框且「全部」仅联动人物+动物，`ExtractTaskSpec`、`run_gif_pipeline()` 与 CLI `extract-gif` 显式拒绝 `scenery` 并将 `all` 自动收窄为 `(human, animal)`（静态表情包保持四项多选不变），全量 138 项测试 0 警告通过
- [x] Phase 5B 可视化素材库与角色交互工作台 + 自定义 FFmpeg 路径设置（分支 `ai/phase5b-library-and-ffmpeg`）：新增纯 Python 跨平台用户偏好持久化 `src/anime_meme/core/user_settings.py` 与统一 FFmpeg 解析/校验 `src/anime_meme/core/ffmpeg_utils.py`（全面接入环境自检、动图编码与内嵌字幕抽取，Linux 零配置自动使用系统 `ffmpeg`，Windows / macOS 可在「环境与模型管理」页选择并持久化自定义路径）；新增纯 Python 素材库状态与重裁封装 `src/anime_meme/ui/library_state.py` 及 PySide6「素材库与角色工作台」`src/anime_meme/ui/library_tab.py`（替换占位页，实现缩略图网格、静态高清与 `QMovie` 动态 GIF 实时循环播放、安全释放句柄防 Windows 文件锁、多维筛选栏、单图/动图秒级重裁预览、CCIP 全库自动聚类与参考图定向认人、角色改名/多选合并聚类（支持单击勾选 + Shift 区间连选 + 原子批量合并）/删除/清空分组/移出误分素材及持久选中态修复、批量导出/软删除/恢复，并与提取工作台自动入库联动刷新），全量 144 项测试 0 警告通过

## 关键技术决策记录
- **核心配置序列化方案**：选用 Python 标准库 `dataclasses` + `Enum` + `PyYAML>=6.0`（MIT），轻量跨平台、无编译扩展负担、校验逻辑透明清晰。
- **视频解码与镜头切分方案**：选用 `PyAV`（`av>=13.0`）流式生成器逐帧解码 + `PySceneDetect`（`scenedetect>=0.6.4`，显式指定 `backend="pyav"`，`AdaptiveDetector` 默认）。实测 `scenedetect 0.7.4` 已直接依赖 `opencv-python`，为避免同一虚拟环境中 `opencv-python` 与 `opencv-python-headless` 互相覆写 `cv2`，`pyproject.toml` 暂不重复声明 `opencv-python-headless`。
- **低清质检与自适应抽帧方案**：复用 OpenCV + NumPy 在 `320px` 归一化宽度下计算亮度均值/标准差与拉普拉斯方差，采用单遍流式扫描 + 场景指针推进 + 常量级单帧灰度缓存；Phase 2.5 补充局部 Top-15% 运动峰值检测、镜头起首 0.25s 稳定窗口与中后段保底采样，并引入全局亮暗/对比度线性对齐与淡入等待。
- **粗去重与静态图导出方案**：直接复用 OpenCV `cv2.dct` 实现标准 64 位 DCT pHash + `hashlib.sha256` 构成两级粗去重，并配 64×64 缩略图均值+标准差对齐 Top-5% 局部差分保护；静态图编码使用 `Pillow>=11.2`（MIT-CMU），支持 PNG/JPEG/WebP/AVIF 与 LANCZOS 缩放。
- **跨平台 AI 推理与主体识别方案**：采用纯 `onnxruntime>=1.19`（MIT，CPU 保底；可选组预留 `cuda`/`directml`）+ `huggingface-hub>=0.25`（Apache-2.0）薄封装，选用 `deepghs/anime_face_detection`（MIT）、`deepghs/anime_head_detection`（MIT）与 `SmilingWolf/wd-vit-tagger-v3`（Apache-2.0），支持 `no_humans` 语义否决拟人化动物误检并自动重标动物框。
- **智能居中原图留白裁剪方案**：先将同人重叠 `face+head` 聚合为独立实体并从左到右编号，再按「原图背景留白外扩 → 目标高宽比只扩不压 → 撞边向内顺移」保证默认 100% 真实原图零变形；多人策略支持 `primary` / `union` / `index` / `each`。
- **动图 GIF 编码与三层动态裁剪方案**：零新增 Python 依赖，调用系统 FFmpeg 单进程滤镜图（`scale=W:H:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse`，无需写临时调色板，默认 15 fps / 640×640 上限 / `gif_max_size_mb=None` 画质优先，显式传预算时再自动梯度降级，严禁内嵌 AGPL 的 `gifski`）；严格按 `MotionEnvelope` → `CropRegion` → `OutputCanvas` 三层执行；选段采用「双重硬切守门（HSV 直方图 + 空间结构 NCC + 摇镜平移对齐保护）+ 短/中单镜头整段保留 + 长镜头重叠滑窗 + Top-3% 精细局部运动」高召回策略，`extract-gif` 默认统一筛选人物与动物并自动合框保护人宠互动场景。
- **表情夸张程度偏好评分方案（Phase 4A）**：零新增依赖与模型，直接复用已安装的 `wd_vit_tagger_v3` 全量候选标签（`tag_scores`）；通过加权词典映射连续夸张强度 `I ∈ [0, 1]` 与 9 类情绪，采用钟形匹配曲线 `exp(-(I-P)^2/(2σ^2))` 贴合 `low(0.15) / medium(0.50) / high(0.85)` 或任意连续滑杆偏好，绝不修改原图像素、绝不将平静三无表情判为废帧，且仅作用于人物（动物与纯风景中性放行）；动图额外计算全段反差跨度 `dynamic_contrast`。
- **字幕双维度筛选方案（Phase 4B）**：引入纯 Python 轻量依赖 `pysubs2>=1.7`（MIT）解析外挂与内嵌 ASS/SRT 软字幕并自动剔除 OP/ED/Staff 行与矢量绘图指令；硬字幕默认提供零模型 OpenCV 底部笔画边缘密度检测兜底，可选组 `ocr` 预留 `rapidocr-onnxruntime`（Apache-2.0）适配器；维度 A（存在性/遮挡率/压脸判定）与维度 B（短句/标点/梗词/表情反差加分）严格解耦，默认软排序防 0 输出。
- **本地 SQLite 素材库与秒级重处理方案（Phase 4C-1）**：零新增第三方依赖，基于标准库 `sqlite3`（开启 `foreign_keys` 与 `WAL` 模式）构建 `videos` / `characters` / `assets` 三表并在 `file_path` 上做幂等 UPSERT；通过保存源视频路径、精确时间戳、边界框与运动包络框 JSON，实现无需重跑全片扫描与 ONNX 模型的秒级重裁、改比例、补烧字幕与动图重编。
- **跨镜头动漫角色聚类方案（Phase 4C-2）**：零新增 Python 依赖，注册 `deepghs/ccip_onnx`（`ccip-caformer-24-randaug-pruned`，OpenRAIL，按需下载）；纯 NumPy 实现 UPGMA 平均连接凝聚层次聚类，严格仅对人物素材提取单人裁剪特征（自动跳过动物与纯风景），同时提供「无监督自动聚类 + 改名/合并」与「单张参考图一键定向认人」双模式。
- **跨平台桌面 GUI 架构方案（Phase 5A）**：`PySide6>=6.7`（LGPL-3.0）置于 `pyproject.toml` 的 `gui` 可选组，保持三端无头 CI 轻量且稳定；`ui/state.py` 维持纯 Python 便于跨平台全量单测；耗时视频提取、字幕轨探测与模型下载全部在 `QThread` 后台线程执行并通过 `QtLogHandler` 信号槽实时推送日志，确保主界面永不卡死。
- **素材库浏览器与自定义 FFmpeg 持久化方案（Phase 5B）**：采用 Qt 原生 `QListWidget (IconMode)` 缩略图网格 + `QMovie` 动图播放器（避免引入重型 WebEngine），切换选中项、删除或关闭窗口前主动停止并释放 `QMovie` 句柄防止 Windows 文件锁；FFmpeg 解析按 `显式参数 > 运行期设置 > ANIME_MEME_FFMPEG 环境变量 > 跨平台 settings.json > 系统 PATH` 统一收口，兼顾 Linux 零配置与 Windows/macOS 便携版 FFmpeg。

## 开发环境与待确认项
- [x] 主力操作系统与显卡型号：Arch Linux x86_64（KDE Plasma 6 Wayland，1.25x 缩放）、Intel Core i9-13900HX、NVIDIA GeForce RTX 4060 Laptop GPU（独显，驱动 620.85.02）+ Intel UHD（核显）、32 GB 内存（后续可按需在本机 `.venv` 选用 `onnxruntime-gpu` 开启 CUDA 加速，同时保持 CPU 保底）
- [ ] 未来分发方向（个人自用 / 开源 / 闭源）
- [x] Python 3.10+ 与 FFmpeg 环境验证（Arch Linux，`.venv` 为 Python 3.12.16，系统 FFmpeg n9.1）

## 下一阶段路线（Phase 6 → Phase 7，已纳入用户规划）
1. **Phase 6 — 底层性能优化专项 + 真实百分比进度条与 ETA 剩余时间**：
   - 在核心抽取/选段/推理/编码流水线接入统一进度回调 `progress_callback(stage, current, total)` 与滑动平均 **ETA 剩余时间估算**，驱动界面真实百分比进度条；
   - **ONNX 批量推理（Batch=8/16）** 与 GPU 加速（CUDA / DirectML / CoreML）吞吐优化；
   - **GIF 有界多进程并发 FFmpeg 编码**与视频解码/Seek 减冗余（可选硬件解码 NVDEC / VAAPI / VideoToolbox / D3D11VA）；
   - GUI 异步缩略图缓存池与端到端性能基准测试脚本（Benchmark）。
2. **Phase 7 — Release 发布准备、帮助/关于/更新检查与多平台打包分发**：
   - 新增「帮助文档」「关于」（版本、开源协议、仓库致谢）页面，以及基于 GitHub Releases API 的**手动检查更新 + 可选启动自动检查更新**；
   - 跨平台二进制打包与发行版适配：Windows 安装包/便携 ZIP、macOS `.app`/`.dmg`、**Arch Linux 标准 `PKGBUILD`**、以及面向 Ubuntu / Fedora 等发行版的通用 **AppImage** 与 `.deb` / `.rpm` 构建脚本及 GitHub Actions Release 自动发布流水线。
