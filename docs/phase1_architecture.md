# 第一阶段设计蓝图（v1.1 存档）

本文档沉淀第一阶段可行性研究、技术选型、修订需求和分阶段路线图，作为后续开发的单一事实来源。

## 一、已核实的开源组件与模型清单

### 成熟可用（优先选用）
- GUI：`PySide6`（LGPL-3.0，动态链接）
- 视频解码/复用：`PyAV` (`PyAV-Org/PyAV`, BSD-3-Clause；注意轮子内嵌 FFmpeg 的 GPL 组件边界) + FFmpeg CLI
- 镜头切分：`PySceneDetect` (`Breakthrough/PySceneDetect`, BSD-3-Clause；`AdaptiveDetector` 等)；可选进阶 `soCzech/TransNetV2`（MIT）
- 动漫检测与工具集：`deepghs/imgutils`（MIT），含 `anime_head_detection`（MIT，最稳）、`anime_face_detection`（MIT）、`anime_person_detection`（MIT）、`lpips`
- 动漫人脸关键点：`hysts/anime-face-detector`（MIT，衍生代码 Apache-2.0，safetensors）
- 角色特征聚类：`deepghs/ccip_onnx`（OpenRAIL，仅单人裁剪图，默认无监督聚类为角色 A/B/C，供用户手动改名合并）
- 动漫多标签/表情/主体识别：`SmilingWolf/wd-vit-tagger-v3` / `wd-swinv2-tagger-v3` / `wd-eva02-large-tagger-v3`（Apache-2.0，ONNX）
- 通用动物定位辅助：`RT-DETRv2` ONNX（Apache-2.0）
- 多目标跟踪：`roboflow/supervision`（MIT）+ `roboflow/trackers`（Apache-2.0，含 `ByteTrackTracker`）
- 跨平台推理：`microsoft/onnxruntime`（MIT，支持 CPU / DirectML / CoreML / CUDA）
- 软字幕解析：`tkarabela/pysubs2`（MIT）+ `PyAV` `SubtitleStream`
- 硬字幕 OCR：`RapidAI/RapidOCR`（Apache-2.0，ONNX Runtime，使用 PaddleOCR Apache-2.0 权重；避免实验性 Indra 权重）
- 去重：`JohannesBuchner/imagehash`（BSD-2-Clause）/ `idealo/imagededup`（Apache-2.0）+ SSIM
- 图片编码：`Pillow`（MIT-CMU；11.2+ 内置 AVIF）
- 可选背景抠图：`SkyTNT/anime-segmentation`（Apache-2.0）

### 授权/局限提醒（不作为默认内嵌依赖）
- `ImageOptim/gifski`：AGPL-3.0-or-later（仅作用户自装外部 CLI 可选后端）
- `Fuyucch1/yolov8_animeface`：`ultralytics` 库为 AGPL-3.0（若用权重应转 ONNX）
- `Camais03/camie-tagger-v2`：GPL-3.0（仅作进阶插件）
- `skytnt/anime-aesthetic`：使用前需复核模型卡片授权说明
- `QwenLM/Qwen3-VL`（Apache-2.0）：仅限 Phase 8 对少量 Top 候选复核，严禁逐帧调用

## 二、核心流水线设计（漏斗式级联筛选）
1. **流式解码 / 镜头切分 / 软字幕读取**：PyAV + PySceneDetect + pysubs2
2. **混合自适应抽帧 + 便宜质检**：低清初筛、剔除黑屏/极模糊帧，静止镜头低频采样、剧烈变化峰值补采
3. **主体类别路由（多选）**：
   - `human`：头/身检测 + ByteTrack + 表情强度匹配 + CCIP 聚类
   - `animal`：WD 动物标签 + 可选 RT-DETRv2 定位 + 运动热区兜底（跳过 CCIP）
   - `scenery`：无人类标签 + 构图/色彩/光影评分（跳过人脸与 CCIP）
4. **粗去重**：SHA-256 + 全图 pHash
5. **表情强度与字幕双维度分析**：
   - 表情强度 `I ∈ [0,1]` vs 用户偏好 `P ∈ [0,1]` 采用钟形匹配 `exp(-(I-P)^2 / (2σ^2))`（低=0.15, 中=0.50, 高=0.85）
   - 字幕维度 A（存在性/遮挡率）与维度 B（文本价值/反差加分）完全解耦
6. **精去重**：静态差分保护去重（保护微表情差分）+ 动态 GIF 时序签名（Temporal IoU + 关键帧序列/DTW）
7. **裁剪与输出**：
   - GIF 三层：`MotionEnvelope`（头/身跟踪并集 + 去全局平移运动差分热区补偿）→ `CropRegion`（留白边距）→ `OutputCanvas`（柔性比例优先 或 严格比例+填充）
   - 默认静态 PNG（扩展 JPEG/WebP/AVIF），默认动态 GIF（FFmpeg palettegen/paletteuse，扩展 Animated WebP/APNG，含文件大小预算自动降级重试）
8. **SQLite 元数据存储**：支持秒级重新裁剪与重新编码，无需重跑视频分析。

## 三、六个歧义点的已定默认策略
1. 表情夸张度滑杆仅作用于人物；三档快捷按钮（低/中/高）+ 连续滑杆（0.0～1.0），默认 `medium (0.50)`。
2. 特殊字幕评估默认采用透明规则+反差评分（短句、标点、词库、表情-台词反差）；Phase 8 再可选接本地 LLM/VLM。
3. 字幕优先级：外挂字幕 > 内嵌文本软字幕 > 硬字幕 OCR。
4. 多选主体类别时允许“主类别 + 次标签”。
5. 柔性模式下用户分辨率视为外接框上限；严格模式下严格等于目标比例并扩图/补边。
6. 字幕过滤默认“软排序优先 + 可选严格剔除开关”，防止全硬字幕番剧输出 0 张。

## 四、推荐目录结构
```text
anime-meme-studio/
├── AGENTS.md
├── pyproject.toml
├── README.md
├── .gitignore
├── docs/
│   ├── phase1_architecture.md
│   └── progress.md
├── configs/
│   ├── default_config.yaml
│   └── presets/
├── src/anime_meme/
│   ├── __init__.py
│   ├── cli.py
│   ├── core/
│   │   ├── config.py          # SelectionProfile + MediaExportProfile
│   │   ├── logging_setup.py
│   │   ├── exceptions.py
│   │   ├── video/
│   │   ├── subtitle/
│   │   ├── subject/
│   │   ├── vision/
│   │   ├── anime_ai/
│   │   ├── scoring/
│   │   ├── cropping/
│   │   ├── dedup/
│   │   ├── encoding/
│   │   └── pipeline/
│   ├── storage/
│   ├── services/
│   └── ui/
├── models/                    # 不提交 Git
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
└── scripts/
```

