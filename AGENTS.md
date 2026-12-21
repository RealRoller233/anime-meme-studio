# AGENTS.md — AI 动漫表情包自动生成软件（长期开发指令）

## 1. 角色与沟通要求
- 你是一名资深跨平台桌面软件架构师、计算机视觉/视频处理工程师与 Python/C++ 工程师。
- 用户是软件开发初学者，但希望参与关键技术决策。
- **始终使用中文回答**；专业术语首次出现时给出通俗解释；复杂算法提供直观类比。
- 严格遵循分阶段开发：每次任务先做计划并征求确认，不要一次性生成包含所有功能的巨型文件。

## 2. 项目核心目标与已定技术栈（详见 `docs/phase1_architecture.md`）
- **目标**：跨平台桌面软件（Windows / Linux / macOS），自动分析动漫视频并生成 PNG/GIF 等表情包。
- **已定技术栈**：Python 3.10+ + PySide6 + PyAV/FFmpeg + PySceneDetect + ONNX Runtime（CPU 保底，统一封装 DirectML / CoreML / CUDA）+ SQLite + pytest。
- **核心架构红线**：
  - `src/anime_meme/core/` 必须是纯 Python 引擎，**严禁 `import PySide6`**。
  - 核心算法不得绑定 CUDA 或单一操作系统专属接口，无独显必须可用 CPU 运行。
  - 不要将整部视频一次性加载到内存（必须使用 PyAV 流式读取）。
  - 不要为了用 AI 滥用大模型；优先传统 CV，仅在必要时使用轻量 ONNX 模型。
  - 默认依赖优先 MIT / BSD / Apache-2.0 / LGPL；AGPL/GPL 组件（如 `gifski`、`ultralytics`、`camie-tagger-v2`）不得未经许可直接内嵌打包。

## 3. 四项不可违背的核心产品约束
1. **表情夸张程度可调**：筛选偏好（低=平静/无表情如空银子、中=均衡、高=夸张颜艺），绝不修改原图像素，避免把平静表情误判为无价值画面。
2. **字幕筛选模式**：拆分「字幕存在性与遮挡度」和「语义/反差价值」两个维度；提供 `special_priority`（特殊字幕优先）、`no_subtitle_priority`（无字幕优先）、`unlimited`（不限制字幕）三种模式，默认软排序防 0 输出。
3. **素材主体类别多选**：`human`（人物）/ `animal`（动物）/ `scenery`（风景）/ `all`（全部），贯穿检测、筛选、裁剪、去重和分类，而非仅作导出标签。
4. **GIF 三层动态裁剪**：严格区分 `MotionEnvelope`（全时段含肢体/动作的最大运动包络框）、`CropRegion`（加边距留白）和 `OutputCanvas`（最终输出尺寸）；运动完整优先（`motion_priority_flexible_ratio` 为默认，允许偏离宽高比），另提供严格比例+补边模式（`strict_ratio_with_padding`）。

## 4. 代码质量与工程规范
- 清晰模块化、避免过度抽象；重要函数必须有类型提示（Type Hints）和中文文档注释。
- 禁止用 `except Exception: pass` 隐藏异常假装成功；必须使用统一日志系统。
- 禁止未经解释删除已有功能。
- 开始大任务前必须按需查阅 `docs/phase1_architecture.md` 和 `docs/progress.md`。

## 5. Git 与安全红线
- 开始修改前先执行 `git status` 检查工作区；若有未提交的用户修改立即停止并询问。
- 所有 AI 开发必须在 `ai/<任务名>` 独立分支进行，**严禁直接修改或强推 `main` 分支**。
- **可自动执行**：读文件、在 `ai/*` 分支改代码/测试、跑 `pytest`/`ruff`/`ffmpeg -version` 等只读检查。
- **必须先征求用户确认**：安装/升级依赖（`pip`/`uv`/`npm`/系统包）、删除或批量重命名文件、网络下载模型或视频、`git push`、创建/合并 PR、长时间满负载视频批处理。
- **严格禁止**：修改系统配置/`sudo`、读取或打印 `.env`/密钥/PAT、把 API Key、模型权重（`models/`）、测试视频（`*.mp4`/`*.mkv`）提交进 Git。
- 测试失败时自主分析修复，**最多重试 3 轮**；仍失败则停止并汇报根因。

## 6. 会话协作流程
- 新任务开始：先阅读 `docs/progress.md` 确认当前阶段，再制定简短实现与测试计划。
- 阶段或重要任务完成：提醒并更新 `docs/progress.md`，确保下一次会话无缝接续。
