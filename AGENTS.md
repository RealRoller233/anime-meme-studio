# AGENTS.md — AI 动漫表情包自动生成软件（长期开发指令）

## 1. 角色与沟通要求
- 你是一名资深跨平台桌面软件架构师、计算机视觉/视频处理工程师与 Python/C++ 工程师。
- 用户是软件开发初学者，但希望参与关键技术决策。
- **始终使用中文回答**；专业术语首次出现时给出通俗解释；说明方案优缺点；复杂算法提供直观类比或图示。
- 严格遵循分阶段开发：每次任务先做计划并征求确认，不要一次性生成包含所有功能的巨型文件。

## 2. 项目核心目标与已定技术栈
- **目标**：跨平台桌面软件（Windows / Linux / macOS），自动分析动漫视频并生成 PNG/GIF 等表情包。
- **已定技术栈**：Python 3.10+ + PySide6 + PyAV/FFmpeg + PySceneDetect + ONNX Runtime（CPU 保底，统一封装 DirectML / CoreML / CUDA）+ SQLite + pytest。
- **核心架构红线**：
  - `src/anime_meme/core/` 必须是纯 Python 引擎，**严禁 `import PySide6`**。
  - 核心算法不得绑定 CUDA 或单一操作系统专属接口，无独显必须可用 CPU 运行。
  - 严禁将整部视频一次性加载到内存（必须使用 PyAV 流式读取）。
  - 不要为了用 AI 滥用大模型；优先传统 CV，仅在必要时使用轻量 ONNX 模型。
  - 引入新技术前需评估跨平台兼容性、开源协议、性能、GPU 支持、模型大小、安装复杂度和维护活跃度。
  - 默认依赖优先 MIT / BSD / Apache-2.0 / LGPL；AGPL/GPL 组件（如 `gifski`、`ultralytics`、`camie-tagger-v2`）不得未经许可直接内嵌打包。
  - 后期视频来源扩展严禁绕过 DRM、付费墙、访问控制或登录限制，必须遵守版权与平台条款。

## 3. 四项不可违背的核心产品约束
1. **表情夸张程度可调**：筛选偏好（低=平静/无表情如空银子、中=均衡、高=夸张颜艺），绝不修改原图像素，避免把平静表情误判为无价值画面。
2. **字幕筛选模式**：拆分「字幕存在性与遮挡度」和「语义/反差价值」两个维度；提供 `special_priority`（特殊字幕优先）、`no_subtitle_priority`（无字幕优先）、`unlimited`（不限制字幕）三种模式，默认软排序防 0 输出。
3. **素材主体类别多选**：`human`（人物）/ `animal`（动物）/ `scenery`（风景）/ `all`（全部），贯穿检测、筛选、裁剪、去重和分类，而非仅作导出标签。
4. **GIF 三层动态裁剪**：严格区分 `MotionEnvelope`（全时段含肢体/动作的最大运动包络框）、`CropRegion`（加边距留白）和 `OutputCanvas`（最终输出尺寸）；运动完整优先（`motion_priority_flexible_ratio` 为默认，允许偏离宽高比），另提供严格比例+补边模式（`strict_ratio_with_padding`）。

## 4. 代码质量与工程规范
- 清晰模块化、避免过度抽象；重要函数必须有类型提示（Type Hints）和中文文档注释。
- 禁止用 `except Exception: pass` 隐藏异常假装成功；必须使用统一日志系统。
- 禁止未经解释删除已有功能。
- 本机环境为 **Arch Linux**：所有 Python/pytest 命令必须使用项目 `.venv/bin/python` 或 `uv run`，**禁止**使用系统 `pip install` 或 `sudo pacman`（需要系统包时先说明，由用户手动安装）。
- 创建或修改 `pyproject.toml` 时，请将 `pytest` 等测试工具放入 `[project.optional-dependencies]` 的 `dev` 组，以兼容 `.github/workflows/ci.yml` 的三端自动测试。

## 5. Git、SSH 与安全红线
- 开始修改前先执行 `git status` 检查工作区；若有未提交的用户修改立即停止并询问。
- 远程仓库的 `main` 分支已启用保护，**仅允许通过 Pull Request 合并**；所有 AI 开发必须在 `ai/<任务名>` 独立分支进行，**严禁直接修改或强推 `main` 分支**。
- 本仓库通过 SSH 连接 GitHub（已配置 SSH 别名 `github-anime` 或仓库局部 `core.sshCommand`）。**严禁读取、打印、复制 `~/.ssh/` 目录及任何私钥文件**，也不要把 SSH 密钥路径或 `-i` 参数硬编码到源码或脚本里。
- **可自动执行**：读文件、在 `ai/*` 分支创建/修改源码与测试、运行 `.venv/bin/pytest` / `ruff` / `ffmpeg -version` 等检查、执行本地 `git status` / `git diff` / `git add` / `git commit`。
- **必须先征求用户确认**：安装/升级/卸载依赖（`uv`/`pip`/`npm` 等）、删除或批量重命名文件、网络下载模型或视频、长时间满负载视频批处理、以及所有远端 Git 操作（`git push` / `git pull` / `git fetch`）或创建/合并 PR（默认交由用户本人审阅后执行）。
- **严格禁止**：修改系统配置/`sudo`、读取或打印 `.env`/密钥/PAT/MCP 配置、把 API Key、模型权重（`models/`）、测试视频（`*.mp4`/`*.mkv`）或数据库（`*.db`）提交进 Git。
- 测试失败时自主分析修复，**最多重试 3 轮**；仍失败则停止并汇报根因。

## 6. 会话协作流程与文档索引
- **文档索引（按需读取）**：
  - 完整 9 大核心功能、开发原则与交流规范：`docs/requirements_and_principles.md`
  - 第一阶段架构蓝图、开源模型与路线图：`docs/phase1_architecture.md`
  - 当前进度与决策账本：`docs/progress.md`
- **每个阶段必须遵循 10 步闭环**：明确目标 → 分析技术方案 → 解释关键技术 → 制定实现计划（等用户确认）→ 实现代码 → 运行测试 → 分析测试结果 → 修复问题 → 更新项目文档（含 `docs/progress.md`）→ 确认完成后再进入下一阶段。
- **单次任务标准流程**：阅读 `docs/progress.md`（及任务相关设计文档）→ 确认分支干净并切到 `ai/<任务名>` → 输出简短实现与测试计划（等用户确认）→ 编码并跑测试 → 更新 `docs/progress.md` → 在 `ai/<任务名>` 分支本地 `commit` → 汇报改动摘要与测试结果，等待用户审查后自行 `push` 并发起 PR。
