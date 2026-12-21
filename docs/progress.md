# 项目开发进度与决策账本

## 当前状态
- **当前阶段**：Phase 2（MVP 基础闭环 / CLI）进行中 — 已完成工作流冒烟测试（分支 `ai/phase2-smoke-test`）
- **本地开发 Agent**：Google Antigravity
- **GitHub 仓库**：已关联 `origin`（`main` 分支受保护，仅允许通过 Pull Request 合并）

## 已完成里程碑
- [x] Phase 1：技术可行性评估、技术栈选型、开源模型核实
- [x] Phase 1 v1.1：整合表情夸张度可调、字幕双维度筛选、主体类别多选、GIF 三层运动包络裁剪
- [x] 开发工作流设计：Antigravity + 独立 `ai/*` 分支 + GitHub 最小权限 + 跨平台 CI
- [x] Phase 2 冒烟测试：初始化 `pyproject.toml`（`src` 布局 + `dev` 组 `pytest`）、实现 `anime_meme.core.env_check` 与 4 项单元测试并全部通过；修复 `.github/workflows/ci.yml` 与文档围栏问题

## 待确认项（用户启动 Phase 2 时补充）
- [ ] 主力操作系统与显卡型号（CPU / CUDA / DirectML / CoreML）
- [ ] 未来分发方向（个人自用 / 开源 / 闭源）
- [x] Python 3.10+ 与 FFmpeg 环境验证（Arch Linux，`.venv` 为 Python 3.12.16，系统 FFmpeg n9.1）

## 下一步任务（Phase 2 后续）
1. 实现 `src/anime_meme/core/config.py`（`SelectionProfile` + `MediaExportProfile`）、统一日志（`logging_setup.py`）与异常模块（`exceptions.py`）。
2. 实现视频流式读取与镜头切分（PyAV + PySceneDetect）。
3. 补齐最小命令行入口（`cli.py`）与基础集成测试。
