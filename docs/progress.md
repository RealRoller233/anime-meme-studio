# 项目开发进度与决策账本

## 当前状态
- **当前阶段**：Phase 2（MVP 基础闭环 / CLI）进行中 — 已完成核心配置、统一日志与异常基础设施层（分支 `ai/phase2-core-config`）
- **本地开发 Agent**：Google Antigravity
- **GitHub 仓库**：已关联 `origin`（`main` 分支受保护，仅允许通过 Pull Request 合并；PR #2 已合并）

## 已完成里程碑
- [x] Phase 1：技术可行性评估、技术栈选型、开源模型核实
- [x] Phase 1 v1.1：整合表情夸张度可调、字幕双维度筛选、主体类别多选、GIF 三层运动包络裁剪
- [x] 开发工作流设计：Antigravity + 独立 `ai/*` 分支 + GitHub 最小权限 + 跨平台 CI
- [x] Phase 2 冒烟测试（PR #2 已合并）：初始化 `pyproject.toml`（`src` 布局 + `dev` 组 `pytest`）、实现 `anime_meme.core.env_check` 与 4 项单元测试并全部通过；修复 `.github/workflows/ci.yml` 与文档围栏问题
- [x] Phase 2 核心基础设施层：实现 `exceptions.py`、`logging_setup.py`、`config.py`（`SelectionProfile` + `MediaExportProfile` + `AppConfig`）与 `configs/default_config.yaml`，固化 4 项核心产品约束与 `core/` 禁止导入 `PySide6` 守卫测试，38 项单元测试全部通过

## 关键技术决策记录
- **核心配置序列化方案**：选用 Python 标准库 `dataclasses` + `Enum` + `PyYAML>=6.0`（MIT），轻量跨平台、无编译扩展负担、校验逻辑透明清晰。

## 开发环境与待确认项
- [x] 主力操作系统与显卡型号：Arch Linux x86_64（KDE Plasma 6 Wayland，1.25x 缩放）、Intel Core i9-13900HX、NVIDIA GeForce RTX 4060 Laptop GPU（独显）+ Intel UHD（核显）、32 GB 内存（后续 ONNX Runtime 优先支持 CUDA 并在无独显环境平滑回退 CPU）
- [ ] 未来分发方向（个人自用 / 开源 / 闭源）
- [x] Python 3.10+ 与 FFmpeg 环境验证（Arch Linux，`.venv` 为 Python 3.12.16，系统 FFmpeg n9.1）

## 下一步任务（Phase 2 后续）
1. 实现视频流式读取与镜头切分模块（`src/anime_meme/core/video/`：PyAV 流式解码 + PySceneDetect 镜头切分，含合成测试视频的自动化单元测试）。
2. 实现基础低清便宜质检与自适应抽帧（剔除黑屏/极模糊帧）。
3. 补齐最小命令行入口（`cli.py`）与端到端 MVP 集成测试。
