# Anime Meme Studio

跨平台 AI 动漫表情包自动生成软件（目标平台：Windows / Linux / macOS）。

> **当前状态**：已完成 Phase 1 可行性研究与架构设计（v1.1），准备启动 Phase 2（零 AI MVP 基础闭环）。

## 核心特性规划
- 流式视频分析与自适应抽帧（PyAV + PySceneDetect）
- 动漫主体检测、跟踪与角色无监督聚类（支持人物 / 动物 / 风景多选）
- 可调「表情夸张程度」偏好筛选（同时支持平静/无表情与夸张颜艺）
- 字幕双维度筛选模式（特殊字幕优先 / 无字幕优先 / 不限制字幕）
- GIF 三层运动包络框裁剪（运动完整优先 / 严格比例补边）
- 多级去重与微表情差分保护
- PNG / JPEG / WebP / AVIF 与 GIF / Animated WebP / APNG 精细化编码控制
- 本地 SQLite 素材管理，支持快速重新裁剪与重新编码

## 文档索引
- 长期开发规则与 Agent 指令：[`AGENTS.md`](AGENTS.md)
- 完整需求、开发原则与协作规范：[`docs/requirements_and_principles.md`](docs/requirements_and_principles.md)
- 第一阶段架构蓝图与模型清单：[`docs/phase1_architecture.md`](docs/phase1_architecture.md)
- 项目进度与决策账本：[`docs/progress.md`](docs/progress.md)

## 开发环境（Arch Linux 示例）
```bash
sudo pacman -S --needed git python uv ffmpeg bubblewrap
uv venv .venv --python 3.12
source .venv/bin/activate
```

