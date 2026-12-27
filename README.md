# Anime Meme Studio

跨平台 AI 动漫表情包自动生成桌面软件（支持 **Windows / Linux / macOS**，采用 **GNU GPLv3** 协议开源）。

> **当前状态**：**v0.2.0** — 跨平台系统级桌面安装就绪（Windows 安装包/便携包、macOS `.dmg`、Arch `PKGBUILD`、Ubuntu `.deb`、Fedora `.rpm`、Linux `AppImage`），内置纯标准库流式模型下载与全平台 FFmpeg 自动检测。

## 核心特性
- **流式视频分析与防漏抽帧**：基于 PyAV 多线程流式解码 + PySceneDetect 镜头切分，严禁整片载入内存；内置淡入淡出防误采与局部差分保护。
- **主体类别多选（人物 / 动物 / 风景 / 全部）**：基于本地轻量 ONNX 模型（CPU 保底，自动适配 CUDA / DirectML / CoreML），支持拟人化动物误检否决；动态 GIF 模式自动排除纯风景聚焦人物与动物动作。
- **可调「表情夸张程度」偏好**：支持 **不区分 / 低（平静三无）/ 中（均衡）/ 高（夸张颜艺）** 及 `0.0 ~ 1.0` 连续滑杆与 9 类情绪过滤，绝不修改原图像素、绝不把平静三无脸判为废帧。
- **字幕双维度筛选与软字幕烧录**：自动探测 MKV 多轨内嵌软字幕与同目录 `.ass / .srt` 外挂字幕，拆分「存在性与遮挡度」与「吐槽语义反差价值」，提供 `special_priority` / `no_subtitle_priority` / `unlimited` 三模式与可选白字黑边字幕烧录。
- **静态智能居中留白裁剪 & GIF 三层动态裁剪**：静图与动图均支持自定义高宽比（如 `1:1` / `4:3` / `3:4` / `16:9`）与真实原图留白；GIF 严格区分 `MotionEnvelope -> CropRegion -> OutputCanvas`，支持运动完整优先（默认）与严格比例补边模式，采用 FFmpeg Lanczos 调色板并发高画质编码。
- **可视化素材库、秒级重裁与 CCIP 角色聚类**：本地 SQLite 资产管理、静图/动图实时播放预览、秒级免 AI 重裁重编、CCIP 跨镜头角色自动聚类、多选合并聚类（含 `Shift` 连选与即时预览）、单张参考图定向认人、批量导出精选与回收站恢复。
- **高性能与可控体验**：ONNX 微批推理（Batch=8）、有界并发 FFmpeg 编码、异步缩略图缓存池、真实百分比进度条与 EWMA 平滑 ETA 剩余时间，以及协作式 **「暂停 / 继续 / 停止」** 控制。

## 快速开始（从源码运行）

### Linux（Arch Linux 示例）
```bash
sudo pacman -S --needed git python uv ffmpeg
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[gui,dev]"

# 启动桌面工作台
.venv/bin/anime-meme-gui

# 或使用命令行 CLI
.venv/bin/anime-meme --help
```

### Windows / macOS
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[gui]"
.venv/bin/anime-meme-gui
```
> 若 Windows / macOS 未将 `ffmpeg` 加入系统环境变量，可在桌面端 **「环境与模型管理」** 页直接点击 **「浏览...」** 指定本地 `ffmpeg.exe` / `ffmpeg` 并持久化保存。

## 多平台打包与发版
完整构建与自动发版说明请参阅 [`docs/packaging_and_release.md`](docs/packaging_and_release.md)，支持：
- **Arch Linux**：[`packaging/arch/PKGBUILD`](packaging/arch/PKGBUILD)
- **Ubuntu / Debian (`.deb`)、Fedora (`.rpm`) 与通用 Linux (`AppImage` / `.tar.gz`)**：[`packaging/linux/build_linux_packages.sh`](packaging/linux/build_linux_packages.sh)
- **Windows (`.zip` / Inno Setup `.exe`)**：[`packaging/windows/build_windows.ps1`](packaging/windows/build_windows.ps1)
- **macOS (`.app` / `.dmg`)**：[`packaging/macos/build_dmg.sh`](packaging/macos/build_dmg.sh)
- **GitHub Actions 三端自动发布**：[`.github/workflows/release.yml`](.github/workflows/release.yml)

## 文档索引
- 长期开发规则与 Agent 指令：[`AGENTS.md`](AGENTS.md)
- 完整需求、开发原则与协作规范：[`docs/requirements_and_principles.md`](docs/requirements_and_principles.md)
- 第一阶段架构蓝图与模型清单：[`docs/phase1_architecture.md`](docs/phase1_architecture.md)
- 打包与正式发版指南：[`docs/packaging_and_release.md`](docs/packaging_and_release.md)
- 项目进度与决策账本：[`docs/progress.md`](docs/progress.md)

## 开源协议
本项目源代码与官方发行包采用 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 协议开源，完整条款见 [`LICENSE`](LICENSE)。  
第三方开源 AI 模型权重不随代码或安装包分发，由用户按需单独下载并遵循其各自上游协议（MIT / Apache-2.0 / OpenRAIL）。
