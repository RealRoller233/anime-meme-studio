---

### 文件 3：`docs/progress.md`（放在 `docs/` 下，以后每次让 Agent 更新）

```markdown
# 项目开发进度与决策账本

## 当前状态
- **当前阶段**：Phase 1 已完成 → 准备启动 **Phase 2（MVP 基础闭环 / CLI）**
- **本地开发 Agent**：Google Antigravity
- **GitHub 仓库**：待创建并关联远端

## 已完成里程碑
- [x] Phase 1：技术可行性评估、技术栈选型、开源模型核实
- [x] Phase 1 v1.1：整合表情夸张度可调、字幕双维度筛选、主体类别多选、GIF 三层运动包络裁剪
- [x] 开发工作流设计：Antigravity + 独立 `ai/*` 分支 + GitHub 最小权限 + 跨平台 CI

## 待确认项（用户启动 Phase 2 时补充）
- [ ] 主力操作系统与显卡型号（CPU / CUDA / DirectML / CoreML）
- [ ] 未来分发方向（个人自用 / 开源 / 闭源）
- [ ] Python 3.10+ 与 FFmpeg 环境验证

## 下一步任务（Phase 2 第一批）
1. 工作流冒烟测试：创建 `env_check.py` 与 `test_env_check.py`，验证分支、计划确认、pytest、commit 全流程。
2. 初始化 `pyproject.toml`、`src/anime_meme/core/config.py`（`SelectionProfile` + `MediaExportProfile`）、日志与异常模块。
3. 实现视频流式读取与镜头切分（PyAV + PySceneDetect）。
