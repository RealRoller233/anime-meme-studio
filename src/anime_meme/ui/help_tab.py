"""PySide6「帮助与关于」标签页（内置中文使用指南、开源协议致谢与版本更新检查）。"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from anime_meme import __version__
from anime_meme.core.anime_ai import BUILTIN_MODELS
from anime_meme.core.updater import (
    APP_LICENSE_SPDX,
    GITHUB_RELEASES_URL,
    GITHUB_REPO_URL,
    UpdateCheckResult,
    check_for_updates,
)
from anime_meme.core.user_settings import load_user_settings, save_user_settings
from anime_meme.ui.workers import FunctionWorker

_USER_GUIDE_MARKDOWN = """\
# Anime Meme Studio 使用指南

## 1. 首次使用准备
1. 打开 **「环境与模型管理」** 标签页，确认 Python、FFmpeg 与 ONNX Runtime 处于可用状态。
   - **Linux 用户**：系统安装 `ffmpeg` 后无需配置，保持路径留空自动使用。
   - **Windows / macOS 用户**：如未将 `ffmpeg` 加入环境变量，可点击 **「浏览...」** 指定本地 `ffmpeg.exe` 或 `ffmpeg` 并保存。
2. 点击 **「一键下载全部缺失模型」**（按需下载至本地 `models/` 目录；如网络较慢，可在镜像站填入 `https://hf-mirror.com`）。

---

## 2. 视频提取工作台（静态图 & 动态 GIF）
1. 直接将本地番剧文件（`.mkv` / `.mp4` / `.mov`）拖入窗口，并选择导出目录。
2. **核心筛选选项**：
   - **主体类别多选**：静态表情包支持 `人物 / 动物 / 风景 / 全部` 多选；动态表情包专注人物与动物动作（自动排除纯风景）。
   - **表情夸张度偏好**：支持 **不区分**、**低（平静/三无，如空银子）**、**中（均衡）**、**高（夸张颜艺）** 及 `0.0 ~ 1.0` 连续滑杆——**绝不修改原图像素**，保护平静表情。
   - **字幕双维度筛选**：自动探测 MKV 内嵌多轨软字幕与同目录 `.ass/.srt` 外挂字幕；未检测到字幕时自动置灰并设为「不限制字幕」；可选开启「烧录软字幕」将台词配字渲染至成图底部。
   - **裁剪模式与高宽比**：静图与动图均支持自定义高宽比（如 `1:1`、`4:3`、`3:4`、`16:9`）与真实原图背景留白；GIF 默认「运动完整优先-柔性比例」，也支持「严格高宽比 + 补边」。
3. 点击 **「开始提取表情包」** 后，底部会实时显示 **真实百分比进度条、预计剩余时间（ETA）** 与详细日志，运行中随时可点击 **「暂停 / 继续」** 或 **「停止」**（已导出的文件完好保留）。

---

## 3. 素材库、秒级重裁与 CCIP 角色聚类
1. 勾选提取页的 **「自动入库 SQLite 素材库」** 后，所有结果会自动同步到 **「素材库与角色」** 标签页。
2. **多维检索 & 预览**：按类型、主体、情绪、夸张度区间、角色名、番剧名或字幕台词组合筛选；右侧支持静图高清预览与动图 GIF 原生循环播放。
3. **秒级重裁 / 重编**：选中任意静图或动图后，无需重跑整片扫描与 AI，直接改比例、调留白、改 FPS 或补烧字幕，几秒内出新图并即时预览对比。
4. **CCIP 角色聚类与管理**（需先下载 `ccip` 模型）：
   - **全库自动聚类**：自动按长相给全集人物分堆（自动跳过动物与风景）；
   - **多选合并聚类**：点 **「合并聚类」** 进入选择模式，单击人物自动勾选并同步预览该聚类的首个 GIF，按住 `Shift + 单击` 可连选两人之间的全部聚类，点 **「确认合并」** 一次性合并；
   - **纠错与参考图认人**：不准的自动分组可直接 **「删除选中角色」** 或 **「清空全部分组」**（绝不删原图），也可直接用 **「参考图定向认人...」** 传 1 张清晰单人图一键归类全集同角色素材。

---

## 4. 常见问题排查
- **GIF 导出失败提示缺少 FFmpeg**：Linux 请用发行版包管理器安装 `ffmpeg`；Windows / macOS 请在「环境与模型管理」页手动指定 `ffmpeg` 可执行文件。
- **如何提速**：已默认开启 ONNX 微批推理（Batch=8）与有界并发 GIF 编码；Linux / Windows 拥有 NVIDIA 独显的用户可通过系统或对应 GPU 推理包开启 CUDA / DirectML 加速。
"""


def _build_about_and_licenses_markdown() -> str:
    model_rows = "\n".join(
        f"| `{spec.key}` | {spec.display_name} | `{spec.license_name}` | `{spec.repo_id}` |"
        for spec in BUILTIN_MODELS.values()
    )
    return f"""\
# 关于 Anime Meme Studio

- **当前版本**：`v{__version__}`
- **软件开源协议**：**GNU General Public License v3.0 or later (`{APP_LICENSE_SPDX}`)**
- **项目仓库**：[{GITHUB_REPO_URL}]({GITHUB_REPO_URL})
- **发布页面**：[{GITHUB_RELEASES_URL}]({GITHUB_RELEASES_URL})

> 本软件源代码与官方发行包遵循 **GNU GPLv3（或更高版本）** 开源发布；您可以自由使用、学习、修改与再分发，衍生作品须同样以 GPLv3 兼容方式开源。  
> 第三方开源 AI 模型权重**不随安装包捆绑**，由用户按需单独下载，其版权与使用条款仍遵循各自上游开源协议。

---

## 核心开源依赖清单（均与 GPLv3 完全兼容）

| 组件 | 用途 | 开源协议 |
| --- | --- | --- |
| PySide6 (Qt for Python) | 跨平台桌面图形界面 | LGPL-3.0 |
| PyAV / FFmpeg | 视频流式解码与高画质动图编码 | BSD-3-Clause / LGPL / GPL |
| PySceneDetect & OpenCV | 镜头切分与传统计算机视觉质检 | BSD-3-Clause / Apache-2.0 |
| ONNX Runtime | 跨平台本地 CPU / GPU AI 推理 | MIT |
| Pillow | 静态图与动画 WebP 编码导出 | MIT-CMU |
| pysubs2 | ASS / SSA / SRT 软字幕解析 | MIT |
| NumPy & PyYAML | 数值计算、层次聚类与配置解析 | BSD-3-Clause / MIT |
| Python 标准库 HTTPS | 零外部依赖流式模型下载与更新检查 | PSF-2.0 |

---

## 内置开源模型清单（按需单独下载）

| 标识 | 模型名称 | 上游协议 | 模型仓库 |
| --- | --- | --- | --- |
{model_rows}
"""


class HelpAndAboutTab(QWidget):
    """「帮助与关于」标签页（内置使用指南、协议致谢、手动与可选自动更新检查）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._update_worker: FunctionWorker | None = None
        self._latest_release_url: str = GITHUB_RELEASES_URL
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # 顶部：版本信息与更新检查卡片
        upd_group = QGroupBox("软件版本与更新检查")
        upd_layout = QVBoxLayout(upd_group)
        upd_layout.setSpacing(6)

        row1 = QHBoxLayout()
        info_label = QLabel(
            f"<b>Anime Meme Studio v{__version__}</b>   |   协议：{APP_LICENSE_SPDX}"
        )
        row1.addWidget(info_label)
        row1.addStretch()

        self._auto_update_cb = QCheckBox("启动时自动检查更新")
        self._auto_update_cb.setChecked(load_user_settings().auto_check_updates)
        self._auto_update_cb.toggled.connect(self._on_auto_update_toggled)
        row1.addWidget(self._auto_update_cb)

        self._check_update_btn = QPushButton("立即检查更新")
        self._check_update_btn.clicked.connect(lambda: self.start_update_check(silent=False))
        row1.addWidget(self._check_update_btn)

        self._open_release_btn = QPushButton("打开 Releases 下载页")
        self._open_release_btn.clicked.connect(self._open_releases_page)
        row1.addWidget(self._open_release_btn)

        self._open_repo_btn = QPushButton("项目 GitHub 主页")
        self._open_repo_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(GITHUB_REPO_URL))
        )
        row1.addWidget(self._open_repo_btn)
        upd_layout.addLayout(row1)

        self._update_status_label = QLabel(
            f"当前版本：v{__version__}（仅在点击「立即检查更新」或勾选自动检查时才会访问 GitHub Releases API）。"
        )
        self._update_status_label.setWordWrap(True)
        upd_layout.addWidget(self._update_status_label)

        self._release_notes_box = QPlainTextEdit()
        self._release_notes_box.setReadOnly(True)
        self._release_notes_box.setMaximumHeight(96)
        self._release_notes_box.setVisible(False)
        upd_layout.addWidget(self._release_notes_box)
        root.addWidget(upd_group)

        # 下方：帮助文档与关于/开源协议双子页
        sub_tabs = QTabWidget()

        guide_view = QTextBrowser()
        guide_view.setOpenExternalLinks(True)
        guide_view.setMarkdown(_USER_GUIDE_MARKDOWN)
        sub_tabs.addTab(guide_view, "使用指南与常见问题")

        about_view = QTextBrowser()
        about_view.setOpenExternalLinks(True)
        about_view.setMarkdown(_build_about_and_licenses_markdown())
        sub_tabs.addTab(about_view, "关于与开源协议 (GPLv3)")

        root.addWidget(sub_tabs, stretch=1)

    # ------------------------------------------------------------------
    # 更新设置持久化与后台检查
    # ------------------------------------------------------------------

    def _on_auto_update_toggled(self, checked: bool) -> None:
        current = load_user_settings()
        updated = replace(current, auto_check_updates=bool(checked))
        save_user_settings(updated)
        state = "已开启" if checked else "已关闭"
        self._update_status_label.setText(f"{state}「启动时自动检查更新」偏好设置。")

    def _open_releases_page(self) -> None:
        QDesktopServices.openUrl(QUrl(self._latest_release_url or GITHUB_RELEASES_URL))

    def start_update_check(self, *, silent: bool = False) -> None:
        """在后台线程检查 GitHub 最新 Release（``silent=True`` 时仅发现新版本才弹窗）。"""
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        self._check_update_btn.setEnabled(False)
        self._update_status_label.setText("正在连接 GitHub Releases 检查新版本...")
        worker = FunctionWorker(check_for_updates, parent=self)
        worker.succeeded.connect(
            lambda res: self.apply_update_result(res, silent=silent)
        )
        worker.failed.connect(
            lambda err, _tb: self._on_update_worker_error(err, silent=silent)
        )
        self._update_worker = worker
        worker.start()

    def apply_update_result(
        self,
        result: UpdateCheckResult,
        *,
        silent: bool = False,
    ) -> None:
        """将版本检查结果呈现在界面（便于主流程与离线测试共用）。"""
        self._check_update_btn.setEnabled(True)
        self._latest_release_url = result.release_url or GITHUB_RELEASES_URL
        self._update_status_label.setText(result.message)

        if result.status == "update_available":
            notes_parts: list[str] = []
            if result.release_name:
                notes_parts.append(f"版本：{result.release_name}")
            if result.published_at:
                notes_parts.append(f"发布时间：{result.published_at}")
            if result.asset_names:
                notes_parts.append("可用安装包：" + "，".join(result.asset_names))
            if result.release_notes:
                notes_parts.append("\n更新说明：\n" + result.release_notes)
            self._release_notes_box.setPlainText("\n".join(notes_parts))
            self._release_notes_box.setVisible(True)
            if not silent:
                reply = QMessageBox.question(
                    self,
                    "发现新版本",
                    f"{result.message}\n\n是否现在在浏览器中打开下载页面？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._open_releases_page()
        else:
            self._release_notes_box.setVisible(False)
            if not silent and result.status in ("up_to_date", "no_release"):
                QMessageBox.information(self, "检查更新", result.message)
            elif not silent and result.status == "error":
                QMessageBox.warning(self, "检查更新提示", result.message)

    def _on_update_worker_error(self, err: str, *, silent: bool) -> None:
        self._check_update_btn.setEnabled(True)
        self._update_status_label.setText(f"检查更新出错：{err}")
        if not silent:
            QMessageBox.warning(self, "检查更新出错", err)
