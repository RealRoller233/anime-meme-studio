"""Anime Meme Studio PySide6 跨平台主窗口。"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QVBoxLayout, QWidget

from anime_meme import __version__
from anime_meme.core.logging_setup import ROOT_LOGGER_NAME, setup_logging
from anime_meme.ui.extract_tab import ExtractWorkbenchTab
from anime_meme.ui.models_tab import ModelsAndEnvTab
from anime_meme.ui.workers import QtLogHandler


class MainWindow(QMainWindow):
    """Anime Meme Studio 桌面应用主窗口（多标签工作台架构）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Anime Meme Studio v{__version__} — AI 动漫表情包自动生成工作台")
        self.resize(1040, 780)

        setup_logging(level="INFO")
        self._tabs = QTabWidget()
        self.setCentralWidget(self._tabs)

        self.extract_tab = ExtractWorkbenchTab(parent=self)
        self.models_tab = ModelsAndEnvTab(parent=self)
        self._library_placeholder = self._build_library_placeholder()

        self._tabs.addTab(self.extract_tab, "视频提取工作台")
        self._tabs.addTab(self._library_placeholder, "素材库与角色（Phase 5B 预告）")
        self._tabs.addTab(self.models_tab, "环境与模型管理")

        # 挂载线程安全日志处理器，将 core 引擎日志实时呈现在工作台底部
        self._log_handler = QtLogHandler(parent=self)
        self._log_handler.bridge.log_emitted.connect(self.extract_tab.append_log)
        logging.getLogger(ROOT_LOGGER_NAME).addHandler(self._log_handler)

    def _build_library_placeholder(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        hint = QLabel(
            "Phase 5B 即将上线：可视化素材库缩略图瀑布流、动态 GIF 播放预览、"
            "CCIP 角色代表图一键改名/合并，以及单图秒级重裁预览。\n\n"
            "当前已可通过「视频提取工作台」勾选自动入库 library.db，"
            "或使用命令行 `anime-meme library` 进行多维检索、角色聚类与秒级重裁。"
        )
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        return panel

    def closeEvent(self, event: object) -> None:
        """关闭窗口时安全移除日志处理器，避免悬挂引用。"""
        logging.getLogger(ROOT_LOGGER_NAME).removeHandler(self._log_handler)
        super().closeEvent(event)  # type: ignore[arg-type]
