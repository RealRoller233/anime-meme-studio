"""Anime Meme Studio PySide6 跨平台主窗口。"""

from __future__ import annotations

import logging

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow, QTabWidget

from anime_meme import __version__
from anime_meme.core.logging_setup import ROOT_LOGGER_NAME, setup_logging
from anime_meme.core.user_settings import load_user_settings
from anime_meme.ui.extract_tab import ExtractWorkbenchTab
from anime_meme.ui.help_tab import HelpAndAboutTab
from anime_meme.ui.library_tab import LibraryWorkbenchTab
from anime_meme.ui.models_tab import ModelsAndEnvTab
from anime_meme.ui.workers import QtLogHandler


class MainWindow(QMainWindow):
    """Anime Meme Studio 桌面应用主窗口（多标签工作台架构）。"""

    def __init__(self, parent: object = None) -> None:
        super().__init__(parent)  # type: ignore[arg-type]
        self.setWindowTitle(f"Anime Meme Studio v{__version__} — AI 动漫表情包自动生成工作台")
        self.resize(1120, 800)

        setup_logging(level="INFO")
        self._tabs = QTabWidget()
        self.setCentralWidget(self._tabs)

        self.extract_tab = ExtractWorkbenchTab(parent=self)
        self.library_tab = LibraryWorkbenchTab(parent=self)
        self.models_tab = ModelsAndEnvTab(parent=self)
        self.help_tab = HelpAndAboutTab(parent=self)

        self._tabs.addTab(self.extract_tab, "视频提取工作台")
        self._tabs.addTab(self.library_tab, "素材库与角色")
        self._tabs.addTab(self.models_tab, "环境与模型管理")
        self._tabs.addTab(self.help_tab, "帮助与关于")

        # 提取自动入库后，同步刷新素材库页；修改模型目录后同步至提取与素材库两页
        self.extract_tab.library_updated.connect(self.library_tab.set_db_path)
        self.models_tab.models_dir_changed.connect(self.extract_tab.set_models_dir)
        self.models_tab.models_dir_changed.connect(self.library_tab.set_models_dir)

        # 挂载线程安全日志处理器，将 core 引擎日志实时呈现在工作台底部
        self._log_handler = QtLogHandler(parent=self)
        self._log_handler.bridge.log_emitted.connect(self.extract_tab.append_log)
        logging.getLogger(ROOT_LOGGER_NAME).addHandler(self._log_handler)

        # 仅当用户显式开启「启动时自动检查更新」时，延迟 1.5 秒在后台静默检查一次
        if load_user_settings().auto_check_updates:
            QTimer.singleShot(1500, lambda: self.help_tab.start_update_check(silent=True))

    def closeEvent(self, event: object) -> None:
        """关闭窗口时安全停止后台提取、释放动图预览句柄并移除日志处理器。"""
        self.extract_tab.cleanup()
        self.library_tab.cleanup()
        logging.getLogger(ROOT_LOGGER_NAME).removeHandler(self._log_handler)
        super().closeEvent(event)  # type: ignore[arg-type]
